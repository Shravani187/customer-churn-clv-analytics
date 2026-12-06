"""Point-in-time customer features and the repeat-purchase label.

Features use only orders strictly before `cutoff`. The label is whether the customer orders again in
[cutoff, cutoff + horizon). Building a train set at one cutoff and a test set at a later one gives an honest
out-of-time evaluation with no leakage from the future.
"""
import pandas as pd

from .config import HORIZON_DAYS
from .db import connect, query

FEATURES_SQL = """
WITH hist AS (
    SELECT * FROM order_facts WHERE purchased_at < $cutoff::TIMESTAMP
),
base AS (
    SELECT customer,
           arg_min(state, purchased_at)                                   AS state,
           date_diff('day', max(purchased_at), $cutoff::TIMESTAMP)        AS recency_days,
           date_diff('day', min(purchased_at), $cutoff::TIMESTAMP)        AS tenure_days,
           count(*)                                                       AS frequency,
           sum(payment_value)                                             AS monetary,
           avg(payment_value)                                             AS avg_order_value,
           avg(items)                                                     AS avg_items,
           avg(freight_value / nullif(item_value + freight_value, 0))     AS freight_share,
           avg(installments)                                              AS avg_installments,
           avg((payment_type = 'credit_card')::INT)                       AS credit_card_share,
           avg((payment_type = 'boleto')::INT)                            AS boleto_share,
           avg(review_score)                                              AS avg_review,
           min(review_score)                                              AS min_review,
           avg((review_score IS NULL)::INT)                               AS no_review_share,
           avg(days_late)                                                 AS avg_days_late,
           max((days_late > 0)::INT)                                      AS ever_late,
           avg(date_diff('day', purchased_at, delivered_at))              AS avg_delivery_days
    FROM hist GROUP BY customer
),
cats AS (
    SELECT o.customer, count(DISTINCT p.product_category_name) AS n_categories,
           count(DISTINCT i.seller_id) AS n_sellers,
           arg_max(coalesce(t.product_category_name_english, 'unknown'), o.purchased_at) AS last_category
    FROM hist o JOIN order_items i USING (order_id) JOIN products p USING (product_id)
    LEFT JOIN category_translation t USING (product_category_name)
    GROUP BY o.customer
),
future AS (
    SELECT DISTINCT customer FROM order_facts
    WHERE purchased_at >= $cutoff::TIMESTAMP
      AND purchased_at < $cutoff::TIMESTAMP + to_days($horizon)
)
SELECT b.*, coalesce(c.n_categories, 0) AS n_categories, coalesce(c.n_sellers, 0) AS n_sellers,
       coalesce(c.last_category, 'unknown') AS last_category,
       (f.customer IS NOT NULL)::INT AS returned
FROM base b
LEFT JOIN cats c USING (customer)
LEFT JOIN future f USING (customer)
"""

NUMERIC = [
    "recency_days", "tenure_days", "frequency", "monetary", "avg_order_value", "avg_items", "freight_share",
    "avg_installments", "credit_card_share", "boleto_share", "avg_review", "min_review", "no_review_share",
    "avg_days_late", "ever_late", "avg_delivery_days", "n_categories", "n_sellers",
]
TOP_STATES = ["SP", "RJ", "MG", "RS", "PR", "SC", "BA", "DF", "GO", "ES"]
TOP_CATEGORIES = ["bed_bath_table", "health_beauty", "sports_leisure", "furniture_decor", "computers_accessories",
                  "housewares", "watches_gifts", "telephony", "garden_tools", "auto"]
TARGET = "returned"


def build_features(cutoff: str, horizon_days: int = HORIZON_DAYS, con=None) -> pd.DataFrame:
    own = con is None
    con = con or connect()
    try:
        df = query(FEATURES_SQL, con, cutoff=cutoff, horizon=horizon_days)
    finally:
        if own:
            con.close()
    return df.set_index("customer").sort_index()


def model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric features plus one-hot state (top 10 states, the rest as 'other'). Missing values stay NaN for
    XGBoost; the logistic baseline imputes them in its own pipeline."""
    X = df[NUMERIC].astype(float).copy()
    state = df["state"].where(df["state"].isin(TOP_STATES), "other")
    for s in TOP_STATES + ["other"]:
        X[f"state_{s}"] = (state == s).astype(float)
    if "last_category" in df:
        cat = df["last_category"].where(df["last_category"].isin(TOP_CATEGORIES), "other")
        for c in TOP_CATEGORIES + ["other"]:
            X[f"cat_{c}"] = (cat == c).astype(float)
    return X
