"""Time to second purchase: Kaplan-Meier curves, log-rank tests and a Cox model.

Everyone starts at their first order; the event is a second order on a later day. Customers who have not
reordered by the end of the data are right-censored, which is exactly the case survival analysis handles and a
plain "repeat rate" does not (a customer who bought last week has had no time to come back).
"""
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

from .config import DATA_END
from .db import query

FIRST_ORDERS_SQL = """
WITH o AS (
    SELECT *, row_number() OVER (PARTITION BY customer ORDER BY purchased_at) AS k FROM order_facts
    WHERE purchased_at < $end::TIMESTAMP
),
second AS (  -- first order on a later calendar day (same-day split baskets are not a return)
    SELECT o.customer, min(o.purchased_at) AS second_at
    FROM o JOIN o f ON f.customer = o.customer AND f.k = 1
    WHERE o.purchased_at::DATE > f.purchased_at::DATE GROUP BY o.customer
)
SELECT f.customer, f.state, f.payment_value, f.freight_value / nullif(f.item_value + f.freight_value, 0) AS freight_share,
       f.review_score, f.days_late, f.installments,
       date_diff('day', f.purchased_at, coalesce(s.second_at, $end::TIMESTAMP)) AS duration,
       (s.second_at IS NOT NULL)::INT AS event
FROM o f LEFT JOIN second s USING (customer)
WHERE f.k = 1 AND f.order_status = 'delivered'
"""


def first_orders(end: str = DATA_END, con=None) -> pd.DataFrame:
    d = query(FIRST_ORDERS_SQL, con, end=end).dropna(subset=["review_score", "days_late", "payment_value"])
    d["delivery"] = pd.cut(d.days_late, [-np.inf, 0, 7, np.inf], labels=["on time", "1-7 days late", "8+ days late"])
    d["review"] = pd.cut(d.review_score, [0, 2, 3, 5], labels=["1-2", "3", "4-5"])
    return d[d.duration > 0]


def km_table(d: pd.DataFrame, by: str, at=(90, 180, 365)) -> pd.DataFrame:
    """Share of each group that has come back by day t (1 - KM survival), with group sizes."""
    rows = []
    for g, part in d.groupby(by, observed=True):
        km = KaplanMeierFitter().fit(part.duration, part.event)
        rows.append({by: str(g), "customers": len(part), "returned": int(part.event.sum()),
                     **{f"return_by_{t}d": round(float(1 - km.predict(t)), 4) for t in at}})
    return pd.DataFrame(rows)


def km_curves(d: pd.DataFrame, by: str, horizon: int = 540) -> pd.DataFrame:
    """Long table of cumulative return curves for plotting."""
    grid = np.arange(0, horizon + 1, 7)
    out = []
    for g, part in d.groupby(by, observed=True):
        km = KaplanMeierFitter().fit(part.duration, part.event)
        out.append(pd.DataFrame({"day": grid, "returned": 1 - km.predict(grid).values, by: str(g)}))
    return pd.concat(out, ignore_index=True)


def logrank(d: pd.DataFrame, by: str) -> dict:
    r = multivariate_logrank_test(d.duration, d[by].astype(str), d.event)
    return {"test_statistic": round(float(r.test_statistic), 2), "p_value": float(r.p_value)}


def cox(d: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({
        "duration": d.duration, "event": d.event,
        "late_1_7": (d.delivery == "1-7 days late").astype(int), "late_8_plus": (d.delivery == "8+ days late").astype(int),
        "review_1_2": (d.review == "1-2").astype(int), "review_3": (d.review == "3").astype(int),
        "log_order_value": np.log1p(d.payment_value), "freight_share": d.freight_share.fillna(d.freight_share.median()),
        "installments": d.installments.fillna(1).clip(upper=12), "state_SP": (d.state == "SP").astype(int),
    })
    cph = CoxPHFitter(penalizer=0.01).fit(X, "duration", "event")
    s = cph.summary
    return pd.DataFrame({"hazard_ratio": s["exp(coef)"].round(3), "ci_low": s["exp(coef) lower 95%"].round(3),
                         "ci_high": s["exp(coef) upper 95%"].round(3), "p": s["p"]}).rename_axis("covariate").reset_index()


def run(con=None) -> dict:
    d = first_orders(con=con)
    return {
        "customers": len(d), "returned": int(d.event.sum()),
        "by_delivery": km_table(d, "delivery").to_dict("records"), "logrank_delivery": logrank(d, "delivery"),
        "by_review": km_table(d, "review").to_dict("records"), "logrank_review": logrank(d, "review"),
        "cox": cox(d).to_dict("records"),
    }
