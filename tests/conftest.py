"""A tiny synthetic Olist-shaped dataset, so tests run in CI without the real (licensed, large) data."""
import numpy as np
import pandas as pd
import pytest

from churn_clv.db import build, connect


def _write_raw(raw, n_customers=300, seed=0):
    rng = np.random.default_rng(seed)
    cust, orders, items, pays, revs = [], [], [], [], []
    oid = 0
    for c in range(n_customers):
        uid = f"{c:032x}"
        first = pd.Timestamp("2017-01-01") + pd.Timedelta(days=int(rng.integers(0, 500)))
        dates = [first] + ([first + pd.Timedelta(days=int(rng.integers(10, 200)))] if c % 4 == 0 else [])
        for d in dates:
            oid += 1
            o, cid = f"o{oid}", f"c{oid}"  # Olist issues a new customer_id per order; customer_unique_id is the person
            cust.append([cid, uid, 1000, "city", "SP" if c % 2 else "RJ"])
            est = d + pd.Timedelta(days=20)
            late = int(rng.integers(-10, 10))
            status = "canceled" if oid % 50 == 0 else "delivered"
            orders.append([o, cid, status, d, d, d, est + pd.Timedelta(days=late), est])
            price = float(rng.uniform(20, 300))
            items.append([o, 1, f"p{oid % 5}", "s1", d, price, 15.0])
            pays.append([o, 1, "credit_card", 2, price + 15.0])
            revs.append([f"r{oid}", o, int(rng.integers(1, 6)), "", "", d, d])
    frames = {
        "olist_customers_dataset.csv": pd.DataFrame(cust, columns=["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"]),
        "olist_orders_dataset.csv": pd.DataFrame(orders, columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"]),
        "olist_order_items_dataset.csv": pd.DataFrame(items, columns=["order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"]),
        "olist_order_payments_dataset.csv": pd.DataFrame(pays, columns=["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"]),
        "olist_order_reviews_dataset.csv": pd.DataFrame(revs, columns=["review_id", "order_id", "review_score", "review_comment_title", "review_comment_message", "review_creation_date", "review_answer_timestamp"]),
        "olist_products_dataset.csv": pd.DataFrame({"product_id": [f"p{i}" for i in range(5)], "product_category_name": ["beleza_saude", "esporte_lazer", "beleza_saude", "moveis_decoracao", "x"]}),
        "olist_sellers_dataset.csv": pd.DataFrame({"seller_id": ["s1"], "seller_zip_code_prefix": [1000], "seller_city": ["city"], "seller_state": ["SP"]}),
        "olist_geolocation_dataset.csv": pd.DataFrame({"geolocation_zip_code_prefix": [1000], "geolocation_lat": [0.0], "geolocation_lng": [0.0], "geolocation_city": ["city"], "geolocation_state": ["SP"]}),
        "product_category_name_translation.csv": pd.DataFrame({"product_category_name": ["beleza_saude", "esporte_lazer", "moveis_decoracao"], "product_category_name_english": ["health_beauty", "sports_leisure", "furniture_decor"]}),
    }
    for name, df in frames.items():
        df.to_csv(raw / name, index=False)


@pytest.fixture(scope="session")
def con(tmp_path_factory):
    root = tmp_path_factory.mktemp("olist")
    raw = root / "raw"
    raw.mkdir()
    _write_raw(raw)
    db = build(raw, root / "test.duckdb")
    c = connect(db)
    yield c
    c.close()
