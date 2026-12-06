"""Load the raw Olist CSVs into a DuckDB database and run the project's SQL files against it."""
from pathlib import Path

import duckdb
import pandas as pd

from .config import DB_PATH, RAW, ROOT, TABLES

# One row per order with its customer (the person, not the per-order customer_id) and order value.
ORDER_FACTS = """
CREATE OR REPLACE VIEW order_facts AS
SELECT
    o.order_id,
    c.customer_unique_id                         AS customer,
    c.customer_state                             AS state,
    o.order_status,
    o.order_purchase_timestamp::TIMESTAMP        AS purchased_at,
    o.order_delivered_customer_date::TIMESTAMP   AS delivered_at,
    o.order_estimated_delivery_date::TIMESTAMP   AS estimated_at,
    date_diff('day', o.order_estimated_delivery_date::TIMESTAMP,
              o.order_delivered_customer_date::TIMESTAMP) AS days_late,
    i.items, i.item_value, i.freight_value,
    p.payment_value, p.installments, p.payment_type,
    r.review_score
FROM orders o
JOIN customers c USING (customer_id)
LEFT JOIN (SELECT order_id, count(*) AS items, sum(price) AS item_value, sum(freight_value) AS freight_value
           FROM order_items GROUP BY order_id) i USING (order_id)
LEFT JOIN (SELECT order_id, sum(payment_value) AS payment_value, max(payment_installments) AS installments,
                  arg_max(payment_type, payment_value) AS payment_type
           FROM payments GROUP BY order_id) p USING (order_id)
LEFT JOIN (SELECT order_id, avg(review_score) AS review_score FROM reviews GROUP BY order_id) r USING (order_id)
WHERE o.order_status NOT IN ('canceled', 'unavailable');
"""


def build(raw: Path = RAW, db_path: Path = DB_PATH) -> Path:
    """Create the database from the CSVs (idempotent)."""
    missing = [f for f in TABLES if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing Olist files in {raw}: {missing}. See README > Data.")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        for file, table in TABLES.items():
            con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM read_csv_auto(?, header=true)", [str(raw / file)])
        con.execute(ORDER_FACTS)
    return db_path


def connect(db_path: Path = DB_PATH, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(db_path), read_only=read_only)


def query(sql: str, con=None, **params) -> pd.DataFrame:
    """Run SQL (text or a file name in sql/) and return a DataFrame."""
    if sql.endswith(".sql"):
        sql = (ROOT / "sql" / sql).read_text(encoding="utf-8")
    own = con is None
    con = con or connect()
    try:
        return con.execute(sql, params or None).df()
    finally:
        if own:
            con.close()


if __name__ == "__main__":
    print(f"Built {build()}")
