from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DB_PATH = ROOT / "data" / "olist.duckdb"
ARTIFACTS = ROOT / "artifacts"

# Olist CSV file -> table name
TABLES = {
    "olist_customers_dataset.csv": "customers",
    "olist_orders_dataset.csv": "orders",
    "olist_order_items_dataset.csv": "order_items",
    "olist_order_payments_dataset.csv": "payments",
    "olist_order_reviews_dataset.csv": "reviews",
    "olist_products_dataset.csv": "products",
    "olist_sellers_dataset.csv": "sellers",
    "olist_geolocation_dataset.csv": "geolocation",
    "product_category_name_translation.csv": "category_translation",
}

# Churn framing: features from everything before CUTOFF, label = any purchase in the next HORIZON_DAYS.
CUTOFF = "2018-03-01"
HORIZON_DAYS = 180
SEED = 42
# Orders stop at 2018-08-31 (one stray order on 2018-09-03); "today" for scoring live customers.
DATA_END = "2018-09-01"
