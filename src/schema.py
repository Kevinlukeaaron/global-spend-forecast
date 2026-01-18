# src/schema.py

CANONICAL_COLUMNS = [
    "user_id",
    "txn_date",         # YYYY-MM-DD
    "amount",           # numeric
    "currency",         # ISO 4217 (GBP, INR, USD)
    "merchant",
    "category",
    "city",
    "region",
    "country",          # ISO 3166-1 alpha-2 (GB, IN, US)
    "income_monthly",
    "household_size"
]

REQUIRED_COLUMNS = ["user_id", "txn_date", "amount", "currency", "category", "country"]
