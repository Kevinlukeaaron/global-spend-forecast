# scripts/make_scaled_data.py

from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

OUT = Path("data/raw/sample_manual.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

users = [
    {"user_id": "u1", "country": "GB", "city": "London", "region": "England", "income": 2200},
    {"user_id": "u2", "country": "GB", "city": "Manchester", "region": "England", "income": 1800},
    {"user_id": "u3", "country": "IN", "city": "Bangalore", "region": "KA", "income": 65000},
    {"user_id": "u4", "country": "IN", "city": "Delhi", "region": "DL", "income": 55000},
]

categories = ["groceries", "transport", "dining", "shopping", "utilities", "subscriptions"]
currency = {"GB": "GBP", "IN": "INR"}

category_scales = {
    "groceries": (5, 40),
    "transport": (2, 30),
    "dining": (6, 60),
    "shopping": (10, 150),
    "utilities": (5, 35),
    "subscriptions": (5, 20),
}

rows = []
dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")

for u in users:
    for dt in dates:
        n = np.random.choice([0, 1, 2, 3], p=[0.3, 0.4, 0.2, 0.1])
        for _ in range(n):
            cat = np.random.choice(categories)
            lo, hi = category_scales[cat]
            amount = round(np.random.uniform(lo, hi), 2)

            rows.append({
                "user_id": u["user_id"],
                "txn_date": dt.date().isoformat(),
                "amount": amount,
                "currency": currency[u["country"]],
                "merchant": "synthetic",
                "category": cat,
                "city": u["city"],
                "region": u["region"],
                "country": u["country"],
                "income_monthly": u["income"],
                "household_size": np.random.choice([1, 2, 3]),
            })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)

print(f"✅ Wrote {len(df)} transactions for {len(users)} users to {OUT}")
