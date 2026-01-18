# scripts/make_sample_data.py

from pathlib import Path
import numpy as np
import pandas as pd

np.random.seed(42)

OUT = Path("data/raw/sample_manual.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

user_id = "u1"
country = "GB"
city = "London"
region = "England"
currency = "GBP"
income_monthly = 2200
household_size = 1

categories = ["groceries", "transport", "dining", "shopping", "utilities", "subscriptions"]
merchants = {
    "groceries": ["Tesco", "Sainsbury's", "Lidl"],
    "transport": ["Transport for London", "Uber"],
    "dining": ["Deliveroo", "Pret", "Nando's"],
    "shopping": ["Amazon", "H&M"],
    "utilities": ["Octopus Energy", "Thames Water"],
    "subscriptions": ["Netflix", "Spotify"],
}

rows = []
dates = pd.date_range("2025-07-01", "2025-12-31", freq="D")

for dt in dates:
    # 0–3 transactions per day
    n = np.random.choice([0, 1, 2, 3], p=[0.25, 0.40, 0.25, 0.10])
    for _ in range(n):
        cat = np.random.choice(categories)
        merchant = np.random.choice(merchants[cat])

        # rough spend scales per category
        scale = {
            "groceries": (5, 40),
            "transport": (2, 25),
            "dining": (6, 50),
            "shopping": (10, 120),
            "utilities": (5, 30),
            "subscriptions": (5, 15),
        }[cat]
        amount = round(np.random.uniform(*scale), 2)

        rows.append({
            "user_id": user_id,
            "txn_date": dt.date().isoformat(),
            "amount": amount,
            "currency": currency,
            "merchant": merchant,
            "category": cat,
            "city": city,
            "region": region,
            "country": country,
            "income_monthly": income_monthly,
            "household_size": household_size,
        })

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"✅ wrote {len(df)} rows to {OUT}")
