# src/adapters/personal_finance_adapter.py

import pandas as pd
import numpy as np

REGION_TO_COUNTRY = {
    "North America": "UNITED STATES",
    "Europe": "UNITED KINGDOM",
    "Asia": "INDIA",
    "Africa": "NIGERIA",
    "South America": "BRAZIL",
    "Oceania": "AUSTRALIA",
    "Middle East": "SAUDI ARABIA",
    "Other": "UNITED STATES",
}

def load_personal_finance_as_transactions(
    path: str = "data/raw/synthetic_personal_finance_dataset 13.csv",
    default_currency: str = "USD",
    months_per_user: int = 12,
    noise_std: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Convert the Kaggle personal finance profile dataset (one row per user snapshot)
    into a transaction-like table compatible with our ingestion contract.

    We generate MONTHS_PER_USER rows per user (one per month) so that:
    - monthly feature table has time history
    - next-month targets exist
    """
    rng = np.random.default_rng(seed)

    df = pd.read_csv(path)

    # Basic cleaning
    df["record_date"] = pd.to_datetime(df["record_date"], errors="coerce")
    df = df.dropna(subset=["record_date", "monthly_income_usd", "monthly_expenses_usd"])

    df["monthly_income_usd"] = pd.to_numeric(df["monthly_income_usd"], errors="coerce")
    df["monthly_expenses_usd"] = pd.to_numeric(df["monthly_expenses_usd"], errors="coerce")
    df = df.dropna(subset=["monthly_income_usd", "monthly_expenses_usd"])

    # Country mapping (coarse, but explicit)
    country = df["region"].astype(str).map(REGION_TO_COUNTRY).fillna("UNITED STATES")

    rows = []
    for i, row in df.iterrows():
        uid = str(row["user_id"])
        base_date = row["record_date"]

        # create a month sequence ending at record_date month
        start_month = (base_date.to_period("M") - (months_per_user - 1)).to_timestamp()
        months = pd.date_range(start_month, periods=months_per_user, freq="MS")

        base_income = float(row["monthly_income_usd"])
        base_exp = float(row["monthly_expenses_usd"])

        # Generate a smooth-ish series with noise
        for m in months:
            # multiplicative noise around base expense
            eps = float(base_exp * (1.0 + rng.normal(0, noise_std)))
            inc = float(base_income * (1.0 + rng.normal(0, noise_std / 2)))

            rows.append({
                "user_id": uid,
                "txn_date": m.date().isoformat(),
                "amount": max(eps, 0.0),
                "currency": default_currency,
                "merchant": "MONTHLY_TOTAL",
                "category": "total_spend",
                "city": pd.NA,
                "region": str(row["region"]),
                "country": str(country.loc[i]).upper(),
                "income_monthly": max(inc, 0.0),
                "household_size": 1,
            })

    out = pd.DataFrame(rows)
    return out
