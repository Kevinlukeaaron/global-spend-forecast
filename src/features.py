# src/features.py

import pandas as pd


def build_monthly_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()

    # ensure datetime
    d["txn_date"] = pd.to_datetime(d["txn_date"], errors="raise")
    d["month"] = d["txn_date"].dt.to_period("M").dt.to_timestamp()

    # aggregate per user per month
    monthly = (
        d.groupby(["user_id", "country", "month"], as_index=False)
        .agg(
            spend_total=("amount", "sum"),
            txn_count=("amount", "size"),
            spend_mean=("amount", "mean"),
            spend_std=("amount", "std"),
            income_monthly=("income_monthly", "max"),
            household_size=("household_size", "max"),
        )
    )

    # clean NaNs
    monthly["spend_std"] = monthly["spend_std"].fillna(0.0)
    monthly["income_monthly"] = pd.to_numeric(monthly["income_monthly"], errors="coerce")
    monthly["household_size"] = pd.to_numeric(
        monthly["household_size"], errors="coerce"
    )

    # ratios (core signal)
    denom = monthly["income_monthly"].replace({0: pd.NA})
    monthly["spend_ratio"] = monthly["spend_total"] / denom

    return monthly
