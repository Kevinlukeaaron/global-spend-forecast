# src/targets.py

import pandas as pd


def add_next_month_targets(monthly: pd.DataFrame) -> pd.DataFrame:
    m = monthly.sort_values(["user_id", "month"]).copy()

    # Predict next month's spend_total
    m["target_spend_next"] = m.groupby("user_id")["spend_total"].shift(-1)

    # Drop last month per user (no future label)
    m = m.dropna(subset=["target_spend_next"]).reset_index(drop=True)
    return m
