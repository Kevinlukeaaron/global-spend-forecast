# src/lags.py

import pandas as pd


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["user_id", "month"]).copy()

    # lag 1
    p["lag1_spend_total"] = p.groupby("user_id")["spend_total"].shift(1)

    # rolling stats on past spend (shifted so no leakage)
    rolling = (
        p.groupby("user_id")["spend_total"]
        .rolling(window=3, min_periods=1)
        .agg(["mean", "std"])
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    p["ma3_spend_total"] = rolling["mean"]
    p["std3_spend_total"] = rolling["std"].fillna(0.0)

    # fill initial missing lag1 with ma3 (or 0 if needed)
    p["lag1_spend_total"] = p["lag1_spend_total"].fillna(p["ma3_spend_total"]).fillna(0.0)
    p["ma3_spend_total"] = p["ma3_spend_total"].fillna(0.0)

    return p
