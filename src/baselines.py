# src/baselines.py

import pandas as pd


def last_month_baseline(panel: pd.DataFrame) -> pd.Series:
    """
    Predict next month spend as last month's spend.
    """
    return panel["spend_total"]


def moving_average_baseline(panel: pd.DataFrame, window: int = 3) -> pd.Series:
    """
    Predict next month spend as rolling mean of previous months.
    Uses per-user history.
    """
    panel = panel.sort_values(["user_id", "month"]).copy()

    preds = (
        panel
        .groupby("user_id")["spend_total"]
        .rolling(window=window, min_periods=1)
        .mean()
        .shift(1)
        .reset_index(level=0, drop=True)
    )

    return preds
