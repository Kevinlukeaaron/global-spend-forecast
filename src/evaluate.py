# src/evaluate.py

import numpy as np
import pandas as pd

def mae(y, yhat):
    return float(np.mean(np.abs(y - yhat)))

def rmse(y, yhat):
    return float(np.sqrt(np.mean((y - yhat) ** 2)))

def pinball_loss(y, yhat, q):
    diff = y - yhat
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))

def coverage(y, p10, p90):
    return float(np.mean((y >= p10) & (y <= p90)))

def summarize(pred_df: pd.DataFrame) -> dict:
    y = pred_df["target_spend_next"].values

    return {
        "MAE_P50": mae(y, pred_df["pred_p50"].values),
        "RMSE_P50": rmse(y, pred_df["pred_p50"].values),
        "Pinball_P10": pinball_loss(y, pred_df["pred_p10"].values, 0.1),
        "Pinball_P50": pinball_loss(y, pred_df["pred_p50"].values, 0.5),
        "Pinball_P90": pinball_loss(y, pred_df["pred_p90"].values, 0.9),
        "Coverage_P10_P90": coverage(
            y,
            pred_df["pred_p10"].values,
            pred_df["pred_p90"].values,
        ),
        "N": int(len(pred_df)),
    }
