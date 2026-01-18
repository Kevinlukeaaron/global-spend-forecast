# src/model_xgb.py

import numpy as np
import pandas as pd

try:
    from xgboost import XGBRegressor
except ImportError as e:
    raise ImportError(
        "xgboost is not installed. Run: pip install xgboost"
    ) from e


FEATURE_COLS = [
    "income_monthly",
    "household_size",
    "txn_count",
    "spend_mean",
    "spend_std",
    "spend_ratio",
    "rent_index",
    "food_index",
    "transport_index",
    "inflation",
    "lag1_spend_total",
    "ma3_spend_total",
    "std3_spend_total",
]


def prepare_xy(df: pd.DataFrame):
    X = df[FEATURE_COLS].copy()

    X["income_monthly"] = X["income_monthly"].fillna(X["income_monthly"].median())
    X["household_size"] = X["household_size"].fillna(1)

    for c in FEATURE_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    X = X.fillna(0.0)
    y = df["target_spend_next"].astype(float).values
    return X, y


def train_xgb(train_df: pd.DataFrame, seed: int = 42):
    X_train, y_train = prepare_xy(train_df)

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)

    # Build uncertainty bands from training residuals (simple + defensible)
    yhat_train = model.predict(X_train)
    resid = y_train - yhat_train

    q10 = float(np.quantile(resid, 0.10))
    q90 = float(np.quantile(resid, 0.90))

    return model, (q10, q90)


def predict_xgb(model, resid_q, df: pd.DataFrame) -> pd.DataFrame:
    X, y = prepare_xy(df)

    out = df[["user_id", "country", "month", "spend_total", "target_spend_next"]].copy()

    p50 = model.predict(X)
    q10, q90 = resid_q

    # Interval = point prediction +/- learned residual quantiles
    out["pred_p50"] = p50
    out["pred_p10"] = p50 + q10
    out["pred_p90"] = p50 + q90

    return out
