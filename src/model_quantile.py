# src/model_quantile.py

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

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

    # basic imputations
    X["income_monthly"] = X["income_monthly"].fillna(X["income_monthly"].median())
    X["household_size"] = X["household_size"].fillna(1)

    # Ensure numeric macro & lag cols
    for c in ["rent_index", "food_index", "transport_index", "inflation",
              "lag1_spend_total", "ma3_spend_total", "std3_spend_total"]:
        if c not in X.columns:
            X[c] = 0.0
        X[c] = pd.to_numeric(X[c], errors="coerce")

    X = X.fillna(0.0)

    y = df["target_spend_next"].astype(float)
    return X, y

def train_quantile_models(train_df: pd.DataFrame):
    X, y = prepare_xy(train_df)

    models = {}
    for q in [0.1, 0.5, 0.9]:
        model = GradientBoostingRegressor(
            loss="quantile",
            alpha=q,
            n_estimators=200,      # reduced for speed
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )
        model.fit(X, y)
        models[q] = model

    return models

def predict(models, df: pd.DataFrame) -> pd.DataFrame:
    X, _ = prepare_xy(df)

    out = df[["user_id", "country", "month", "spend_total", "target_spend_next"]].copy()
    out["pred_p10"] = models[0.1].predict(X)
    out["pred_p50"] = models[0.5].predict(X)
    out["pred_p90"] = models[0.9].predict(X)
    return out
