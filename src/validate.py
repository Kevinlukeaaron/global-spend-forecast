# src/validate.py

import pandas as pd
from src.schema import REQUIRED_COLUMNS, CANONICAL_COLUMNS
from src.categories import ALLOWED_CATEGORIES


def validate_df(df: pd.DataFrame) -> None:
    # 1) Required columns check
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # 2) Type and format checks
    df["txn_date"] = pd.to_datetime(df["txn_date"], errors="raise").dt.date
    df["amount"] = pd.to_numeric(df["amount"], errors="raise")

    # 3) Null sanity checks
    if df["currency"].isna().any():
        raise ValueError("currency contains nulls")
    if df["country"].isna().any():
        raise ValueError("country contains nulls")

    # 4) Category validation
    bad = (
        df.loc[~df["category"].isin(ALLOWED_CATEGORIES), "category"]
        .dropna()
        .unique()
        .tolist()
    )
    if bad:
        raise ValueError(
            f"Unknown categories: {bad}. Allowed: {sorted(ALLOWED_CATEGORIES)}"
        )


def coerce_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in CANONICAL_COLUMNS:
        if c not in out.columns:
            out[c] = pd.NA
    return out[CANONICAL_COLUMNS]
