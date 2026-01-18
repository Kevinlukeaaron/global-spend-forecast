# src/macro.py

import pandas as pd

MACRO_COLS = ["rent_index", "food_index", "transport_index", "inflation"]

def load_cost_of_living_macro(path: str = "data/external/cost-of-living.csv") -> pd.DataFrame:
    """
    Loads the cost-of-living dataset (city,country,x1..x55) and produces
    country-level macro features: rent/food/transport/inflation.

    Output columns: country, rent_index, food_index, transport_index, inflation
    """
    df = pd.read_csv(path)

    # Normalize country codes/names for joining
    df["country"] = df["country"].astype(str).str.strip().str.upper()

    # Ensure numeric
    for c in [f"x{i}" for i in range(1, 56) if f"x{i}" in df.columns]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Simple, explainable aggregation (defensible for report)
    df["rent_index"] = df[["x1", "x2", "x3"]].mean(axis=1)
    df["food_index"] = df[["x4", "x5", "x6", "x7"]].mean(axis=1)
    df["transport_index"] = df[["x8", "x9", "x10"]].mean(axis=1)

    # Inflation proxy: if x27 exists use it, else fallback to 0
    if "x27" in df.columns:
        df["inflation"] = df["x27"]
    else:
        df["inflation"] = 0.0

    # Collapse city -> country by median (robust to outlier cities)
    out = (
        df.groupby("country")[MACRO_COLS]
        .median(numeric_only=True)
        .reset_index()
    )

    return out


def attach_macro_by_country(monthly: pd.DataFrame, macro_country: pd.DataFrame) -> pd.DataFrame:
    """
    Left join monthly features with country-level macro features on (country).
    If macro missing, fill with medians so model always runs.
    """
    m = monthly.copy()
    m["country"] = m["country"].astype(str).str.strip().str.upper()

    out = m.merge(macro_country, on="country", how="left")

    for c in MACRO_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out[c] = out[c].fillna(out[c].median())

    return out
