import pandas as pd

from src.validate import validate_df, coerce_to_canonical
from src.features import build_monthly_features
from src.macro import load_cost_of_living_macro, attach_macro_by_country

df = pd.read_csv("data/raw/synthetic_personal_finance_dataset 13.csv")
validate_df(df)
df = coerce_to_canonical(df)

monthly = build_monthly_features(df)

macro = load_cost_of_living_macro("data/external/cost-of-living.csv")

print("\n--- PERSONAL (monthly) unique countries (top 30) ---")
print(monthly["country"].astype(str).str.upper().value_counts().head(30))

print("\n--- MACRO unique countries (top 30) ---")
print(macro["country"].astype(str).str.upper().value_counts().head(30))

# Check join hit rate
merged = monthly.merge(macro, on="country", how="left", indicator=True)
print("\n--- JOIN HIT RATE ---")
print(merged["_merge"].value_counts())
print("\nMissing macro rows:", merged["rent_index"].isna().sum(), "out of", len(merged))
