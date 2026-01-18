print("🚀 script started")

import pandas as pd
from src.validate import validate_df, coerce_to_canonical
from src.features import build_monthly_features
from src.targets import add_next_month_targets

print("📂 reading CSV...")
df = pd.read_csv("data/raw/sample_manual.csv")
print("rows:", len(df), "cols:", len(df.columns))

print("✅ validating...")
validate_df(df)
df = coerce_to_canonical(df)
print("after canonical -> rows:", len(df), "cols:", len(df.columns))

print("🧱 building monthly features...")
monthly = build_monthly_features(df)
print("monthly rows:", len(monthly))
print("monthly months:", monthly["month"].nunique() if "month" in monthly.columns else "no month col")

print("🎯 building model panel (targets)...")
panel = add_next_month_targets(monthly)
print("panel rows:", len(panel))

print("\nMONTHLY FEATURES COLUMNS:")
print(list(monthly.columns))

print("\nMODEL PANEL COLUMNS:")
print(list(panel.columns))

print("\n✅ DONE")
