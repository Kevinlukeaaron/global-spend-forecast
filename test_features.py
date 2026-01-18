import pandas as pd
from src.validate import validate_df, coerce_to_canonical
from src.features import build_monthly_features

df = pd.read_csv("data/raw/sample_manual.csv")

validate_df(df)
df = coerce_to_canonical(df)

monthly = build_monthly_features(df)

print(monthly)
print("✅ monthly features built")
