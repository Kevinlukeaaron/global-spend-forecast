import pandas as pd
from src.validate import validate_df, coerce_to_canonical

df = pd.read_csv("data/raw/sample_manual.csv")
validate_df(df)
out = coerce_to_canonical(df)
print(out.head())
print("✅ ingestion contract works")
