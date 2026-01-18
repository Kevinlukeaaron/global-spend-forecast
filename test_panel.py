import pandas as pd
from src.validate import validate_df, coerce_to_canonical
from src.features import build_monthly_features
from src.targets import add_next_month_targets

df = pd.read_csv("data/raw/sample_manual.csv")
validate_df(df)
df = coerce_to_canonical(df)

monthly = build_monthly_features(df)
panel = add_next_month_targets(monthly)

print(monthly.tail(10))
print("\n--- panel with targets ---")
print(panel.tail(10))
print("\n✅ targets created")
