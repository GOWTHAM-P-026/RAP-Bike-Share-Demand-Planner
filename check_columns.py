
import pandas as pd

files = [
    "baseline_forecasts.csv",
    "gradient_boosting_forecasts.csv",
    "sarima_rolling_forecasts.csv",
    "model_comparison.csv"
]

for file in files:

    print("\n================================")
    print("FILE:", file)
    print("================================")

    df = pd.read_csv("outputs/" + file)

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))
