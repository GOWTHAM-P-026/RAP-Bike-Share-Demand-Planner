
# ==================================================
# RAP BIKE-SHARE DEMAND PLANNER
# THREE MODEL PERFORMANCE COMPARISON
# ==================================================

import pandas as pd
import numpy as np
import os
import time

files = {
    "Baseline": "outputs/baseline_forecasts.csv",
    "Gradient Boosting": "outputs/gradient_boosting_forecasts.csv",
    "SARIMA": "outputs/sarima_rolling_forecasts.csv"
}

results = []

print("\n========================================")
print("THREE MODEL COMPARISON")
print("========================================")

for model_name, file_path in files.items():

    df = pd.read_csv(file_path, parse_dates=["datetime"])

    # Remove rows without actual or predicted values
    df = df.dropna(
        subset=["actual_cnt", "predicted_cnt"]
    )

    errors = df["actual_cnt"] - df["predicted_cnt"]

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "Valid_Hours": len(df)
    })

    print(f"\n{model_name}")
    print("Valid hours:", len(df))
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

# --------------------------------------------------
# SAVE COMPARISON
# --------------------------------------------------

comparison = pd.DataFrame(results)

os.makedirs("outputs", exist_ok=True)

comparison.to_csv(
    "outputs/final_model_comparison.csv",
    index=False
)

print("\n========================================")
print("FINAL COMPARISON TABLE")
print("========================================")

print(comparison.to_string(index=False))

print("\nSaved: outputs/final_model_comparison.csv")
