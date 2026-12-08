
# ==========================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 3 - BASELINE MODEL
# ==========================================

import pandas as pd
import numpy as np
import time

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# Step 1: Start timer
start_time = time.time()

# Step 2: Load dataset
df = pd.read_csv("data/hour.csv")

# Step 3: Prepare date and time
df["dteday"] = pd.to_datetime(df["dteday"])

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").reset_index(drop=True)

# Step 4: Create training and testing split
last_date = df["dteday"].max()

test_start = last_date - pd.Timedelta(days=27)

train = df[df["dteday"] < test_start].copy()

test = df[df["dteday"] >= test_start].copy()

# Step 5: Create all 672 expected test timestamps
test_hours = pd.date_range(
    start=test_start,
    end=last_date + pd.Timedelta(hours=23),
    freq="h"
)

# Step 6: Create historical rental lookup
history = df.set_index("datetime")["cnt"]

# Step 7: Generate baseline predictions
predictions = []

for current_time in test_hours:

    previous_week = current_time - pd.Timedelta(hours=168)

    # Use the same hour from last week
    if previous_week in history.index:

        prediction = history.loc[previous_week]

    else:

        # Fallback: historical median for the
        # same weekday and hour from training data

        weekday = (current_time.dayofweek + 1) % 7

        same_time = train[
            (train["weekday"] == weekday) &
            (train["hr"] == current_time.hour)
        ]

        prediction = same_time["cnt"].median()

    predictions.append(prediction)

# Step 8: Create forecast dataframe
forecast = pd.DataFrame({
    "datetime": test_hours,
    "predicted_cnt": predictions
})

# Step 9: Add actual rental values
actual = test[["datetime", "cnt"]].rename(
    columns={"cnt": "actual_cnt"}
)

forecast = forecast.merge(
    actual,
    on="datetime",
    how="left"
)

# Step 10: Evaluate only available actual values
valid = forecast.dropna(
    subset=["actual_cnt", "predicted_cnt"]
)

mae = mean_absolute_error(
    valid["actual_cnt"],
    valid["predicted_cnt"]
)

rmse = np.sqrt(
    mean_squared_error(
        valid["actual_cnt"],
        valid["predicted_cnt"]
    )
)

# Step 11: Calculate execution time
runtime = time.time() - start_time

# Step 12: Display results
print("\nBASELINE MODEL RESULTS")

print("Expected forecast hours:", len(forecast))

print("Available actual values:", len(valid))

print("Missing actual values:",
      forecast["actual_cnt"].isna().sum())

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("Execution time:", round(runtime, 3), "seconds")

# Step 13: Save predictions
forecast.to_csv(
    "outputs/baseline_forecasts.csv",
    index=False
)

print("\nForecast saved successfully!")

print("\nFIRST 10 FORECASTS")
print(forecast.head(10))
