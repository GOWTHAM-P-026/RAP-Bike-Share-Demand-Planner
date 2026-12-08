
# ==================================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 3 - MODEL 2: GRADIENT BOOSTING
# CORRECTED ROLLING 24-HOUR FORECAST
# ==================================================
import joblib
import os
import pandas as pd
import numpy as np
import time

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

start_time = time.time()

# STEP 1: LOAD DATASET
df = pd.read_csv("data/hour.csv")

df["dteday"] = pd.to_datetime(df["dteday"])

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").reset_index(drop=True)

# STEP 2: CREATE COMPLETE HOURLY TIMELINE
full_index = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

hourly = df.set_index("datetime").reindex(full_index)

hourly.index.name = "datetime"

hourly["dteday"] = hourly.index.normalize()
hourly["hr"] = hourly.index.hour

# STEP 3: RESTORE CALENDAR INFORMATION
daily_info = df.groupby("dteday")[
    ["season", "holiday", "workingday"]
].first()

for column in ["season", "holiday", "workingday"]:
    hourly[column] = hourly["dteday"].map(
        daily_info[column]
    )

# STEP 4: CREATE FEATURES
hourly["hour"] = hourly.index.hour

hourly["weekday_ml"] = hourly.index.dayofweek

hourly["month_ml"] = hourly.index.month

# Exact 24-hour and 168-hour historical lags
hourly["lag_24"] = hourly["cnt"].shift(24)

hourly["lag_168"] = hourly["cnt"].shift(168)

features = [
    "hour",
    "weekday_ml",
    "month_ml",
    "season",
    "holiday",
    "workingday",
    "lag_24",
    "lag_168"
]

target = "cnt"

# STEP 5: TRAINING AND TESTING SPLIT
last_date = hourly.index.max().normalize()

test_start = last_date - pd.Timedelta(days=27)

train = hourly[
    hourly.index < test_start
].copy()

test = hourly[
    hourly.index >= test_start
].copy()

train = train.dropna(subset=features + [target])
# Save training feature ranges for reliability checks
os.makedirs("outputs", exist_ok=True)

train[features].to_csv(
    "outputs/training_feature_reference.csv",
    index=False
)

print("Training feature reference saved.")

# STEP 6: TRAIN GRADIENT BOOSTING MODEL
model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=7,
    random_state=42
)

model.fit(
    train[features],
    train[target]
)

# STEP 7: CREATE HISTORICAL LOOKUP
# IMPORTANT: Only training actual values are loaded initially.

history = (
    hourly.loc[hourly.index < test_start, "cnt"]
    .dropna()
    .to_dict()
)

# Fallback values from training data only
fallback = (
    train.groupby(["weekday_ml", "hour"])["cnt"]
    .median()
    .to_dict()
)

def get_past_rentals(past_time):

    # Use historical value if available
    if past_time in history:
        return history[past_time]

    # Otherwise use training-only median
    key = (
        past_time.dayofweek,
        past_time.hour
    )

    return fallback[key]

# STEP 8: ROLLING 24-HOUR FORECAST

all_predictions = []
explanation_rows = []

test_days = pd.date_range(
    start=test_start,
    end=last_date,
    freq="D"
)

for current_day in test_days:

    daily_rows = []

    # Create 24 hourly input rows for this day
    for hour in range(24):

        current_time = current_day + pd.Timedelta(hours=hour)

        previous_day = current_time - pd.Timedelta(hours=24)
        previous_week = current_time - pd.Timedelta(hours=168)

        calendar = daily_info.loc[current_day]

        daily_rows.append({
            "hour": hour,
            "weekday_ml": current_time.dayofweek,
            "month_ml": current_time.month,
            "season": calendar["season"],
            "holiday": calendar["holiday"],
            "workingday": calendar["workingday"],
            "lag_24": get_past_rentals(previous_day),
            "lag_168": get_past_rentals(previous_week)
        })

    # Convert today's 24 rows into a DataFrame
    X_day = pd.DataFrame(daily_rows)

    # Predict all 24 hours
    predictions = model.predict(X_day)
    predictions = np.maximum(predictions, 0)

    # Save explanation inputs for these 24 predictions
    for hour in range(24):

        explanation_rows.append({
            "datetime": current_day + pd.Timedelta(hours=hour),
            **X_day.iloc[hour].to_dict()
        })

    # Save today's predictions
    for hour, prediction in enumerate(predictions):

        current_time = current_day + pd.Timedelta(hours=hour)

        all_predictions.append({
            "datetime": current_time,
            "predicted_cnt": prediction
        })

    # Update history only AFTER today's 24-hour forecast
    actual_today = test.loc[
        current_day:current_day + pd.Timedelta(hours=23),
        "cnt"
    ]

    for timestamp, actual_value in actual_today.items():

        if pd.notna(actual_value):
            history[timestamp] = actual_value


# STEP 9: CREATE FORECAST DATAFRAME
print("\nFORECAST DEBUG CHECK")
print("Total predictions:", len(all_predictions))

print("First prediction:", all_predictions[0])
print("Last prediction:", all_predictions[-1])

debug_df = pd.DataFrame(all_predictions)

print("\nForecast count per day:")
print(
    debug_df.groupby(
        debug_df["datetime"].dt.date
    ).size()
)

forecast = pd.DataFrame(all_predictions)

actual = (
    test["cnt"]
    .rename("actual_cnt")
    .reset_index()
)

actual.columns = ["datetime", "actual_cnt"]

forecast = forecast.merge(
    actual,
    on="datetime",
    how="left"
)

# STEP 10: EVALUATION
valid = forecast.dropna(
    subset=["actual_cnt"]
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

runtime = time.time() - start_time

# STEP 11: DISPLAY RESULTS
print("\nROLLING GRADIENT BOOSTING RESULTS")

print("Forecast hours:", len(forecast))

print("Available actual values:", len(valid))

print(
    "Missing actual values:",
    forecast["actual_cnt"].isna().sum()
)

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("Execution time:", round(runtime, 2), "seconds")

# STEP 12: SAVE FORECASTS
forecast.to_csv(
    "outputs/gradient_boosting_forecasts.csv",
    index=False
)

print("\nRolling forecast saved successfully!")

print("\nFIRST 10 FORECASTS")

print(forecast.head(10))

# STEP 13: FEATURE IMPORTANCE
importance = pd.DataFrame({

    "Feature": features,

    "Importance": model.feature_importances_

})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")

print(importance)

print("\nROLLING GRADIENT BOOSTING COMPLETED")

# SAVE MODEL FOR EXPLAINABILITY

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# Save trained model
joblib.dump(
    model,
    "models/gradient_boosting_model.pkl"
)

# Save the input features used for predictions
explanation_data = pd.DataFrame(explanation_rows)

explanation_data.to_csv(
    "outputs/explanation_inputs.csv",
    index=False
)

print("Explanation inputs saved successfully!")

explanation_data.to_csv(
    "outputs/explanation_inputs.csv",
    index=False
)

print("\nMODEL SAVED SUCCESSFULLY!")
print("EXPLANATION INPUTS SAVED SUCCESSFULLY!")