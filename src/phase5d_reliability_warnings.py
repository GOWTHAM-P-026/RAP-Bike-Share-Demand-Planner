
# ==================================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 5D - RELIABILITY WARNINGS
# ==================================================

import pandas as pd
import numpy as np
import os

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

forecast = pd.read_csv(
    "outputs/gradient_boosting_forecasts.csv",
    parse_dates=["datetime"]
)

forecast_inputs = pd.read_csv(
    "outputs/explanation_inputs.csv",
    parse_dates=["datetime"]
)

training = pd.read_csv(
    "outputs/training_feature_reference.csv"
)

# Combine forecast predictions with their input features
df = forecast.merge(
    forecast_inputs,
    on="datetime",
    how="inner"
)

# --------------------------------------------------
# 2. DEFINE FEATURES TO CHECK
# --------------------------------------------------

historical_features = ["lag_24", "lag_168"]

# Store training limits for each historical feature
limits = {}

for feature in historical_features:

    lower_limit = training[feature].quantile(0.01)
    upper_limit = training[feature].quantile(0.99)

    limits[feature] = {
        "lower": lower_limit,
        "upper": upper_limit
    }

    print(f"\n{feature} training range:")
    print(f"1st percentile: {lower_limit:.2f}")
    print(f"99th percentile: {upper_limit:.2f}")

# --------------------------------------------------
# 3. CHECK EACH FORECAST INPUT
# --------------------------------------------------

df["warning_messages"] = ""

for feature in historical_features:

    lower = limits[feature]["lower"]
    upper = limits[feature]["upper"]

    warning_column = feature + "_warning"

    df[warning_column] = (
        (df[feature] < lower) |
        (df[feature] > upper)
    )

    df.loc[
        df[warning_column],
        "warning_messages"
    ] += feature + " is outside its usual training range; "

# --------------------------------------------------
# 4. CHECK UNSEEN CALENDAR COMBINATIONS
# --------------------------------------------------

calendar_features = [
    "weekday_ml",
    "holiday",
    "workingday"
]

training_combinations = set(
    map(
        tuple,
        training[calendar_features].drop_duplicates().values
    )
)

df["calendar_combination"] = list(
    zip(
        df["weekday_ml"],
        df["holiday"],
        df["workingday"]
    )
)

df["unseen_calendar_pattern"] = (
    ~df["calendar_combination"].isin(training_combinations)
)

df.loc[
    df["unseen_calendar_pattern"],
    "warning_messages"
] += "Calendar combination not seen in training; "

# --------------------------------------------------
# 5. CREATE ROW-LEVEL RELIABILITY STATUS
# --------------------------------------------------

warning_columns = [
    "lag_24_warning",
    "lag_168_warning",
    "unseen_calendar_pattern"
]

df["warning_count"] = df[warning_columns].sum(axis=1)

df["reliability_status"] = np.where(
    df["warning_count"] > 0,
    "Caution",
    "No input-range warning"
)

# Weather limitation applies to every forecast
df["weather_limitation"] = (
    "Weather is not included in this model. "
    "Unexpected weather may affect actual demand."
)

# --------------------------------------------------
# 6. CREATE DAILY SUMMARY
# --------------------------------------------------

daily = df.groupby(
    df["datetime"].dt.date
).agg(
    predicted_daily_rentals=("predicted_cnt", "sum"),
    hours_with_warnings=("warning_count",
                         lambda x: (x > 0).sum()),
    total_warning_count=("warning_count", "sum")
).reset_index()

daily.rename(
    columns={"datetime": "date"},
    inplace=True
)

daily["reliability_status"] = np.where(
    daily["hours_with_warnings"] > 0,
    "Caution - review this day's forecast",
    "No input-range warning"
)

daily["weather_limitation"] = (
    "Weather is not included; actual demand may differ "
    "during unusual weather."
)

# --------------------------------------------------
# 7. SAVE OUTPUTS
# --------------------------------------------------

os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/hourly_reliability_warnings.csv",
    index=False
)

daily.to_csv(
    "outputs/daily_reliability_warnings.csv",
    index=False
)

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n===================================")
print("PHASE 5D - RELIABILITY CHECK RESULTS")
print("===================================")

print("\nTotal forecast hours:", len(df))

print(
    "Hours with warnings:",
    (df["warning_count"] > 0).sum()
)

print(
    "Hours without input-range warnings:",
    (df["warning_count"] == 0).sum()
)

print("\nDAILY RELIABILITY SUMMARY")
print(daily.head(10).to_string(index=False))

print("\nSaved files:")
print("outputs/hourly_reliability_warnings.csv")
print("outputs/daily_reliability_warnings.csv")
