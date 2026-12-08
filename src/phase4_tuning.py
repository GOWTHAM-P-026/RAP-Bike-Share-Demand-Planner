
# ==================================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 4 - HYPERPARAMETER TUNING
# ==================================================

import pandas as pd
import numpy as np
import time
from itertools import product

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

start_time = time.time()

# STEP 1: LOAD DATA
df = pd.read_csv("data/hour.csv")

df["dteday"] = pd.to_datetime(df["dteday"])

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime")

# STEP 2: CREATE COMPLETE HOURLY DATA
full_index = pd.date_range(
    start=df["datetime"].min(),
    end=df["datetime"].max(),
    freq="h"
)

hourly = (
    df.set_index("datetime")
    .reindex(full_index)
)

hourly.index.name = "datetime"

hourly["dteday"] = hourly.index.normalize()

hourly["hr"] = hourly.index.hour

# STEP 3: CALENDAR INFORMATION
daily_info = df.groupby("dteday")[
    ["season", "holiday", "workingday"]
].first()

for column in ["season", "holiday", "workingday"]:

    hourly[column] = hourly["dteday"].map(
        daily_info[column]
    )

# STEP 4: FEATURES
hourly["hour"] = hourly.index.hour

hourly["weekday_ml"] = hourly.index.dayofweek

hourly["month_ml"] = hourly.index.month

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

# STEP 5: VALIDATION SPLIT
last_date = hourly.index.max().normalize()

test_start = last_date - pd.Timedelta(days=27)

validation_start = test_start - pd.Timedelta(days=14)

train = hourly[
    hourly.index < validation_start
].copy()

validation = hourly[
    (hourly.index >= validation_start) &
    (hourly.index < test_start)
].copy()

train = train.dropna(
    subset=features + ["cnt"]
)

X_train = train[features]

y_train = train["cnt"]

# STEP 6: TUNING SETTINGS
tree_values = [100, 200, 300]

learning_values = [0.03, 0.05, 0.1]

depth_values = [3, 5, 7]

results = []

print("\nPHASE 4 - HYPERPARAMETER TUNING")

print("Training records:", len(train))

print("Validation days:", 14)

print("Testing combinations: 27")

# STEP 7: TEST ALL COMBINATIONS
for trees, learning, depth in product(
    tree_values,
    learning_values,
    depth_values
):

    model = GradientBoostingRegressor(
        n_estimators=trees,
        learning_rate=learning,
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Start with training history only
    history = (
        hourly.loc[
            hourly.index < validation_start,
            "cnt"
        ]
        .dropna()
        .to_dict()
    )

    fallback = (
        train.groupby(
            ["weekday_ml", "hour"]
        )["cnt"].median().to_dict()
    )

    def get_past_rentals(past_time):

        if past_time in history:
            return history[past_time]

        return fallback[
            (past_time.dayofweek, past_time.hour)
        ]

    predictions = []
    actuals = []

    # Rolling validation forecast
    for day in pd.date_range(
        validation_start,
        test_start - pd.Timedelta(days=1),
        freq="D"
    ):

        daily_rows = []

        # Generate all 24 predictions first
        for hour in range(24):

            current_time = day + pd.Timedelta(
                hours=hour
            )

            calendar = daily_info.loc[day]

            daily_rows.append({

                "hour": hour,

                "weekday_ml": current_time.dayofweek,

                "month_ml": current_time.month,

                "season": calendar["season"],

                "holiday": calendar["holiday"],

                "workingday": calendar["workingday"],

                "lag_24": get_past_rentals(
                    current_time - pd.Timedelta(hours=24)
                ),

                "lag_168": get_past_rentals(
                    current_time - pd.Timedelta(hours=168)
                )
            })

        X_day = pd.DataFrame(daily_rows)

        daily_predictions = np.maximum(
            model.predict(X_day), 0
        )

        predictions.extend(daily_predictions)

        # Add actuals only after all 24 predictions
        actual_today = validation.loc[
            day:day + pd.Timedelta(hours=23),
            "cnt"
        ]

        actuals.extend(actual_today.tolist())

        for timestamp, value in actual_today.items():

            if pd.notna(value):
                history[timestamp] = value

    # STEP 8: CALCULATE ERRORS
    actuals = np.array(actuals, dtype=float)

    predictions = np.array(predictions)

    valid_mask = ~np.isnan(actuals)

    mae = mean_absolute_error(
        actuals[valid_mask],
        predictions[valid_mask]
    )

    rmse = np.sqrt(
        mean_squared_error(
            actuals[valid_mask],
            predictions[valid_mask]
        )
    )

    results.append({

        "n_estimators": trees,

        "learning_rate": learning,

        "max_depth": depth,

        "MAE": mae,

        "RMSE": rmse
    })

    print(
        f"Trees={trees}, "
        f"Learning={learning}, "
        f"Depth={depth}, "
        f"MAE={mae:.2f}, "
        f"RMSE={rmse:.2f}"
    )

# STEP 9: COMPARE RESULTS
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE"
)

# STEP 10: BEST SETTINGS
best = results_df.iloc[0]

print("\nBEST HYPERPARAMETERS")

print("Number of trees:", int(best["n_estimators"]))

print("Learning rate:", best["learning_rate"])

print("Maximum depth:", int(best["max_depth"]))

print("Best validation MAE:", round(best["MAE"], 2))

print("Best validation RMSE:", round(best["RMSE"], 2))

# STEP 11: SAVE RESULTS
results_df.to_csv(
    "outputs/tuning_results.csv",
    index=False
)

runtime = time.time() - start_time

print("\nTUNING RESULTS SAVED SUCCESSFULLY!")

print("Total combinations:", len(results_df))

print("Execution time:", round(runtime, 2), "seconds")

print("\nTOP 10 CONFIGURATIONS")

print(results_df.head(10).to_string(index=False))

print("\nPHASE 4 COMPLETED")
