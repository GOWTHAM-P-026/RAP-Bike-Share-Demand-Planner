
# ==============================================
# RAP BIKE-SHARE DEMAND PLANNER
# SARIMA - ROLLING 24-HOUR FORECAST
# ==============================================

import pandas as pd
import numpy as np
import time

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

start_time = time.time()

# 1. Load dataset
df = pd.read_csv("data/hour.csv")

df["dteday"] = pd.to_datetime(df["dteday"])

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime").set_index("datetime")

# 2. Create complete hourly series
full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

series = df["cnt"].reindex(full_index)

# 3. Training and testing split
last_date = full_index.max().normalize()

test_start = last_date - pd.Timedelta(days=27)

train_series = series[
    series.index < test_start
].interpolate(method="time")

test_series = series[
    series.index >= test_start
]

# 4. Train SARIMA once
model = SARIMAX(
    train_series,
    order=(1, 0, 1),
    seasonal_order=(1, 0, 1, 24),
    enforce_stationarity=False,
    enforce_invertibility=False
)

fitted_model = model.fit(
    disp=False,
    maxiter=50
)

# 5. Rolling 24-hour forecasts
all_predictions = []

for day in pd.date_range(
    start=test_start,
    end=last_date,
    freq="D"
):

    # Forecast the next 24 hours
    forecast = fitted_model.get_forecast(
        steps=24
    )

    daily_predictions = forecast.predicted_mean

    # Save predictions before updating history
    for timestamp, prediction in daily_predictions.items():

        all_predictions.append({
            "datetime": timestamp,
            "predicted_cnt": max(0, prediction)
        })

    # Get actual observations for this completed day
    day_endog = test_series.loc[
        day:day + pd.Timedelta(hours=23)
    ]

    # Update model state without refitting
    fitted_model = fitted_model.append(
        day_endog,
        refit=False
    )

# 6. Create forecast dataframe
forecast_df = pd.DataFrame(all_predictions)

actual_df = test_series.rename(
    "actual_cnt"
).reset_index()

actual_df.columns = ["datetime", "actual_cnt"]

forecast_df = forecast_df.merge(
    actual_df,
    on="datetime",
    how="left"
)

# 7. Evaluate
valid = forecast_df.dropna(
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

runtime = time.time() - start_time

# 8. Display results
print("\nROLLING SARIMA RESULTS")

print("Forecast hours:", len(forecast_df))

print("Available actual values:", len(valid))

print("Missing actual values:",
      forecast_df["actual_cnt"].isna().sum())

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("Execution time:", round(runtime, 2), "seconds")

# 9. Save results
forecast_df.to_csv(
    "outputs/sarima_rolling_forecasts.csv",
    index=False
)

print("\nRolling SARIMA forecasts saved!")

print(forecast_df.head(10))
