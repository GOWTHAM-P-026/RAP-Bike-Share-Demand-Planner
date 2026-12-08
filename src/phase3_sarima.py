
# ==========================================
# RAP BIKE-SHARE DEMAND PLANNER
# MODEL 3 - SARIMA
# ==========================================

import pandas as pd
import numpy as np
import time

from statsmodels.tsa.statespace.sarimax import SARIMAX

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

start_time = time.time()

# Step 1: Load dataset
df = pd.read_csv("data/hour.csv")

df["dteday"] = pd.to_datetime(df["dteday"])

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

df = df.sort_values("datetime")

# Step 2: Create complete hourly time series
df = df.set_index("datetime")

full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

# Missing observations remain missing
series = df["cnt"].reindex(full_index)

# Step 3: Split training and testing
last_date = full_index.max().normalize()

test_start = last_date - pd.Timedelta(days=27)

train_series = series[
    series.index < test_start
]

test_series = series[
    series.index >= test_start
]

# Step 4: Fill missing values in training only
train_series = train_series.interpolate(
    method="time"
)

# Step 5: Train SARIMA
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

# Step 6: Generate 672 hourly forecasts
forecast = fitted_model.get_forecast(
    steps=672
)

predictions = forecast.predicted_mean.clip(lower=0)

# Step 7: Create result dataframe
forecast_df = pd.DataFrame({
    "datetime": full_index[-672:],
    "predicted_cnt": predictions.to_numpy()
})

actual_df = pd.DataFrame({
    "datetime": test_series.index,
    "actual_cnt": test_series.values
})

forecast_df = forecast_df.merge(
    actual_df,
    on="datetime",
    how="left"
)

# Step 8: Evaluate available actual values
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

# Step 9: Display results
print("\nSARIMA MODEL RESULTS")

print("Forecast hours:", len(forecast_df))

print("Available actual values:", len(valid))

print("Missing actual values:",
      forecast_df["actual_cnt"].isna().sum())

print("MAE:", round(mae, 2))

print("RMSE:", round(rmse, 2))

print("Execution time:", round(runtime, 2), "seconds")

# Step 10: Save results
forecast_df.to_csv(
    "outputs/sarima_forecasts.csv",
    index=False
)

print("\nSARIMA forecast saved successfully!")

print(forecast_df.head(10))
