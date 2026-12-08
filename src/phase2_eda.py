
# ==========================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 2 - EXPLORATORY DATA ANALYSIS
# ==========================================

# Step 1: Import libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load dataset

df = pd.read_csv("data/hour.csv")

# Step 3: Display first 5 rows

print("FIRST 5 ROWS")
print(df.head())

# Step 4: Display last 5 rows

print("\nLAST 5 ROWS")
print(df.tail())

# Step 5: Display dataset shape

print("\nDATASET SHAPE")
print(df.shape)

# Step 6: Display column names

print("\nCOLUMN NAMES")
print(df.columns.tolist())



# Step 7: Understand dataset information

print("\nDATASET INFORMATION")
print(df.info())

# Step 8: Check missing values

print("\nMISSING VALUES")
print(df.isnull().sum())

# Step 9: Check duplicate records

print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# Step 10: Statistical summary

print("\nSTATISTICAL SUMMARY")
print(df.describe())


# Step 11: Convert date into datetime format

df["dteday"] = pd.to_datetime(df["dteday"])

# Step 12: Combine date and hour

df["datetime"] = (
    df["dteday"] +
    pd.to_timedelta(df["hr"], unit="h")
)

# Step 13: Sort records by datetime

df = df.sort_values("datetime").reset_index(drop=True)

print("\nDATE AND TIME")
print(df[["dteday", "hr", "datetime", "cnt"]].head(10))


# Step 14: Find the last date

last_date = df["dteday"].max()

# Step 15: Calculate test starting date

test_start = last_date - pd.Timedelta(days=27)

# Step 16: Split training and testing data

train = df[df["dteday"] < test_start].copy()

test = df[df["dteday"] >= test_start].copy()

# Step 17: Display split information

print("\nTRAINING AND TESTING SPLIT")

print("Last dataset date:", last_date)

print("Test starting date:", test_start)

print("Training records:", len(train))

print("Testing records:", len(test))

print("Training date range:",
      train["dteday"].min(),
      "to",
      train["dteday"].max())

print("Testing date range:",
      test["dteday"].min(),
      "to",
      test["dteday"].max())


# Step 18: Average rentals by hour

hourly_demand = train.groupby("hr")["cnt"].mean()

plt.figure(figsize=(12, 5))

sns.barplot(
    x=hourly_demand.index,
    y=hourly_demand.values
)

plt.title("Average Bike Rentals by Hour")

plt.xlabel("Hour of the Day")

plt.ylabel("Average Rentals")

plt.savefig("outputs/hourly_demand.png")

plt.show()


# Step 19: Average rentals by weekday

weekday_demand = train.groupby("weekday")["cnt"].mean()

weekday_names = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday"
]

plt.figure(figsize=(10, 5))

sns.barplot(
    x=weekday_names,
    y=weekday_demand.reindex(range(7)).values
)

plt.title("Average Bike Rentals by Weekday")

plt.xlabel("Weekday")

plt.ylabel("Average Rentals")

plt.xticks(rotation=30)

plt.savefig("outputs/weekday_demand.png")

plt.show()


# Step 20: Average rentals by season

season_demand = train.groupby("season")["cnt"].mean()

season_names = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter"
}

season_demand.index = season_demand.index.map(season_names)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=season_demand.index,
    y=season_demand.values
)

plt.title("Average Bike Rentals by Season")

plt.xlabel("Season")

plt.ylabel("Average Rentals")

plt.savefig("outputs/season_demand.png")

plt.show()


# Step 21: Working day demand

working_demand = train.groupby("workingday")["cnt"].mean()

working_names = {
    0: "Non-working Day",
    1: "Working Day"
}

working_demand.index = working_demand.index.map(working_names)

plt.figure(figsize=(8, 5))

sns.barplot(
    x=working_demand.index,
    y=working_demand.values
)

plt.title("Working Day vs Non-working Day Demand")

plt.xlabel("Day Type")

plt.ylabel("Average Rentals")

plt.savefig("outputs/workingday_demand.png")

plt.show()

# Step 22: Save training data

train.to_csv("outputs/train_data.csv", index=False)

print("\nTraining dataset saved successfully!")
print("PHASE 2 DATA PREPARATION COMPLETED")


# Step 23: Check missing hourly timestamps

expected_test_hours = pd.date_range(
    start=test_start,
    end=last_date + pd.Timedelta(hours=23),
    freq="h"
)

actual_test_hours = pd.DatetimeIndex(test["datetime"])

missing_hours = expected_test_hours.difference(
    actual_test_hours
)

print("\nMISSING HOURLY RECORDS IN TEST PERIOD")

print("Expected hours:", len(expected_test_hours))
print("Available hours:", len(actual_test_hours))
print("Missing hours:", len(missing_hours))

print("\nMissing timestamps:")
print(missing_hours)
