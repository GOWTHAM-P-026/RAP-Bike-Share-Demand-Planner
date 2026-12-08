
import pandas as pd
import numpy as np
import os

print("PHASE 5B - NATURAL LANGUAGE EXPLANATIONS")

# Load forecast and SHAP results
forecasts = pd.read_csv("outputs/gradient_boosting_forecasts.csv")
shap_data = pd.read_csv("outputs/shap_hourly_explanations.csv")

# Merge both files using datetime
data = pd.merge(
    forecasts,
    shap_data,
    on="datetime",
    how="inner",
    suffixes=("", "_shap")
)

# Features and their simple English names
feature_names = {
    "lag_168": "rentals at the same hour last week",
    "lag_24": "rentals at the same hour yesterday",
    "hour": "time of day",
    "weekday_ml": "day of the week",
    "month_ml": "month of the year",
    "season": "season",
    "holiday": "holiday status",
    "workingday": "working-day status"
}

shap_columns = {
    feature: "SHAP_" + feature
    for feature in feature_names
}

# ------------------------------------------------
# PART 1: TOP 3 PEAK HOURS
# ------------------------------------------------

top_hours = data.nlargest(3, "predicted_cnt").copy()

peak_explanations = []

for _, row in top_hours.iterrows():

    contributions = {
        feature: row[column]
        for feature, column in shap_columns.items()
    }

    positive = sorted(
        [(f, v) for f, v in contributions.items() if v > 0],
        key=lambda x: x[1],
        reverse=True
    )

    negative = sorted(
        [(f, v) for f, v in contributions.items() if v < 0],
        key=lambda x: x[1]
    )

    positive_text = (
        f"{feature_names[positive[0][0]]} increased "
        f"the prediction by {positive[0][1]:.1f} rentals"
        if positive else "No positive SHAP contribution"
    )

    negative_text = (
        f"{feature_names[negative[0][0]]} decreased "
        f"the prediction by {abs(negative[0][1]):.1f} rentals"
        if negative else "No negative SHAP contribution"
    )

    explanation = (
        f"At {row['datetime']}, the model predicted "
        f"{row['predicted_cnt']:.0f} rentals. "
        f"{positive_text}. {negative_text}."
    )

    peak_explanations.append({
        "datetime": row["datetime"],
        "predicted_cnt": row["predicted_cnt"],
        "actual_cnt": row["actual_cnt"],
        "positive_driver": positive_text,
        "negative_driver": negative_text,
        "explanation": explanation
    })

peak_df = pd.DataFrame(peak_explanations)

# ------------------------------------------------
# PART 2: DAILY EXPLANATIONS
# ------------------------------------------------

data["date"] = pd.to_datetime(data["datetime"]).dt.date

daily_results = []

for date, day_data in data.groupby("date"):

    daily_total = day_data["predicted_cnt"].sum()

    # Sum signed SHAP contributions over all 24 hours
    daily_contributions = {
        feature: day_data[column].sum()
        for feature, column in shap_columns.items()
    }

    positive = sorted(
        [(f, v) for f, v in daily_contributions.items() if v > 0],
        key=lambda x: x[1],
        reverse=True
    )

    negative = sorted(
        [(f, v) for f, v in daily_contributions.items() if v < 0],
        key=lambda x: x[1]
    )

    positive_text = (
        f"{feature_names[positive[0][0]]} contributed "
        f"+{positive[0][1]:.1f} rentals across the day"
        if positive else "No positive net feature contribution"
    )

    negative_text = (
        f"{feature_names[negative[0][0]]} contributed "
        f"{negative[0][1]:.1f} rentals across the day"
        if negative else "No negative net feature contribution"
    )

    actual_total = day_data["actual_cnt"].sum()

    explanation = (
        f"On {date}, the model predicted approximately "
        f"{daily_total:.0f} rentals. "
        f"{positive_text}. {negative_text}."
    )

    daily_results.append({
        "date": str(date),
        "predicted_daily_total": daily_total,
        "actual_daily_total": actual_total,
        "positive_driver": positive_text,
        "negative_driver": negative_text,
        "explanation": explanation
    })

daily_df = pd.DataFrame(daily_results)

# ------------------------------------------------
# PART 3: SAVE REPORTS
# ------------------------------------------------

os.makedirs("outputs", exist_ok=True)

peak_df.to_csv(
    "outputs/top_3_peak_hour_explanations.csv",
    index=False
)

daily_df.to_csv(
    "outputs/daily_explanations.csv",
    index=False
)

print("\nTOP 3 PEAK-HOUR EXPLANATIONS")
for explanation in peak_df["explanation"]:
    print("\n", explanation)

print("\nFIRST 5 DAILY EXPLANATIONS")
for explanation in daily_df["explanation"].head():
    print("\n", explanation)

print("\nREPORTS SAVED SUCCESSFULLY!")
