
# ==================================================
# RAP BIKE-SHARE DEMAND PLANNER
# PHASE 6 - STREAMLIT DASHBOARD
# ==================================================

import streamlit as st
import pandas as pd
import plotly.express as px
import os

# --------------------------------------------------
# 1. PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="RAP Bike-Share Demand Planner",
    page_icon="🚲",
    layout="wide"
)

st.title("🚲 RAP Bike-Share Demand Planner")
st.caption("Hourly demand forecasting with explainable predictions")


# --------------------------------------------------
# 2. LOAD OUTPUT FILES
# --------------------------------------------------

@st.cache_data
def load_data():

    models = {
        "Baseline": pd.read_csv(
            "outputs/baseline_forecasts.csv",
            parse_dates=["datetime"]
        ),

        "Gradient Boosting": pd.read_csv(
            "outputs/gradient_boosting_forecasts.csv",
            parse_dates=["datetime"]
        ),

        "SARIMA": pd.read_csv(
            "outputs/sarima_rolling_forecasts.csv",
            parse_dates=["datetime"]
        )
    }

    shap_data = pd.read_csv(
        "outputs/shap_hourly_explanations.csv",
        parse_dates=["datetime"]
    )

    daily_explanations = pd.read_csv(
        "outputs/daily_explanations.csv"
    )

    reliability = pd.read_csv(
        "outputs/daily_reliability_warnings.csv"
    )

    comparison = pd.read_csv(
        "outputs/final_model_comparison.csv"
    )

    return (
        models,
        shap_data,
        daily_explanations,
        reliability,
        comparison
    )


try:
    (
        models,
        shap_data,
        daily_explanations,
        reliability,
        comparison
    ) = load_data()

except FileNotFoundError as error:
    st.error(f"Required output file not found: {error}")
    st.stop()


# --------------------------------------------------
# 3. PREPARE DATA
# --------------------------------------------------

available_dates = sorted(
    models["Gradient Boosting"]["datetime"].dt.date.unique()
)

if not available_dates:
    st.error("No forecast dates found.")
    st.stop()


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.header("Forecast Settings")

model_name = st.sidebar.selectbox(
    "Select Forecasting Model",
    ["Baseline", "Gradient Boosting", "SARIMA"]
)

selected_date = st.sidebar.date_input(
    "Select Forecast Date",
    value=available_dates[0],
    min_value=available_dates[0],
    max_value=available_dates[-1]
)

# Select forecast data for the chosen model
forecast = models[model_name].copy()

forecast["date"] = forecast["datetime"].dt.date

day_data = forecast[
    forecast["date"] == selected_date
].copy()

if day_data.empty:
    st.warning("No forecast data available for this date.")
    st.stop()


# --------------------------------------------------
# 5. PERFORMANCE METRICS
# --------------------------------------------------

st.header(f"📈 {model_name} Performance")

valid_data = forecast.dropna(
    subset=["actual_cnt", "predicted_cnt"]
)

if not valid_data.empty:

    errors = (
        valid_data["actual_cnt"] -
        valid_data["predicted_cnt"]
    )

    mae = errors.abs().mean()
    rmse = (errors ** 2).mean() ** 0.5

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("Valid Forecast Hours", len(valid_data))

else:
    st.warning("No valid actual values available.")


# --------------------------------------------------
# 6. THREE-MODEL COMPARISON
# --------------------------------------------------

st.header("🏆 Three-Model Performance Comparison")

st.write(
    "All three models are evaluated using the same "
    "valid forecast hours."
)

st.dataframe(
    comparison.style.format({
        "MAE": "{:.2f}",
        "RMSE": "{:.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

comparison_chart = px.bar(
    comparison,
    x="Model",
    y="MAE",
    title="MAE Comparison - Lower is Better",
    text_auto=".2f"
)

st.plotly_chart(
    comparison_chart,
    use_container_width=True
)

best_model = comparison.loc[
    comparison["MAE"].idxmin(),
    "Model"
]

st.success(
    f"Best model based on MAE: {best_model}"
)


# --------------------------------------------------
# 7. ACTUAL VS PREDICTED CHART
# --------------------------------------------------

st.header(f"Hourly Demand – {selected_date}")

if "actual_cnt" in day_data.columns:

    chart_data = day_data[
        ["datetime", "predicted_cnt", "actual_cnt"]
    ].melt(
        id_vars="datetime",
        var_name="Demand Type",
        value_name="Rentals"
    )

    fig = px.line(
        chart_data,
        x="datetime",
        y="Rentals",
        color="Demand Type",
        markers=True,
        title="Actual vs Predicted Bike Rentals"
    )

else:

    fig = px.line(
        day_data,
        x="datetime",
        y="predicted_cnt",
        markers=True,
        title="Predicted Hourly Bike Rentals"
    )

st.plotly_chart(
    fig,
    use_container_width=True
)


# --------------------------------------------------
# 8. TOP 3 PEAK HOURS
# --------------------------------------------------

st.header("🔥 Top 3 Peak Demand Hours")

top_peaks = day_data.nlargest(
    3,
    "predicted_cnt"
)[["datetime", "predicted_cnt"]].copy()

top_peaks["datetime"] = (
    top_peaks["datetime"].dt.strftime("%Y-%m-%d %H:%M")
)

top_peaks.rename(
    columns={
        "datetime": "Peak Hour",
        "predicted_cnt": "Predicted Rentals"
    },
    inplace=True
)

st.dataframe(
    top_peaks,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# 9. DAILY EXPLANATIONS
# --------------------------------------------------

st.header("🧠 Explainable Forecast")

if model_name == "Gradient Boosting":

    if "date" in daily_explanations.columns:

        explanation_day = daily_explanations[
            daily_explanations["date"].astype(str)
            == str(selected_date)
        ]

        if not explanation_day.empty:

            st.write("Daily SHAP explanation:")

            st.dataframe(
                explanation_day,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No daily explanation found for this date.")

    else:
        st.info("Date column not found in daily explanations.")

elif model_name == "Baseline":

    st.write(
        "Baseline forecast explanation: "
        "The predicted rental count is based on the same hour "
        "from the previous week."
    )

else:

    st.info(
        "Detailed SHAP explanations are currently available "
        "only for Gradient Boosting."
    )


# --------------------------------------------------
# 10. SHAP FEATURE CONTRIBUTIONS
# --------------------------------------------------

st.header("📊 Hourly Feature Contributions")

if model_name == "Gradient Boosting":

    shap_day = shap_data[
        shap_data["datetime"].dt.date == selected_date
    ].copy()

    if not shap_day.empty:

        shap_columns = [
            col for col in shap_day.columns
            if col.startswith("SHAP_")
        ]

        if shap_columns:

            st.write(
                "SHAP values explain how each feature influences "
                "the model's prediction for each hour."
            )

            selected_hour = st.selectbox(
                "Select Hour",
                shap_day["datetime"].dt.strftime("%H:%M").tolist()
            )

            selected_row = shap_day[
                shap_day["datetime"].dt.strftime("%H:%M")
                == selected_hour
            ].iloc[0]

            contribution_data = pd.DataFrame({
                "Feature": [
                    col.replace("SHAP_", "")
                    for col in shap_columns
                ],
                "Contribution": [
                    selected_row[col]
                    for col in shap_columns
                ]
            })

            contribution_data = contribution_data.sort_values(
                "Contribution",
                key=abs,
                ascending=True
            )

            fig_shap = px.bar(
                contribution_data,
                x="Contribution",
                y="Feature",
                orientation="h",
                title=f"Feature Contributions at {selected_hour}"
            )

            st.plotly_chart(
                fig_shap,
                use_container_width=True
            )

            st.dataframe(
                contribution_data.sort_values(
                    "Contribution",
                    key=abs,
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Positive SHAP values increase the prediction relative "
                "to the model's baseline output; negative values decrease it. "
                "These are model attributions, not causal effects."
            )

        else:
            st.warning("SHAP columns were not found.")

    else:
        st.info("No SHAP explanation found for this date.")

else:
    st.info(
        "SHAP explanations are currently available "
        "only for Gradient Boosting."
    )



# --------------------------------------------------
# 11. RELIABILITY WARNINGS
# --------------------------------------------------

st.header("⚠️ Forecast Reliability")

if model_name == "Gradient Boosting":

    if "date" in reliability.columns:

        reliability_day = reliability[
            reliability["date"].astype(str) == str(selected_date)
        ]

        if not reliability_day.empty:

            status = reliability_day.iloc[0]["reliability_status"]

            if "Caution" in str(status):
                st.warning(status)
            else:
                st.success(status)

            st.dataframe(
                reliability_day,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Weather is not included in this model. "
                "Actual demand may differ when weather conditions change."
            )

        else:
            st.info("No reliability information found for this date.")

    else:
        st.warning("Date column not found in reliability data.")

else:
    st.info(
        "Reliability warnings are currently available "
        "only for Gradient Boosting."
    )

# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "RAP Internship Project | Bike-Share Demand Planner | "
    "Gradient Boosting + SHAP Explainability"
)
