# 🚲 RAP Bike-Share Demand Planner with Explainable Forecasting

## 📌 Project Overview

The **RAP Bike-Share Demand Planner** is a machine learning-based application designed to forecast hourly bike rental demand and help bike-sharing operators plan their resources efficiently.

The project uses historical bike rental data to predict future demand using three forecasting approaches: Baseline Forecasting, Gradient Boosting Regression, and SARIMA.

An interactive dashboard built using Streamlit allows users to explore hourly demand predictions, compare model performance, understand prediction contributions using SHAP, and identify potential forecast reliability issues.

## 🎯 Problem Statement

Bike-sharing services experience changes in rental demand depending on factors such as time of day, weekdays, weekends, holidays, and seasonal patterns.

Accurately predicting bike rental demand helps operators:

- Allocate bicycles efficiently.
- Identify peak demand hours.
- Improve operational planning.
- Reduce bicycle shortages and excess availability.
- Make data-driven decisions.

This project addresses the problem by developing and comparing machine learning and time-series forecasting models.

## 🎯 Project Objectives

- Analyze historical bike rental data.
- Perform data preprocessing and exploratory data analysis.
- Develop hourly bike rental demand forecasting models.
- Compare forecasting performance using MAE and RMSE.
- Generate rolling 24-hour forecasts.
- Explain predictions using SHAP.
- Identify unusual input values through reliability warnings.
- Develop an interactive Streamlit dashboard.

## 📂 Dataset

**Dataset:** Bike Sharing Dataset – UCI Machine Learning Repository

**File used:** `hour.csv`

The dataset contains hourly bike rental records from 2011 to 2012.

Important features include:

| Feature | Description |
|---|---|
| datetime | Date and hour of rental |
| season | Season of the year |
| holiday | Whether the day is a holiday |
| workingday | Whether the day is a working day |
| weekday | Day of the week |
| weathersit | Weather situation (available in source data) |
| temp | Normalized temperature |
| hum | Normalized humidity |
| windspeed | Normalized wind speed |
| casual | Casual user rentals |
| registered | Registered user rentals |
| cnt | Total bike rentals (target variable) |

**Target variable:** `cnt` – Total number of bike rentals.

**Note:** Future weather values are not used as forecasting inputs because actual future weather observations are not available at prediction time.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Gradient Boosting Regressor | Demand forecasting |
| SARIMA | Time-series forecasting |
| SHAP | Model explainability |
| Matplotlib | Data visualization |
| Plotly | Interactive charts |
| Streamlit | Dashboard development |
| Joblib | Model serialization |

## 🏗️ Project Architecture

The project follows a step-by-step machine learning workflow:

1. Data collection and loading.
2. Data preprocessing and cleaning.
3. Exploratory Data Analysis (EDA).
4. Feature engineering.
5. Forecasting model development.
6. Model evaluation and comparison.
7. SHAP-based explainability.
8. Forecast reliability analysis.
9. Interactive dashboard development.

## 🤖 Forecasting Models

Three forecasting approaches are implemented.

### 1. Baseline Model

The Baseline model predicts bike rental demand using the rental count from the same hour in the previous week.

**Purpose:** Provides a simple reference for evaluating advanced forecasting models.

### 2. Gradient Boosting Regressor

Gradient Boosting is an ensemble machine learning algorithm that combines multiple decision trees to improve prediction accuracy.

Features used include:

- Hour
- Weekday
- Month
- Season
- Holiday
- Working day
- 24-hour lag
- 168-hour lag

**Purpose:** Capture hourly, weekly, and seasonal demand patterns.

### 3. SARIMA Model

SARIMA (Seasonal Autoregressive Integrated Moving Average) is a time-series forecasting model that captures trends and seasonal patterns in historical data.

**Purpose:** Compare traditional statistical forecasting with machine learning approaches.

## 📊 Model Evaluation

The models are evaluated using:

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted rental counts.
- **RMSE (Root Mean Squared Error):** Measures prediction error while penalizing larger errors more heavily.

### Model Comparison Results

The following results were obtained from the final 28-day test period.

| Model | MAE | RMSE | Valid Hours |
|---|---:|---:|---:|
| Baseline | 62.88 | 110.18 | 670 |
| Gradient Boosting | 44.00 | 79.11 | 670 |
| SARIMA | 81.53 | 120.66 | 670 |

**Best Performing Model: Gradient Boosting**

Gradient Boosting achieved the lowest MAE and RMSE among the three models on the evaluated test period.

It reduced MAE by approximately 30% compared with the Baseline model.

**Note:** All three models are compared using the same 670 valid actual observations.

## 🔍 Model Explainability Using SHAP

SHAP (SHapley Additive exPlanations) is used to understand how individual input features contribute to Gradient Boosting predictions.

The explainability module provides:

- Feature importance analysis.
- Hourly feature contribution analysis.
- Daily explanations.
- Top three peak demand hours.
- Positive and negative feature contributions.

The most influential features based on mean absolute SHAP values were:

1. `lag_168`
2. `lag_24`
3. `hour`
4. `month_ml`
5. `weekday_ml`

SHAP values explain model attributions relative to the model's expected output. They should not be interpreted as causal effects.

## ⚠️ Forecast Reliability Analysis

A reliability checking module identifies unusual forecasting input values.

It checks:

- Whether `lag_24` values are outside the training reference range.
- Whether `lag_168` values are outside the training reference range.
- Whether certain calendar combinations are unseen in training data.
- Whether forecast inputs require additional attention.

The system generates hourly and daily reliability reports.

**Important:** Reliability warnings are input-range indicators, not statistical confidence intervals or guarantees of forecast accuracy.

## 📈 Streamlit Dashboard

The project includes an interactive dashboard developed using Streamlit.

Dashboard features:

1. Forecasting model selection.
2. Forecast date selection.
3. MAE and RMSE performance metrics.
4. Three-model performance comparison.
5. Actual versus predicted hourly demand visualization.
6. Top three peak demand hours.
7. Daily SHAP explanations.
8. Hourly feature contribution charts.
9. Forecast reliability warnings.

## 📁 Project Structure

```text
Bike-Share-Demand-Planner/
│
├── data/
│   └── hour.csv
│
├── models/
│   └── gradient_boosting_model.pkl
│
├── outputs/
│   ├── baseline_forecasts.csv
│   ├── gradient_boosting_forecasts.csv
│   ├── sarima_rolling_forecasts.csv
│   ├── final_model_comparison.csv
│   ├── shap_hourly_explanations.csv
│   ├── daily_explanations.csv
│   ├── top_3_peak_hour_explanations.csv
│   ├── hourly_reliability_warnings.csv
│   ├── daily_reliability_warnings.csv
│   └── training_feature_reference.csv
│
├── src/
│   ├── phase3_gradient_boosting.py
│   ├── phase5_explainability.py
│   ├── phase5b_natural_explanations.py
│   ├── phase5c_explanation_validation.py
│   └── phase5d_reliability_warnings.py
│
├── app.py
├── compare_models.py
├── requirements.txt
└── README.md
```

*Note: The structure above highlights the main project files. Include other scripts and output files that are present in your actual project folder.*

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Open the Project Folder

```bash
cd Bike-Share-Demand-Planner
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your web browser.

## 🚀 Expected Output

The application provides:

- Hourly bike rental demand forecasts.
- Model performance comparison.
- Actual versus predicted demand charts.
- Top three peak demand hours.
- SHAP feature contribution visualizations.
- Daily forecast explanations.
- Reliability warning reports.

## 🔮 Future Enhancements

- Integrate real-time weather information.
- Add live bike availability data.
- Develop location-based demand forecasting.
- Deploy the application to a cloud platform.
- Add automated model retraining.
- Improve forecast uncertainty estimation.
- Provide bike redistribution recommendations.

## 👨‍💻 Project Information

**Project Name:** RAP Bike-Share Demand Planner with Explainable Forecasting

**Project Type:** Machine Learning and Data Analytics

**Domain:** Transportation Analytics / Predictive Analytics

**Development Tools:** VS Code, Python, Streamlit

**Project Purpose:** Internship Project

## 📜 Conclusion

The RAP Bike-Share Demand Planner demonstrates how machine learning and time-series forecasting can be applied to predict hourly bike rental demand.

By comparing Baseline, Gradient Boosting, and SARIMA models, the project identifies Gradient Boosting as the best-performing model on the selected test period.

SHAP explainability and reliability analysis provide additional insights into model behaviour, while the Streamlit dashboard makes the forecasting results accessible through an interactive interface.

The project demonstrates practical applications of machine learning, data analytics, model evaluation, explainable AI, and dashboard development.