# RAP Bike-Share Demand Planner
### An Explainable Machine Learning-Based Bike Rental Demand Forecasting System

## 1. Project Overview
The RAP Bike-Share Demand Planner is an intelligent forecasting application developed to predict hourly bike rental demand using historical bike-sharing data. The system helps bike-sharing operators understand rental patterns, identify peak-demand periods, and make better decisions about bicycle availability.

## 2. Problem Statement
Bike-sharing services experience fluctuations in rental demand depending on time, day, and seasonal patterns. Poor demand estimation can result in bicycle shortages during peak hours and underutilization during low-demand periods.

This project addresses the problem by developing a forecasting system that predicts hourly rental demand and provides understandable explanations for its predictions.

## 3. Project Objectives
- Forecast hourly bike rental demand.
- Develop and compare three forecasting models.
- Identify the top three peak-demand hours.
- Explain model predictions using SHAP.
- Generate reliability warnings for unusual input patterns.
- Provide an interactive dashboard for forecast visualization and model comparison.

## 4. Methodology
The project uses the UCI Bike Sharing Dataset containing historical hourly rental records.

The development process includes:
1. Data collection and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Development of Baseline, Gradient Boosting, and SARIMA forecasting models.
4. Rolling 24-hour forecasting on the final 28-day test period.
5. Model evaluation using MAE and RMSE.
6. SHAP-based prediction explanations.
7. Reliability checks and warning generation.
8. Interactive dashboard development using Streamlit.

## 5. Model Performance

| Forecasting Model | MAE | RMSE |
|---|---:|---:|
| Baseline | 62.88 | 110.18 |
| Gradient Boosting | **44.00** | **79.11** |
| SARIMA | 81.53 | 120.66 |

Gradient Boosting achieved the best performance among the three models on the common test observations.

## 6. Technology Stack
- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Time-Series Forecasting:** Statsmodels
- **Explainable AI:** SHAP
- **Dashboard:** Streamlit, Plotly
- **Development Environment:** VS Code
- **Version Control:** Git and GitHub

## 7. Expected Outcome
The application provides hourly demand forecasts, model performance comparisons, peak-hour identification, SHAP explanations, and reliability warnings through an interactive dashboard.

## 8. Conclusion
The RAP Bike-Share Demand Planner demonstrates the practical application of machine learning and explainable AI in bike-sharing demand forecasting. By combining rolling forecasts, model evaluation, prediction explanations, and an interactive dashboard, the system provides useful insights to support data-driven bike-sharing operations.