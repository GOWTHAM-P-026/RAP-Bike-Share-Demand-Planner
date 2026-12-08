
import joblib
import pandas as pd
import numpy as np
import shap
import os

print("PHASE 5C - EXPLANATION VALIDATION")

# 1. Load model and saved files
model = joblib.load("models/gradient_boosting_model.pkl")

inputs = pd.read_csv("outputs/explanation_inputs.csv")
shap_data = pd.read_csv("outputs/shap_hourly_explanations.csv")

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

# 2. Prepare model inputs
X = inputs[features]

# 3. Recalculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# 4. Check SHAP additivity
raw_predictions = model.predict(X)

base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

reconstructed = base_value + shap_values.sum(axis=1)

additivity_error = np.abs(
    raw_predictions - reconstructed
)

print("\nSHAP ADDITIVITY CHECK")
print("Maximum absolute error:", additivity_error.max())
print("Mean absolute error:", additivity_error.mean())

# 5. Select the three highest predicted hours
top_indices = (
    shap_data["predicted_cnt"]
    .nlargest(3)
    .index
)

validation_results = []


# 6. Test multiple changes to lag_168
validation_results = []

top_indices = (
    shap_data["predicted_cnt"]
    .nlargest(3)
    .index
)

changes = [-100, -50, -25, 0, 25, 50, 100]

for index in top_indices:

    original_row = X.iloc[[index]].copy()

    original_prediction = float(
        model.predict(original_row)[0]
    )

    original_lag = float(original_row["lag_168"].iloc[0])

    original_shap = float(
        shap_values[index, features.index("lag_168")]
    )

    print("\nTesting:", inputs.loc[index, "datetime"])
    print("Original prediction:", round(original_prediction, 2))
    print("Original lag_168:", original_lag)
    print("SHAP contribution:", round(original_shap, 2))

    for change in changes:

        modified_row = original_row.copy()

        modified_row.loc[:, "lag_168"] = max(
            0, original_lag + change
        )

        modified_prediction = float(
            model.predict(modified_row)[0]
        )

        prediction_change = (
            modified_prediction - original_prediction
        )

        validation_results.append({
            "datetime": inputs.loc[index, "datetime"],
            "original_SHAP_lag_168": original_shap,
            "original_lag_168": original_lag,
            "change_applied": change,
            "new_lag_168": max(0, original_lag + change),
            "original_prediction": original_prediction,
            "modified_prediction": modified_prediction,
            "prediction_change": prediction_change
        })

# 7. Save detailed validation report
validation_df = pd.DataFrame(validation_results)

os.makedirs("outputs", exist_ok=True)

validation_df.to_csv(
    "outputs/explanation_validation_detailed.csv",
    index=False
)

print("\nDETAILED PERTURBATION RESULTS")
print(validation_df.to_string(index=False))

print("\nDETAILED VALIDATION REPORT SAVED!")


# 7. Save validation report
validation_df = pd.DataFrame(validation_results)

os.makedirs("outputs", exist_ok=True)

validation_df.to_csv(
    "outputs/explanation_validation.csv",
    index=False
)

print("\nPERTURBATION VALIDATION RESULTS")
print(validation_df.to_string(index=False))

print("\nVALIDATION REPORT SAVED!")
