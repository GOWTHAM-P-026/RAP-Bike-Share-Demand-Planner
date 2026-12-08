
import os
import joblib
import shap
import pandas as pd
import numpy as np

print("PHASE 5 - SHAP EXPLAINABILITY")

# 1. Load the trained model
model = joblib.load("models/gradient_boosting_model.pkl")

# 2. Load the exact inputs used for rolling forecasts
data = pd.read_csv("outputs/explanation_inputs.csv")

# 3. Select features in the original training order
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

X = data[features]

# 4. Create SHAP TreeExplainer
explainer = shap.TreeExplainer(model)

# 5. Calculate SHAP values
shap_values = explainer.shap_values(X)

# 6. Calculate model predictions again
predictions = model.predict(X)
predictions = np.maximum(predictions, 0)

# 7. Create explanation output
results = pd.DataFrame({
    "datetime": data["datetime"],
    "predicted_cnt": predictions
})

# Add the SHAP contribution of each feature
for i, feature in enumerate(features):
    results["SHAP_" + feature] = shap_values[:, i]

# 8. Save the explanation results
os.makedirs("outputs", exist_ok=True)

results.to_csv(
    "outputs/shap_hourly_explanations.csv",
    index=False
)

# 9. Display results
print("\nSHAP EXPLANATIONS GENERATED")
print("Total explained predictions:", len(results))

print("\nFIRST 5 EXPLANATIONS")
print(results.head())

print("\nTOP FEATURES BY MEAN ABSOLUTE SHAP VALUE")

importance = pd.DataFrame({
    "Feature": features,
    "Mean_Absolute_SHAP": np.abs(shap_values).mean(axis=0)
})

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

print(importance)

print("\nSHAP EXPLANATIONS SAVED SUCCESSFULLY!")
