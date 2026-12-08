
import pandas as pd
import numpy as np
import sklearn
import shap
import streamlit as st
import statsmodels

print("All libraries imported successfully!")

# Load the bike sharing dataset
df = pd.read_csv("data/hour.csv")

# Display basic dataset information
print("\nDataset loaded successfully!")

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nTotal bike rentals:")
print(df["cnt"].sum())

print("\nSetup completed successfully!")
