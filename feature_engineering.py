# Import required libraries
import pandas as pd
import numpy as np
import joblib
import os

# -------------------------------
# File paths
# -------------------------------
DATA_PATH = "data/sensor_data.csv"
OUTPUT_PATH = "features/engineered_features_v2.joblib"  # changed path

# Create features folder if not exists
os.makedirs("features", exist_ok=True)

# -------------------------------
# Read CSV data
# -------------------------------
df = pd.read_csv(DATA_PATH)

# Sort by time (important for time-series)
df = df.sort_values("timestamp")

df["vibration_mean"] = df["vibration"].rolling(window=6).mean()
df["temperature_mean"] = df["temperature"].rolling(window=6).mean()

df["vibration_std"] = df["vibration"].rolling(window=6).std()
df["temperature_std"] = df["temperature"].rolling(window=6).std()
df["pressure_std"] = df["pressure"].rolling(window=6).std()

df["vibration_lag1"] = df["vibration"].shift(1)
df["temperature_lag1"] = df["temperature"].shift(1)


# Optional: 
df["pressure_std"] = df["pressure"].rolling(window=6).std()

  # new column
X = df.copy()

# Drop missing values created by rolling & lag
df = df.dropna().reset_index(drop=True)

# Feature matrix (X) and target (y)
X = df[
    [
        "vibration_mean",
        "temperature_mean",
        "vibration_std",
        "vibration_lag1",
        "temperature_lag1",
        "temperature_std" ,
          "pressure_std"  # include new column
    ]
]

y = df["failure"]  # target column

# Save features using joblib
joblib.dump((X, y), OUTPUT_PATH)

# -------------------------------
# Professional Confirmation Message
# -------------------------------
print("=" * 35)
print("WEEK 1 FEATURE ENGINEERING COMPLETED ✅")
print("Rows:", X.shape[0])
print("Columns:", X.shape[1])
print("Features successfully saved at:", os.path.abspath(OUTPUT_PATH))
print("=" * 35)
