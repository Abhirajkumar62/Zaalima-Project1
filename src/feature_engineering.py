# Import required libraries
import pandas as pd            # for data handling
import numpy as np             # for numerical operations
import joblib                  # for saving features
import os                      # for folder creation

# File paths
DATA_PATH = "data/sensor_data.csv"
OUTPUT_PATH = "features/engineered_features.joblib"

# Create features folder if not exists
os.makedirs("features", exist_ok=True)

# Read CSV data
df = pd.read_csv(DATA_PATH)

# Sort by time (important for time-series)
df = df.sort_values("timestamp")

# Rolling mean (last 6 readings)
df["vibration_mean"] = df["vibration"].rolling(window=6).mean()
df["temperature_mean"] = df["temperature"].rolling(window=6).mean()

# Rolling standard deviation
df["vibration_std"] = df["vibration"].rolling(window=6).std()

# Lag features (previous time step)
df["vibration_lag1"] = df["vibration"].shift(1)
df["temperature_lag1"] = df["temperature"].shift(1)

# Drop missing values created by rolling & lag
df = df.dropna()

# Feature matrix (X) and target (y)
X = df[
    [
        "vibration_mean",
        "temperature_mean",
        "vibration_std",
        "vibration_lag1",
        "temperature_lag1"
    ]
]

y = df["failure"]  # target column

# Save features using joblib
joblib.dump((X, y), OUTPUT_PATH)

# Confirmation message
print("=" * 35)
print("FEATURE ENGINEERING COMPLETED")
print("Rows:", X.shape[0])
print("Columns:", X.shape[1])
print("Saved features to:", os.path.abspath(OUTPUT_PATH))
print("=" * 35)
print("Food saved in lunch box 🍱")
