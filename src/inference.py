import joblib
import pandas as pd
from pathlib import Path

# --------------------------------
# Paths
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_PATH = BASE_DIR / "features" / "engineered_features.joblib"
MODEL_PATH = BASE_DIR / "models" / "xgboost_tuned_model.joblib"
OUTPUT_PATH = BASE_DIR / "predictions" / "failure_predictions.csv"

print("Loading model and features...")

# Load model
model = joblib.load(MODEL_PATH)

# Load features
X, y = joblib.load(FEATURE_PATH)

# --------------------------------
# Inference
# --------------------------------
failure_probability = model.predict_proba(X)[:, 1]

# 🔥 Early-warning threshold (CRITICAL FIX)
FAILURE_THRESHOLD = 0.3

failure_prediction = (failure_probability >= FAILURE_THRESHOLD).astype(int)

results = pd.DataFrame({
    "failure_probability": failure_probability,
    "predicted_failure_24h": failure_prediction
})

# --------------------------------
# Save predictions
# --------------------------------
OUTPUT_PATH.parent.mkdir(exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

print("\n✅ Inference completed")
print("Predictions saved at:", OUTPUT_PATH)
