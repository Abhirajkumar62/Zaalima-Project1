import joblib
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# --------------------------------
# Paths
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_PATH = BASE_DIR / "features" / "engineered_features.joblib"
MODEL_PATH = BASE_DIR / "models" / "xgboost_tuned_model.joblib"

print("Loading model and validation data...")

# Load model and data
model = joblib.load(MODEL_PATH)
X, y = joblib.load(FEATURE_PATH)
y = y.astype(int)

# --------------------------------
# Validation
# --------------------------------
y_pred = model.predict(X)
y_prob = model.predict_proba(X)[:, 1]

print("\nCONFUSION MATRIX:")
print(confusion_matrix(y, y_pred))

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y,
        y_pred,
        zero_division=0   # ✅ FIX APPLIED HERE
    )
)

roc_auc = roc_auc_score(y, y_prob)
print("ROC-AUC Score:", roc_auc)

# --------------------------------
# Production Gate
# --------------------------------
if roc_auc >= 0.80:
    print("\n✅ MODEL APPROVED FOR PRODUCTION")
else:
    print("\n❌ MODEL REJECTED – Performance below threshold")
