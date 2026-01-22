import joblib
import numpy as np
from pathlib import Path

import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import average_precision_score

# --------------------------------
# Paths
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FEATURE_PATH = BASE_DIR / "features" / "engineered_features.joblib"
MODEL_PATH = BASE_DIR / "models" / "xgboost_tuned_model.joblib"

# --------------------------------
# Load Data
# --------------------------------
print("Loading engineered features...")
X, y = joblib.load(FEATURE_PATH)
y = y.astype(int)

# --------------------------------
# Time-Series Split (80/20)
# --------------------------------
split_idx = int(len(X) * 0.8)

X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# --------------------------------
# SAFETY: Ensure at least one failure in training
# --------------------------------
if np.sum(y_train) == 0:
    print("⚠️ No failures in training window.")
    print("➡ Extending training window to include first failure.")

    first_failure_idx = np.where(y == 1)[0][0]

    X_train = X[:first_failure_idx + 1]
    y_train = y[:first_failure_idx + 1]

    X_test = X[first_failure_idx + 1:]
    y_test = y[first_failure_idx + 1:]

# --------------------------------
# Class Imbalance Handling
# --------------------------------
num_neg = (y_train == 0).sum()
num_pos = (y_train == 1).sum()

scale_pos_weight = num_neg / num_pos
print("Training failures:", num_pos)
print("Scale_pos_weight:", scale_pos_weight)

# --------------------------------
# XGBoost Model (Production Safe)
# --------------------------------
xgb_model = xgb.XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=scale_pos_weight,
    base_score=0.01,
    random_state=42,
    n_jobs=-1
)

# --------------------------------
# Hyperparameter Grid
# --------------------------------
param_grid = {
    "max_depth": [3, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 200],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}

# --------------------------------
# Training Strategy (CRITICAL FIX)
# --------------------------------
if num_pos < 5:
    # Too few failures → NO CV
    print("⚠️ Too few failures for cross-validation.")
    print("➡ Training single production model.")

    best_model = xgb_model
    best_model.fit(X_train, y_train)

else:
    # Safe CV
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)

    grid = GridSearchCV(
        estimator=xgb_model,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    print("Starting XGBoost hyperparameter tuning...")
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    print("\nBEST XGBOOST PARAMETERS:")
    print(grid.best_params_)

# --------------------------------
# Evaluation (PR-AUC ONLY)
# --------------------------------
y_prob = best_model.predict_proba(X_test)[:, 1]
pr_auc = average_precision_score(y_test, y_prob)

print("\nPR-AUC on test set:", pr_auc)

# --------------------------------
# High-Precision Decision Threshold
# --------------------------------
y_pred_high_precision = (y_prob > 0.7).astype(int)

# --------------------------------
# Save Model
# --------------------------------
MODEL_PATH.parent.mkdir(exist_ok=True)
joblib.dump(best_model, MODEL_PATH)

print("\n✅ XGBOOST PRODUCTION MODEL SAVED")
print("Location:", MODEL_PATH)
