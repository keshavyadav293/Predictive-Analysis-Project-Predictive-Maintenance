
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Find project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# File paths
TEST_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "test_FD001.txt")
RUL_PATH = os.path.join(PROJECT_ROOT, "data", "raw", "RUL_FD001.txt")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "gradient_boosting_rul.pkl")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "models", "feature_columns.pkl")

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Original NASA C-MAPSS FD001 column names
columns = (
    ["unit", "cycle", "setting_1", "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Check required files
for path in [TEST_PATH, RUL_PATH, MODEL_PATH, FEATURES_PATH]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

# Load test dataset
test_df = pd.read_csv(
    TEST_PATH,
    sep=r"\s+",
    header=None,
    names=columns
)

# Load actual remaining useful life values
rul_df = pd.read_csv(
    RUL_PATH,
    sep=r"\s+",
    header=None,
    names=["actual_RUL"]
)

# Load trained model and its feature list
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURES_PATH)

# Keep the last recorded cycle for each test engine
test_last = (
    test_df.sort_values(["unit", "cycle"])
    .groupby("unit")
    .tail(1)
    .sort_values("unit")
    .reset_index(drop=True)
)

# Confirm test data and labels correspond
if len(test_last) != len(rul_df):
    raise ValueError(
        f"Mismatch: {len(test_last)} test engines but "
        f"{len(rul_df)} actual RUL values."
    )

# Prepare features
X_test = test_last[feature_columns]

# Generate predictions
predictions = model.predict(X_test)

# Evaluate predictions
actual = rul_df["actual_RUL"].to_numpy()

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

# Save engine-level results
results_df = pd.DataFrame({
    "unit": test_last["unit"].to_numpy(),
    "actual_RUL": actual,
    "predicted_RUL": predictions,
})

results_df["absolute_error"] = (
    results_df["actual_RUL"] - results_df["predicted_RUL"]
).abs()

results_path = os.path.join(RESULTS_DIR, "official_test_results.csv")
results_df.to_csv(results_path, index=False)

# Save metrics
metrics_df = pd.DataFrame([{
    "Model": "Gradient Boosting",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "Test_Engines": len(results_df),
}])

metrics_path = os.path.join(RESULTS_DIR, "official_test_metrics.csv")
metrics_df.to_csv(metrics_path, index=False)

# Display results
print("\n========== OFFICIAL TEST RESULTS ==========")
print(f"Test engines: {len(test_last)}")
print(f"Features used: {len(feature_columns)}")
print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")

print("\nFirst 10 predictions:")
print(results_df.head(10).round(2).to_string(index=False))

print(f"\nDetailed results saved to: {results_path}")
print(f"Metrics saved to: {metrics_path}")
