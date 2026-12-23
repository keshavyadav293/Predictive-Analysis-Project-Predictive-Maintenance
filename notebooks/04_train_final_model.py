
import os
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.components.data_ingestion import load_data
from src.components.rul_creation import create_rul


# --------------------------------------------------
# 1. Load and prepare data
# --------------------------------------------------
print("\n========== LOADING DATA ==========")

data_path = os.path.join(
    PROJECT_ROOT, "data", "raw", "train_FD001.txt"
)

df = load_data(data_path)
df = create_rul(df)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. Select features
# --------------------------------------------------
feature_columns = [
    "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_2", "sensor_3", "sensor_4",
    "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21"
]

X = df[feature_columns]
y = df["RUL"]


# --------------------------------------------------
# 3. Reproduce the engine-based validation split
# --------------------------------------------------
unique_units = df["unit"].unique().copy()
rng = np.random.RandomState(42)
rng.shuffle(unique_units)

split_index = int(len(unique_units) * 0.8)
train_units = unique_units[:split_index]
validation_units = unique_units[split_index:]

train_mask = df["unit"].isin(train_units)
validation_mask = df["unit"].isin(validation_units)

X_train = X.loc[train_mask]
y_train = y.loc[train_mask]
X_validation = X.loc[validation_mask]
y_validation = y.loc[validation_mask]


# --------------------------------------------------
# 4. Train selected model
# --------------------------------------------------
print("\n========== TRAINING GRADIENT BOOSTING ==========")

model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)
print("Model trained successfully.")


# --------------------------------------------------
# 5. Validate model
# --------------------------------------------------
predictions = model.predict(X_validation)

mae = mean_absolute_error(y_validation, predictions)
rmse = np.sqrt(mean_squared_error(y_validation, predictions))
r2 = r2_score(y_validation, predictions)

print("\n========== VALIDATION RESULTS ==========")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")


# --------------------------------------------------
# 6. Save model and feature list
# --------------------------------------------------
models_dir = os.path.join(PROJECT_ROOT, "models")
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(
    models_dir, "gradient_boosting_rul.pkl"
)
features_path = os.path.join(
    models_dir, "feature_columns.pkl"
)

joblib.dump(model, model_path)
joblib.dump(feature_columns, features_path)

print("\n========== SAVED FILES ==========")
print("Model:", model_path)
print("Features:", features_path)

# Save validation metrics for project reporting
results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

metrics = pd.DataFrame([{
    "Model": "Gradient Boosting",
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "Validation_Engines": len(validation_units)
}])

metrics.to_csv(
    os.path.join(results_dir, "final_model_validation.csv"),
    index=False
)

print("Validation metrics saved.")
print("\n========== FINAL MODEL TRAINING COMPLETE ==========")
