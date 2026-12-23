
import os
import sys

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)

from src.components.data_ingestion import load_data
from src.components.rul_creation import create_rul


# --------------------------------------------------
# 1. Load data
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
# 3. Split by engine to prevent engine-level leakage
# --------------------------------------------------
print("\n========== SPLITTING DATA ==========")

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

print("Training engines:", len(train_units))
print("Validation engines:", len(validation_units))
print("Training rows:", len(X_train))
print("Validation rows:", len(X_validation))


# --------------------------------------------------
# 4. Define models
# --------------------------------------------------
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),
    "Random Forest": Pipeline([
        ("model", RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ]),
    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ])
}


# --------------------------------------------------
# 5. Train and evaluate
# --------------------------------------------------
print("\n========== MODEL COMPARISON ==========")

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)
    predictions = model.predict(X_validation)

    mae = mean_absolute_error(y_validation, predictions)
    rmse = np.sqrt(mean_squared_error(y_validation, predictions))
    r2 = r2_score(y_validation, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


# --------------------------------------------------
# 6. Display and save comparison
# --------------------------------------------------
results_df = pd.DataFrame(results)
results_df = results_df.sort_values("MAE").reset_index(drop=True)

print("\n========== FINAL COMPARISON ==========")
print(results_df.to_string(index=False))

results_dir = os.path.join(PROJECT_ROOT, "results")
os.makedirs(results_dir, exist_ok=True)

results_path = os.path.join(
    results_dir, "model_comparison.csv"
)
results_df.to_csv(results_path, index=False)

print("\nComparison saved to:", results_path)
print("Best model by validation MAE:", results_df.iloc[0]["Model"])
print("\n========== MODEL COMPARISON COMPLETE ==========")
