import os
import sys

import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add project root to Python path
sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from src.components.data_ingestion import load_data
from src.components.rul_creation import create_rul


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n========== LOADING DATA ==========")

project_root = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

data_path = os.path.join(
    project_root,
    "data",
    "raw",
    "train_FD001.txt"
)

df = load_data(data_path)

print(f"Dataset shape: {df.shape}")


# ============================================================
# 2. CREATE RUL
# ============================================================

print("\n========== CREATING RUL ==========")

df = create_rul(df)

print(f"Dataset shape after RUL creation: {df.shape}")


# ============================================================
# 3. SELECT FEATURES
# ============================================================

print("\n========== SELECTING FEATURES ==========")

feature_columns = [
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21"
]

X = df[feature_columns]
y = df["RUL"]


print(f"Number of features: {len(feature_columns)}")
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")


# ============================================================
# 4. TRAIN / VALIDATION SPLIT BY ENGINE
# ============================================================

print("\n========== TRAIN / VALIDATION SPLIT ==========")

unique_units = df["unit"].unique()

np.random.seed(42)

np.random.shuffle(unique_units)

split_index = int(len(unique_units) * 0.8)

train_units = unique_units[:split_index]
validation_units = unique_units[split_index:]

train_df = df[df["unit"].isin(train_units)]
validation_df = df[df["unit"].isin(validation_units)]

X_train = train_df[feature_columns]
y_train = train_df["RUL"]

X_validation = validation_df[feature_columns]
y_validation = validation_df["RUL"]


print(f"Training engines: {len(train_units)}")
print(f"Validation engines: {len(validation_units)}")

print(f"Training rows: {len(train_df)}")
print(f"Validation rows: {len(validation_df)}")


# ============================================================
# 5. TRAIN BASELINE MODEL
# ============================================================

print("\n========== TRAINING BASELINE MODEL ==========")

model = LinearRegression()

model.fit(
    X_train,
    y_train
)

print("Linear Regression model trained successfully.")


# ============================================================
# 6. PREDICTION
# ============================================================

print("\n========== MAKING PREDICTIONS ==========")

y_pred = model.predict(
    X_validation
)


# ============================================================
# 7. EVALUATION
# ============================================================

print("\n========== BASELINE MODEL RESULTS ==========")

mae = mean_absolute_error(
    y_validation,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        y_pred
    )
)

r2 = r2_score(
    y_validation,
    y_pred
)


print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")


# ============================================================
# 8. SAMPLE PREDICTIONS
# ============================================================

print("\n========== SAMPLE PREDICTIONS ==========")

comparison = pd.DataFrame({
    "Actual_RUL": y_validation.values[:10],
    "Predicted_RUL": y_pred[:10]
})

print(comparison)


print("\n========== BASELINE MODEL COMPLETE ==========")
