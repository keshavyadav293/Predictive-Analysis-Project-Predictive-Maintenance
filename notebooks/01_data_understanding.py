import os
import sys
import pandas as pd

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.components.data_ingestion import load_data


# Dataset path
data_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "raw",
    "train_FD001.txt"
)


# Load dataset
df = load_data(data_path)


print("\n========== DATASET SHAPE ==========")
print(df.shape)


print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())


print("\n========== FIRST 5 ROWS ==========")
print(df.head())


print("\n========== LAST 5 ROWS ==========")
print(df.tail())


print("\n========== DATA TYPES ==========")
print(df.dtypes)


print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())


print("\n========== TOTAL MISSING VALUES ==========")
print(df.isnull().sum().sum())


print("\n========== DUPLICATE ROWS ==========")
print(df.duplicated().sum())


print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())



print("\n========== SENSOR VARIABILITY ==========")

sensor_columns = [
    "sensor_1", "sensor_2", "sensor_3", "sensor_4",
    "sensor_5", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_10", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16",
    "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]

sensor_summary = pd.DataFrame({
    "unique_values": df[sensor_columns].nunique(),
    "std": df[sensor_columns].std(),
    "min": df[sensor_columns].min(),
    "max": df[sensor_columns].max()
})

print(sensor_summary)


print("\n========== CONSTANT SENSORS ==========")

constant_sensors = [
    sensor for sensor in sensor_columns
    if df[sensor].nunique() <= 1
]

print(constant_sensors)


print("\n========== LOW VARIANCE SENSORS ==========")

low_variance_sensors = sensor_summary[
    sensor_summary["std"] < 0.01
].index.tolist()

print(low_variance_sensors)


print("\n========== ENGINE LIFE ANALYSIS ==========")

engine_life = df.groupby("unit")["cycle"].max()

print("\nEngine life (maximum cycle) for each engine:")
print(engine_life)


print("\n========== ENGINE LIFE STATISTICS ==========")

print(engine_life.describe())


print("\n========== SHORTEST ENGINE LIFE ==========")

print(engine_life.sort_values().head(10))


print("\n========== LONGEST ENGINE LIFE ==========")

print(engine_life.sort_values(ascending=False).head(10))


print("\n========== NUMBER OF UNIQUE ENGINES ==========")

print(df["unit"].nunique())



import matplotlib.pyplot as plt


# ============================================================
# VISUAL EDA
# ============================================================

print("\n========== CREATING VISUALIZATIONS ==========")


# Create figures directory
figures_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results",
    "figures"
)

os.makedirs(figures_path, exist_ok=True)


# ------------------------------------------------------------
# 1. Distribution of Engine Lifetimes
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(engine_life, bins=15, edgecolor="black")

plt.title("Distribution of Engine Lifetimes")
plt.xlabel("Maximum Cycle")
plt.ylabel("Number of Engines")

plt.tight_layout()

plt.savefig(
    os.path.join(figures_path, "engine_life_distribution.png"),
    dpi=300
)

plt.show()


# ------------------------------------------------------------
# 2. Engine Life for Each Engine
# ------------------------------------------------------------

plt.figure(figsize=(14, 6))

plt.bar(engine_life.index, engine_life.values)

plt.title("Engine Life by Engine Unit")
plt.xlabel("Engine Unit")
plt.ylabel("Maximum Cycle")

plt.tight_layout()

plt.savefig(
    os.path.join(figures_path, "engine_life_by_unit.png"),
    dpi=300
)

plt.show()


# ------------------------------------------------------------
# 3. Sensor Degradation Example
# ------------------------------------------------------------

selected_sensors = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_11",
    "sensor_14",
    "sensor_21"
]

for sensor in selected_sensors:

    plt.figure(figsize=(10, 6))

    engine_data = df[df["unit"] == 1]

    plt.plot(
        engine_data["cycle"],
        engine_data[sensor]
    )

    plt.title(f"{sensor} Trend for Engine Unit 1")
    plt.xlabel("Cycle")
    plt.ylabel(sensor)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            figures_path,
            f"{sensor}_trend_engine_1.png"
        ),
        dpi=300
    )

    plt.show()


print("\nVisualizations saved successfully!")
print(f"Location: {figures_path}")
