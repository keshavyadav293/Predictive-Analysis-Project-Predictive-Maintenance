import os
import sys

sys.path.append(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

from src.components.data_ingestion import load_data
from src.components.rul_creation import create_rul


# Dataset path
data_path = os.path.join(
    "data",
    "raw",
    "train_FD001.txt"
)


# Load dataset
df = load_data(data_path)

print("\n========== BEFORE RUL ==========")
print(df.shape)


# Create RUL
df = create_rul(df)

print("\n========== AFTER RUL ==========")
print(df.shape)


print("\n========== RUL COLUMN ==========")
print(
    df[["unit", "cycle", "RUL"]].head(10)
)


print("\n========== LAST CYCLE OF ENGINES ==========")

print(
    df.groupby("unit")
      .tail(1)[["unit", "cycle", "RUL"]]
      .head(10)
)


print("\n========== RUL STATISTICS ==========")

print(df["RUL"].describe())
