import os
import sys
import numpy as np
import pandas as pd

from src.logger import logging
from src.exception import CustomException
from src.components.rul_creation import create_rul


COLUMNS = [
    "unit", "cycle",
    "setting_1", "setting_2", "setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4",
    "sensor_5", "sensor_6", "sensor_7", "sensor_8",
    "sensor_9", "sensor_10", "sensor_11", "sensor_12",
    "sensor_13", "sensor_14", "sensor_15", "sensor_16",
    "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21",
]


def load_data(data_path: str) -> pd.DataFrame:
    """Load the whitespace-separated NASA C-MAPSS FD001 dataset."""
    try:
        logging.info(f"Starting data ingestion from: {data_path}")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset file not found: {data_path}")

        df = pd.read_csv(
            data_path,
            sep=r"\s+",
            header=None,
        )

        # NASA files can contain trailing whitespace columns.
        df = df.dropna(axis=1, how="all")

        if df.shape[1] != len(COLUMNS):
            raise ValueError(
                f"Expected {len(COLUMNS)} columns in NASA FD001 file, got {df.shape[1]}."
            )

        df.columns = COLUMNS

        logging.info(f"Dataset loaded successfully: {df.shape}")
        return df

    except Exception as e:
        logging.error("Error occurred during data ingestion")
        raise CustomException(e, sys)


def load_rul_data(rul_path: str) -> pd.Series:
    """Load the official NASA C-MAPSS FD001 ground-truth RUL file for evaluation only."""
    try:
        logging.info(f"Loading official RUL ground-truth file for evaluation: {rul_path}")

        if not os.path.exists(rul_path):
            raise FileNotFoundError(f"RUL file not found: {rul_path}")

        rul_df = pd.read_csv(
            rul_path,
            sep=r"\s+",
            header=None,
            names=["actual_RUL"],
        )
        return rul_df["actual_RUL"]

    except Exception as e:
        logging.error("Error occurred loading official RUL file")
        raise CustomException(e, sys)


def initiate_data_ingestion(data_path: str, output_dir: str):
    """Create RUL labels, split by engine (80/20), and save datasets."""
    try:
        logging.info("Starting the ingestion pipeline")

        df = load_data(data_path)
        df = create_rul(df)

        # Split by engine, never by individual rows, to prevent data leakage.
        units = np.random.RandomState(42).permutation(
            df["unit"].unique()
        )
        split_index = int(len(units) * 0.8)

        train_units = units[:split_index]
        validation_units = units[split_index:]

        train_df = df[df["unit"].isin(train_units)].copy()
        validation_df = df[
            df["unit"].isin(validation_units)
        ].copy()

        os.makedirs(output_dir, exist_ok=True)

        train_path = os.path.join(output_dir, "train.csv")
        validation_path = os.path.join(output_dir, "validation.csv")

        train_df.to_csv(train_path, index=False)
        validation_df.to_csv(validation_path, index=False)

        logging.info(f"Training data saved: {train_path}")
        logging.info(f"Validation data saved: {validation_path}")
        logging.info(
            f"Training engines: {train_df['unit'].nunique()}; "
            f"validation engines: {validation_df['unit'].nunique()}"
        )

        return train_path, validation_path

    except Exception as e:
        logging.error("Error occurred in the ingestion pipeline")
        raise CustomException(e, sys)
