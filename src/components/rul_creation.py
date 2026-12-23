import sys
import pandas as pd

from src.logger import logging
from src.exception import CustomException


def create_rul(df: pd.DataFrame) -> pd.DataFrame:

    try:
        logging.info("Starting RUL creation")

        # Find maximum cycle for each engine
        max_cycle = df.groupby("unit")["cycle"].max().reset_index()

        max_cycle.columns = ["unit", "max_cycle"]

        # Merge maximum cycle with original dataset
        df = df.merge(
            max_cycle,
            on="unit",
            how="left"
        )

        # Calculate Remaining Useful Life
        df["RUL"] = df["max_cycle"] - df["cycle"]

        # Remove helper column
        df.drop(
            columns=["max_cycle"],
            inplace=True
        )

        logging.info("RUL created successfully")
        logging.info(f"Dataset shape after RUL creation: {df.shape}")

        return df

    except Exception as e:

        logging.error("Error occurred during RUL creation")

        raise CustomException(e, sys)
