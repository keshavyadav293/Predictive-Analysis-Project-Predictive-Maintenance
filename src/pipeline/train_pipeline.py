"""
Authoritative End-to-End Training & Evaluation Pipeline for Predictive Maintenance.

Run from the project root:
    python -m src.pipeline.train_pipeline
"""

import os
import sys

from src.components.data_ingestion import initiate_data_ingestion
from src.components.model_trainer import train_model
from src.exception import CustomException
from src.logger import PROJECT_ROOT, logging


def run_training_pipeline():
    """Execute ingestion, engine-level splitting, time-aware training, tuning, and test evaluation."""
    try:
        logging.info("===== Starting End-to-End Predictive Maintenance Training Pipeline =====")

        raw_train_path = str(PROJECT_ROOT / "data" / "raw" / "train_FD001.txt")
        raw_test_path = str(PROJECT_ROOT / "data" / "raw" / "test_FD001.txt")
        raw_rul_path = str(PROJECT_ROOT / "data" / "raw" / "RUL_FD001.txt")
        data_output_dir = str(PROJECT_ROOT / "artifacts" / "data")

        train_path, validation_path = initiate_data_ingestion(
            data_path=raw_train_path,
            output_dir=data_output_dir,
        )

        best_model, metadata = train_model(
            train_path=train_path,
            validation_path=validation_path,
            test_path=raw_test_path,
            rul_path=raw_rul_path,
        )

        logging.info("===== End-to-End Training Pipeline Completed Successfully =====")
        return best_model, metadata

    except Exception as e:
        logging.error("Training pipeline failed")
        raise CustomException(e, sys)


if __name__ == "__main__":
    run_training_pipeline()
