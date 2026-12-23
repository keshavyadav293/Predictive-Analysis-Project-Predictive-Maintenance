import json
import os
import sys
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from src.components.data_transformation import FEATURE_COLUMNS
from src.components.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    TIME_AWARE_FEATURE_COLUMNS,
    build_time_aware_features,
)
from src.exception import CustomException
from src.logger import PROJECT_ROOT, logging


class PredictPipeline:
    """
    Authoritative inference pipeline with in-memory model caching.

    Automatically detects whether the deployed model requires time-aware
    engineered features or baseline features from `artifacts/model_metadata.json`
    and applies the exact same preprocessing used during training.
    """

    _cached_model: Any = None
    _cached_model_mtime: Optional[float] = None
    _cached_metadata: Optional[Dict[str, Any]] = None
    _cached_metadata_mtime: Optional[float] = None

    def __init__(
        self,
        model_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
    ):
        self.model_path = model_path or str(PROJECT_ROOT / "artifacts" / "model.pkl")
        self.metadata_path = metadata_path or str(
            PROJECT_ROOT / "artifacts" / "model_metadata.json"
        )

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Trained model artifact not found: {self.model_path}. "
                "Run `python -m src.pipeline.train_pipeline` first."
            )

        mtime = os.path.getmtime(self.model_path)
        if (
            PredictPipeline._cached_model is None
            or PredictPipeline._cached_model_mtime != mtime
        ):
            logging.info(f"Loading model artifact into memory: {self.model_path}")
            PredictPipeline._cached_model = joblib.load(self.model_path)
            PredictPipeline._cached_model_mtime = mtime
        return PredictPipeline._cached_model

    def load_metadata(self) -> Dict[str, Any]:
        if not os.path.exists(self.metadata_path):
            return {
                "selected_model": "Deployed Pipeline Model",
                "feature_set": "baseline",
                "feature_columns": list(BASE_FEATURE_COLUMNS),
            }

        mtime = os.path.getmtime(self.metadata_path)
        if (
            PredictPipeline._cached_metadata is None
            or PredictPipeline._cached_metadata_mtime != mtime
        ):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                PredictPipeline._cached_metadata = json.load(f)
            PredictPipeline._cached_metadata_mtime = mtime
        return PredictPipeline._cached_metadata

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        metadata = self.load_metadata()
        feature_set = metadata.get("feature_set", "baseline")
        required_cols: List[str] = metadata.get("feature_columns", list(BASE_FEATURE_COLUMNS))

        # Verify base columns exist before feature engineering
        missing_base = [c for c in BASE_FEATURE_COLUMNS if c not in df.columns]
        if missing_base:
            raise ValueError(f"Missing required base feature columns: {missing_base}")

        if feature_set == "time_aware":
            # Compute causal per-engine time-aware features if not already present
            if not all(col in df.columns for col in required_cols):
                prepared = build_time_aware_features(df)
            else:
                prepared = df
        else:
            prepared = df

        missing_final = [c for c in required_cols if c not in prepared.columns]
        if missing_final:
            raise ValueError(f"Missing required model feature columns: {missing_final}")

        return prepared[required_cols].copy()

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Generate non-negative RUL predictions for every row in `features`.
        Automatically constructs causal time-aware features per engine when required.
        """
        try:
            logging.info(f"Running prediction pipeline on {len(features)} rows")
            model = self._load_model()
            input_data = self._prepare_features(features)
            predictions = model.predict(input_data)
            predictions = np.maximum(0.0, np.asarray(predictions, dtype=float))
            logging.info("Predictions generated successfully")
            return predictions
        except Exception as e:
            logging.error("Error occurred during prediction")
            raise CustomException(e, sys)

    def predict_latest_per_engine(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute causal predictions across full engine histories and return
        the latest recorded observation + predicted RUL for each engine.
        """
        try:
            work = df.copy()
            if "unit" not in work.columns:
                work["unit"] = 1

            work = work.sort_values(["unit", "cycle"], kind="mergesort").reset_index(drop=True)
            work["predicted_RUL"] = self.predict(work)

            latest = (
                work.groupby("unit", as_index=False)
                .tail(1)
                .sort_values("unit", kind="mergesort")
                .reset_index(drop=True)
            )
            return latest
        except Exception as e:
            logging.error("Error occurred during latest-cycle fleet prediction")
            raise CustomException(e, sys)


class CustomData:
    """Preserved single-record helper for backward compatibility."""

    def __init__(
        self,
        cycle: float,
        setting_1: float,
        setting_2: float,
        setting_3: float,
        sensor_2: float,
        sensor_3: float,
        sensor_4: float,
        sensor_6: float,
        sensor_7: float,
        sensor_8: float,
        sensor_9: float,
        sensor_11: float,
        sensor_12: float,
        sensor_13: float,
        sensor_14: float,
        sensor_15: float,
        sensor_17: float,
        sensor_20: float,
        sensor_21: float,
        unit: int = 1,
    ):
        self.unit = unit
        self.cycle = cycle
        self.setting_1 = setting_1
        self.setting_2 = setting_2
        self.setting_3 = setting_3
        self.sensor_2 = sensor_2
        self.sensor_3 = sensor_3
        self.sensor_4 = sensor_4
        self.sensor_6 = sensor_6
        self.sensor_7 = sensor_7
        self.sensor_8 = sensor_8
        self.sensor_9 = sensor_9
        self.sensor_11 = sensor_11
        self.sensor_12 = sensor_12
        self.sensor_13 = sensor_13
        self.sensor_14 = sensor_14
        self.sensor_15 = sensor_15
        self.sensor_17 = sensor_17
        self.sensor_20 = sensor_20
        self.sensor_21 = sensor_21

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            data = {
                "unit": [self.unit],
                "cycle": [self.cycle],
                "setting_1": [self.setting_1],
                "setting_2": [self.setting_2],
                "setting_3": [self.setting_3],
                "sensor_2": [self.sensor_2],
                "sensor_3": [self.sensor_3],
                "sensor_4": [self.sensor_4],
                "sensor_6": [self.sensor_6],
                "sensor_7": [self.sensor_7],
                "sensor_8": [self.sensor_8],
                "sensor_9": [self.sensor_9],
                "sensor_11": [self.sensor_11],
                "sensor_12": [self.sensor_12],
                "sensor_13": [self.sensor_13],
                "sensor_14": [self.sensor_14],
                "sensor_15": [self.sensor_15],
                "sensor_17": [self.sensor_17],
                "sensor_20": [self.sensor_20],
                "sensor_21": [self.sensor_21],
            }
            return pd.DataFrame(data, columns=["unit"] + FEATURE_COLUMNS)
        except Exception as e:
            logging.error("Error creating prediction input dataframe")
            raise CustomException(e, sys)
