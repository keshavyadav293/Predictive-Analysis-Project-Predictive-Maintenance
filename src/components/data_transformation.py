import os
import sys
from typing import List, Optional

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.components.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    TIME_AWARE_FEATURE_COLUMNS,
)
from src.exception import CustomException
from src.logger import logging

# Preserved constant name for backward compatibility with existing code/imports
FEATURE_COLUMNS: List[str] = list(BASE_FEATURE_COLUMNS)


def create_preprocessor(feature_columns: Optional[List[str]] = None) -> ColumnTransformer:
    """Create a reusable Scikit-learn preprocessing pipeline for selected numeric features."""
    try:
        cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)

        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("numeric", numeric_pipeline, cols)
            ],
            remainder="drop",
        )

    except Exception as e:
        raise CustomException(e, sys)


def transform_data(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    model_path: str,
    feature_columns: Optional[List[str]] = None,
):
    """Fit preprocessor on training data only and transform both datasets."""
    try:
        logging.info("Starting data transformation")

        cols = list(feature_columns) if feature_columns is not None else list(FEATURE_COLUMNS)

        X_train = train_df[cols]
        y_train = train_df["RUL"]

        X_validation = validation_df[cols]
        y_validation = validation_df["RUL"]

        preprocessor = create_preprocessor(cols)

        X_train_transformed = preprocessor.fit_transform(X_train)
        X_validation_transformed = preprocessor.transform(X_validation)

        model_dir = os.path.dirname(model_path)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)

        joblib.dump(preprocessor, model_path)

        train_output = pd.DataFrame(
            X_train_transformed,
            columns=cols,
            index=train_df.index,
        )
        train_output["RUL"] = y_train.to_numpy()

        validation_output = pd.DataFrame(
            X_validation_transformed,
            columns=cols,
            index=validation_df.index,
        )
        validation_output["RUL"] = y_validation.to_numpy()

        logging.info("Transformation completed successfully")

        return train_output, validation_output, preprocessor

    except Exception as e:
        logging.error("Error occurred during data transformation")
        raise CustomException(e, sys)
