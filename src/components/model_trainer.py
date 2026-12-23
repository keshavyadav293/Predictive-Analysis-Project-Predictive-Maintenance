import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.components.data_ingestion import load_data, load_rul_data
from src.components.data_transformation import create_preprocessor
from src.components.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    DEGRADATION_SENSORS,
    LONG_WINDOW,
    SHORT_WINDOW,
    TIME_AWARE_FEATURE_COLUMNS,
    build_time_aware_features,
)
from src.exception import CustomException
from src.logger import PROJECT_ROOT, logging
from src.utils.maintenance import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
    evaluate_critical_detection,
)


def _compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    y_pred_clipped = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    y_true_arr = np.asarray(y_true, dtype=float)
    mae = float(mean_absolute_error(y_true_arr, y_pred_clipped))
    rmse = float(np.sqrt(mean_squared_error(y_true_arr, y_pred_clipped)))
    r2 = float(r2_score(y_true_arr, y_pred_clipped))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def _extract_feature_importance(
    pipeline: Pipeline,
    feature_columns: List[str],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    top_n: int = 25,
) -> Tuple[List[Dict[str, Any]], str]:
    """Extract native tree importance or validation permutation importance."""
    estimator = pipeline.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
        method = "native_impurity_importance"
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_, dtype=float))
        method = "absolute_linear_coefficients"
    else:
        perm = permutation_importance(
            pipeline,
            X_val,
            y_val,
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=42,
            n_jobs=1,
        )
        importances = np.maximum(0.0, perm.importances_mean)
        method = "permutation_importance_validation_mae"

    total = float(np.sum(importances))
    normalized = importances / total if total > 0 else importances

    rows = [
        {
            "feature": col,
            "importance": round(float(raw), 6),
            "importance_pct": round(float(norm * 100.0), 3),
        }
        for col, raw, norm in zip(feature_columns, importances, normalized)
    ]
    rows.sort(key=lambda r: r["importance"], reverse=True)
    return rows[:top_n], method


def evaluate_on_official_test(
    model_pipeline: Pipeline,
    feature_set: str,
    feature_columns: List[str],
    test_path: str,
    rul_path: str,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Independently evaluate the finalized model on the official NASA C-MAPSS FD001
    test dataset (`test_FD001.txt` + `RUL_FD001.txt`).

    `RUL_FD001.txt` is used exclusively as ground-truth evaluation labels and is
    never used as a model input.
    """
    test_df = load_data(test_path)
    actual_rul_series = load_rul_data(rul_path)

    if feature_set == "time_aware":
        test_prepared = build_time_aware_features(test_df)
    else:
        test_prepared = test_df.copy()

    # Keep the latest recorded cycle per test engine (matching official NASA evaluation protocol)
    test_last = (
        test_prepared.sort_values(["unit", "cycle"], kind="mergesort")
        .groupby("unit", as_index=False)
        .tail(1)
        .sort_values("unit", kind="mergesort")
        .reset_index(drop=True)
    )

    if len(test_last) != len(actual_rul_series):
        raise ValueError(
            f"Mismatch between test engines ({len(test_last)}) and official RUL rows ({len(actual_rul_series)})."
        )

    X_test = test_last[feature_columns]
    raw_preds = model_pipeline.predict(X_test)
    predictions = np.maximum(0.0, np.asarray(raw_preds, dtype=float))
    actual = actual_rul_series.to_numpy(dtype=float)

    reg_metrics = _compute_regression_metrics(actual, predictions)
    crit_metrics = evaluate_critical_detection(
        actual,
        predictions,
        critical_threshold=DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold=DEFAULT_WARNING_THRESHOLD,
    )

    results_df = pd.DataFrame(
        {
            "unit": test_last["unit"].astype(int).to_numpy(),
            "last_cycle": test_last["cycle"].astype(int).to_numpy(),
            "actual_RUL": np.round(actual, 2),
            "predicted_RUL": np.round(predictions, 2),
            "residual": np.round(predictions - actual, 2),
            "absolute_error": np.round(np.abs(actual - predictions), 2),
        }
    )

    summary = {
        "test_engines": int(len(results_df)),
        "test_rows_total": int(len(test_df)),
        **reg_metrics,
        "critical_detection": crit_metrics,
    }
    return summary, results_df


def train_model(
    train_path: str = None,
    validation_path: str = None,
    test_path: str = None,
    rul_path: str = None,
    artifacts_dir: str = None,
    results_dir: str = None,
):
    """
    Authoritative training, comparison, hyperparameter tuning, validation, and
    independent official test evaluation pipeline.

    1. Preserves the engine-grouped 80/20 train/validation split (zero engine overlap).
    2. Compares Baseline (19 static features) vs Time-Aware (117 causal temporal features)
       across Linear/Ridge, RandomForest, GradientBoosting, and HistGradientBoosting
       using 5-fold GroupKFold cross-validation on training engines ONLY.
    3. Tunes the top candidate model family using GridSearchCV + GroupKFold on training
       engines ONLY.
    4. Evaluates on the held-out 20-engine validation split.
    5. Performs independent evaluation on the official NASA FD001 test set (100 engines).
    6. Persists one single authoritative model, preprocessor, metadata JSON, and CSV reports.
    """
    try:
        logging.info("Starting authoritative model training and evaluation pipeline")

        train_path = train_path or str(PROJECT_ROOT / "artifacts" / "data" / "train.csv")
        validation_path = validation_path or str(
            PROJECT_ROOT / "artifacts" / "data" / "validation.csv"
        )
        test_path = test_path or str(PROJECT_ROOT / "data" / "raw" / "test_FD001.txt")
        rul_path = rul_path or str(PROJECT_ROOT / "data" / "raw" / "RUL_FD001.txt")
        artifacts_dir = artifacts_dir or str(PROJECT_ROOT / "artifacts")
        results_dir = results_dir or str(PROJECT_ROOT / "results")

        train_df = pd.read_csv(train_path)
        validation_df = pd.read_csv(validation_path)

        # Verify zero engine leakage between training and validation splits
        overlap = set(train_df["unit"].unique()).intersection(
            set(validation_df["unit"].unique())
        )
        if overlap:
            raise ValueError(
                f"Engine leakage detected between train and validation splits: {overlap}"
            )

        logging.info(
            f"Loaded train ({train_df.shape}, {train_df['unit'].nunique()} engines) "
            f"and validation ({validation_df.shape}, {validation_df['unit'].nunique()} engines)"
        )

        # Build causal time-aware features independently for train and validation
        train_ta_df = build_time_aware_features(train_df)
        validation_ta_df = build_time_aware_features(validation_df)

        y_train = train_df["RUL"].to_numpy(dtype=float)
        y_validation = validation_df["RUL"].to_numpy(dtype=float)
        groups = train_df["unit"].to_numpy()

        cv = GroupKFold(n_splits=5)

        # Define candidate models across both Baseline (static) and Time-Aware feature sets
        candidates = [
            (
                "LinearRegression (Baseline)",
                "LinearRegression",
                "baseline",
                BASE_FEATURE_COLUMNS,
                LinearRegression(),
            ),
            (
                "RandomForest (Baseline)",
                "RandomForest",
                "baseline",
                BASE_FEATURE_COLUMNS,
                RandomForestRegressor(
                    n_estimators=120, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1
                ),
            ),
            (
                "GradientBoosting (Baseline)",
                "GradientBoosting",
                "baseline",
                BASE_FEATURE_COLUMNS,
                GradientBoostingRegressor(
                    n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42
                ),
            ),
            (
                "HistGradientBoosting (Baseline)",
                "HistGradientBoosting",
                "baseline",
                BASE_FEATURE_COLUMNS,
                HistGradientBoostingRegressor(
                    max_iter=150, learning_rate=0.05, max_leaf_nodes=31, random_state=42
                ),
            ),
            (
                "Ridge Regression (Time-Aware)",
                "Ridge",
                "time_aware",
                TIME_AWARE_FEATURE_COLUMNS,
                Ridge(alpha=10.0),
            ),
            (
                "RandomForest (Time-Aware)",
                "RandomForest",
                "time_aware",
                TIME_AWARE_FEATURE_COLUMNS,
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=12,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
            (
                "GradientBoosting (Time-Aware)",
                "GradientBoosting",
                "time_aware",
                TIME_AWARE_FEATURE_COLUMNS,
                GradientBoostingRegressor(
                    n_estimators=100,
                    learning_rate=0.05,
                    max_depth=3,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    subsample=0.8,
                    random_state=42,
                ),
            ),
            (
                "HistGradientBoosting (Time-Aware)",
                "HistGradientBoosting",
                "time_aware",
                TIME_AWARE_FEATURE_COLUMNS,
                HistGradientBoostingRegressor(
                    max_iter=150,
                    learning_rate=0.05,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]

        print("\n========== MODEL COMPARISON (5-FOLD ENGINE-GROUPED CV) ==========")
        comparison_rows: List[Dict[str, Any]] = []

        for label, family, feat_set, feat_cols, estimator in candidates:
            src_train = train_ta_df if feat_set == "time_aware" else train_df
            src_val = validation_ta_df if feat_set == "time_aware" else validation_df

            X_tr = src_train[feat_cols]
            X_va = src_val[feat_cols]

            pipe = Pipeline(
                [
                    ("preprocessor", create_preprocessor(feat_cols)),
                    ("model", estimator),
                ]
            )

            cv_n_jobs = 1 if family == "HistGradientBoosting" else 4
            cv_out = cross_validate(
                pipe,
                X_tr,
                y_train,
                groups=groups,
                cv=cv,
                scoring={
                    "mae": "neg_mean_absolute_error",
                    "rmse": "neg_root_mean_squared_error",
                    "r2": "r2",
                },
                n_jobs=cv_n_jobs,
            )

            cv_mae = float(-np.mean(cv_out["test_mae"]))
            cv_rmse = float(-np.mean(cv_out["test_rmse"]))
            cv_r2 = float(np.mean(cv_out["test_r2"]))

            # Fit on full 80-engine train split and evaluate on 20-engine validation split
            pipe.fit(X_tr, y_train)
            val_preds = pipe.predict(X_va)
            val_metrics = _compute_regression_metrics(y_validation, val_preds)

            row = {
                "model": label,
                "model_family": family,
                "feature_set": feat_set,
                "num_features": len(feat_cols),
                "cv_MAE": round(cv_mae, 4),
                "cv_RMSE": round(cv_rmse, 4),
                "cv_R2": round(cv_r2, 4),
                "validation_MAE": val_metrics["mae"],
                "validation_RMSE": val_metrics["rmse"],
                "validation_R2": val_metrics["r2"],
            }
            comparison_rows.append(row)

            print(
                f"{label:35s} | CV MAE: {cv_mae:7.4f} | Val MAE: {val_metrics['mae']:7.4f} "
                f"| Val RMSE: {val_metrics['rmse']:7.4f} | Val R2: {val_metrics['r2']:.4f}",
                flush=True,
            )
            logging.info(
                f"Evaluated {label}: CV MAE={cv_mae:.4f}, Val MAE={val_metrics['mae']:.4f}, Val R2={val_metrics['r2']:.4f}"
            )

        comparison_df = pd.DataFrame(comparison_rows).sort_values("cv_MAE").reset_index(drop=True)

        # Select top candidate strictly by training GroupKFold CV MAE (never test data!)
        top_row = comparison_df.iloc[0]
        selected_family = str(top_row["model_family"])
        selected_feature_set = str(top_row["feature_set"])
        selected_feature_cols = (
            TIME_AWARE_FEATURE_COLUMNS
            if selected_feature_set == "time_aware"
            else BASE_FEATURE_COLUMNS
        )

        print(
            f"\nSelected candidate for hyperparameter tuning (by CV MAE): "
            f"{top_row['model']} (CV MAE = {top_row['cv_MAE']:.4f})"
        )

        # Hyperparameter tuning strictly on training split via 5-fold GroupKFold
        tuning_specs = {
            "HistGradientBoosting": (
                HistGradientBoostingRegressor(random_state=42),
                {
                    "model__learning_rate": [0.03, 0.05, 0.08],
                    "model__max_iter": [120, 200],
                    "model__max_leaf_nodes": [15, 31],
                    "model__min_samples_leaf": [20, 40],
                    "model__l2_regularization": [0.0, 1.0],
                },
            ),
            "RandomForest": (
                RandomForestRegressor(random_state=42, n_jobs=1),
                {
                    "model__n_estimators": [150, 220],
                    "model__max_depth": [10, 14, None],
                    "model__min_samples_leaf": [3, 5],
                    "model__max_features": ["sqrt", 0.35],
                },
            ),
            "GradientBoosting": (
                GradientBoostingRegressor(random_state=42),
                {
                    "model__n_estimators": [120, 200],
                    "model__learning_rate": [0.03, 0.05],
                    "model__max_depth": [3, 4],
                    "model__min_samples_leaf": [5, 10],
                    "model__max_features": ["sqrt", 0.5],
                    "model__subsample": [0.8],
                },
            ),
            "Ridge": (
                Ridge(),
                {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]},
            ),
            "LinearRegression": (
                LinearRegression(),
                {"model__fit_intercept": [True, False]},
            ),
        }

        base_estimator, param_grid = tuning_specs[selected_family]
        tuning_pipeline = Pipeline(
            [
                ("preprocessor", create_preprocessor(selected_feature_cols)),
                ("model", base_estimator),
            ]
        )

        train_selected_df = (
            train_ta_df if selected_feature_set == "time_aware" else train_df
        )
        val_selected_df = (
            validation_ta_df if selected_feature_set == "time_aware" else validation_df
        )

        X_train_final = train_selected_df[selected_feature_cols]
        X_val_final = val_selected_df[selected_feature_cols]

        grid_n_jobs = 1 if selected_family == "HistGradientBoosting" else 4
        search = GridSearchCV(
            estimator=tuning_pipeline,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=cv,
            n_jobs=grid_n_jobs,
            refit=True,
        )
        search.fit(X_train_final, y_train, groups=groups)

        best_model: Pipeline = search.best_estimator_
        tuned_cv_mae = round(float(-search.best_score_), 4)
        best_params = search.best_params_

        # Evaluate tuned model on 20-engine validation split
        val_predictions = np.maximum(0.0, best_model.predict(X_val_final))
        val_reg_metrics = _compute_regression_metrics(y_validation, val_predictions)
        val_crit_all = evaluate_critical_detection(
            y_validation,
            val_predictions,
            critical_threshold=DEFAULT_CRITICAL_THRESHOLD,
            warning_threshold=DEFAULT_WARNING_THRESHOLD,
        )

        selected_display_name = f"{selected_family} (Tuned, {'Time-Aware' if selected_feature_set == 'time_aware' else 'Baseline'})"

        print("\n========== TUNED MODEL VALIDATION RESULTS ==========")
        print(f"Selected Model : {selected_display_name}")
        print(f"Best Params    : {best_params}")
        print(f"Tuned CV MAE   : {tuned_cv_mae:.4f}")
        print(f"Validation MAE : {val_reg_metrics['mae']:.4f}")
        print(f"Validation RMSE: {val_reg_metrics['rmse']:.4f}")
        print(f"Validation R2  : {val_reg_metrics['r2']:.4f}")
        print(
            f"Validation Critical Recall: {val_crit_all['recall']:.4f} | "
            f"Precision: {val_crit_all['precision']:.4f}"
        )

        # Feature importance for the selected deployed model
        feature_importances, importance_method = _extract_feature_importance(
            best_model,
            selected_feature_cols,
            X_val_final,
            pd.Series(y_validation),
            top_n=25,
        )

        # Independent evaluation on official NASA C-MAPSS FD001 test set
        official_test_summary, official_test_df = evaluate_on_official_test(
            model_pipeline=best_model,
            feature_set=selected_feature_set,
            feature_columns=selected_feature_cols,
            test_path=test_path,
            rul_path=rul_path,
        )

        print("\n========== INDEPENDENT OFFICIAL NASA TEST RESULTS (100 ENGINES) ==========")
        print(f"Official Test MAE  : {official_test_summary['mae']:.4f}")
        print(f"Official Test RMSE : {official_test_summary['rmse']:.4f}")
        print(f"Official Test R2   : {official_test_summary['r2']:.4f}")
        crit_test = official_test_summary["critical_detection"]
        print(
            f"Critical Detection (RUL <= {int(DEFAULT_CRITICAL_THRESHOLD)}): "
            f"Precision={crit_test['precision']:.4f}, Recall={crit_test['recall']:.4f}, "
            f"F1={crit_test['f1_score']:.4f}, Missed Critical Engines={crit_test['missed_critical_engines']}/{crit_test['actual_critical_count']}"
        )

        # Save authoritative model, preprocessor, metadata JSON, and CSV reports
        os.makedirs(artifacts_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        model_path = os.path.join(artifacts_dir, "model.pkl")
        preprocessor_path = os.path.join(artifacts_dir, "preprocessor.pkl")
        metadata_path = os.path.join(artifacts_dir, "model_metadata.json")

        joblib.dump(best_model, model_path)
        joblib.dump(best_model.named_steps["preprocessor"], preprocessor_path)

        # Save CSV reports
        comparison_df.to_csv(
            os.path.join(results_dir, "model_comparison.csv"), index=False
        )

        pd.DataFrame(
            [
                {
                    "selected_model": selected_display_name,
                    "model_family": selected_family,
                    "feature_set": selected_feature_set,
                    "num_features": len(selected_feature_cols),
                    "best_parameters": str(best_params),
                    "tuned_cv_MAE": tuned_cv_mae,
                    "validation_MAE": val_reg_metrics["mae"],
                    "validation_RMSE": val_reg_metrics["rmse"],
                    "validation_R2": val_reg_metrics["r2"],
                    "official_test_MAE": official_test_summary["mae"],
                    "official_test_RMSE": official_test_summary["rmse"],
                    "official_test_R2": official_test_summary["r2"],
                }
            ]
        ).to_csv(os.path.join(results_dir, "model_metrics.csv"), index=False)

        pd.DataFrame(
            [
                {
                    "Model": selected_display_name,
                    "Feature_Set": selected_feature_set,
                    "MAE": official_test_summary["mae"],
                    "RMSE": official_test_summary["rmse"],
                    "R2": official_test_summary["r2"],
                    "Test_Engines": official_test_summary["test_engines"],
                    "Critical_Precision": crit_test["precision"],
                    "Critical_Recall": crit_test["recall"],
                    "Critical_F1": crit_test["f1_score"],
                    "Missed_Critical_Engines": crit_test["missed_critical_engines"],
                }
            ]
        ).to_csv(os.path.join(results_dir, "official_test_metrics.csv"), index=False)

        official_test_df.to_csv(
            os.path.join(results_dir, "official_test_results.csv"), index=False
        )

        pd.DataFrame(feature_importances).to_csv(
            os.path.join(results_dir, "feature_importance.csv"), index=False
        )

        # Compute baseline best vs time-aware best comparison stats
        baseline_best_row = comparison_df[comparison_df["feature_set"] == "baseline"].iloc[0]
        time_aware_best_row = comparison_df[comparison_df["feature_set"] == "time_aware"].iloc[0]

        metadata: Dict[str, Any] = {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "selected_model": selected_display_name,
            "model_family": selected_family,
            "feature_set": selected_feature_set,
            "feature_columns": selected_feature_cols,
            "base_feature_columns": BASE_FEATURE_COLUMNS,
            "degradation_sensors": DEGRADATION_SENSORS,
            "rolling_windows": {"short": SHORT_WINDOW, "long": LONG_WINDOW},
            "num_features": len(selected_feature_cols),
            "best_parameters": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in best_params.items()},
            "cross_validation": {
                "strategy": "5-fold GroupKFold (grouped by engine unit)",
                "tuned_cv_mae": tuned_cv_mae,
            },
            "dataset_statistics": {
                "dataset_name": "NASA C-MAPSS FD001",
                "train_engines": int(train_df["unit"].nunique()),
                "validation_engines": int(validation_df["unit"].nunique()),
                "train_rows": int(len(train_df)),
                "validation_rows": int(len(validation_df)),
                "official_test_engines": int(official_test_summary["test_engines"]),
                "official_test_rows": int(official_test_summary["test_rows_total"]),
                "split_policy": "80/20 engine-level split (RandomState(42)), zero engine overlap",
                "raw_columns": 26,
                "constant_columns_excluded": [
                    "sensor_1",
                    "sensor_5",
                    "sensor_10",
                    "sensor_16",
                    "sensor_18",
                    "sensor_19",
                ],
            },
            "validation_metrics": {
                **val_reg_metrics,
                "validation_engines": int(validation_df["unit"].nunique()),
                "validation_rows": int(len(validation_df)),
                "critical_detection": val_crit_all,
            },
            "official_test_metrics": official_test_summary,
            "baseline_vs_time_aware": {
                "best_baseline_model": str(baseline_best_row["model"]),
                "best_baseline_cv_mae": float(baseline_best_row["cv_MAE"]),
                "best_baseline_val_mae": float(baseline_best_row["validation_MAE"]),
                "best_time_aware_model": str(time_aware_best_row["model"]),
                "best_time_aware_cv_mae": float(time_aware_best_row["cv_MAE"]),
                "best_time_aware_val_mae": float(time_aware_best_row["validation_MAE"]),
                "tuned_selected_cv_mae": tuned_cv_mae,
                "tuned_selected_val_mae": val_reg_metrics["mae"],
            },
            "model_comparison": comparison_df.to_dict(orient="records"),
            "feature_importance_method": importance_method,
            "feature_importance": feature_importances,
            "official_test_predictions": official_test_df.to_dict(orient="records"),
            "artifact_paths": {
                "model": "artifacts/model.pkl",
                "preprocessor": "artifacts/preprocessor.pkl",
                "metadata": "artifacts/model_metadata.json",
            },
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        print(f"\nSaved authoritative model     : {model_path}")
        print(f"Saved authoritative metadata  : {metadata_path}")
        print(f"Saved official test results   : {os.path.join(results_dir, 'official_test_results.csv')}")
        logging.info("Authoritative model training and evaluation completed successfully")

        return best_model, metadata

    except Exception as e:
        logging.error("Error occurred during model training")
        raise CustomException(e, sys)
