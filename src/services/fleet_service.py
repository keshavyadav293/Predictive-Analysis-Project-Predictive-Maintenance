import io
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.components.data_ingestion import COLUMNS, load_data
from src.components.feature_engineering import (
    BASE_FEATURE_COLUMNS,
    DEGRADATION_SENSORS,
    LONG_WINDOW,
    SENSOR_METADATA,
    SHORT_WINDOW,
    build_time_aware_features,
)
from src.exception import CustomException
from src.logger import PROJECT_ROOT, logging
from src.pipeline.predict_pipeline import PredictPipeline
from src.utils.maintenance import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
    THRESHOLD_DISCLAIMER,
    classify_maintenance,
    validate_thresholds,
)

ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".txt"}


class FleetMonitoringService:
    """
    Centralized service layer connecting the trained ML pipeline and NASA FD001
    test dataset to the Flask dashboard APIs.

    - Loads and caches model predictions across all recorded cycles of `test_FD001.txt`.
    - Never uses `RUL_FD001.txt` as a prediction input; official ground-truth RUL
      is strictly reserved for offline evaluation in `model_metadata.json`.
    """

    def __init__(self):
        self.pipeline = PredictPipeline()
        self.test_data_path = str(PROJECT_ROOT / "data" / "raw" / "test_FD001.txt")
        self._fleet_history_df: Optional[pd.DataFrame] = None
        self._latest_fleet_df: Optional[pd.DataFrame] = None
        self._loaded_model_mtime: Optional[float] = None

    def _ensure_fleet_loaded(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        model_mtime = (
            os.path.getmtime(self.pipeline.model_path)
            if os.path.exists(self.pipeline.model_path)
            else None
        )

        if (
            self._fleet_history_df is None
            or self._latest_fleet_df is None
            or self._loaded_model_mtime != model_mtime
        ):
            logging.info("Loading NASA FD001 test fleet and computing real model predictions")
            raw_df = load_data(self.test_data_path)
            enriched_df = build_time_aware_features(raw_df)
            enriched_df = enriched_df.sort_values(["unit", "cycle"], kind="mergesort").reset_index(
                drop=True
            )

            preds = self.pipeline.predict(enriched_df)
            enriched_df["predicted_RUL"] = np.round(preds, 2)
            enriched_df["estimated_failure_cycle"] = np.round(
                enriched_df["cycle"] + enriched_df["predicted_RUL"], 1
            )

            latest_df = (
                enriched_df.groupby("unit", as_index=False)
                .tail(1)
                .sort_values("unit", kind="mergesort")
                .reset_index(drop=True)
            )

            self._fleet_history_df = enriched_df
            self._latest_fleet_df = latest_df
            self._loaded_model_mtime = model_mtime

            logging.info(
                f"Cached fleet predictions: {len(latest_df)} engines, {len(enriched_df)} total cycle rows"
            )

        return self._fleet_history_df, self._latest_fleet_df

    def get_health_status(self) -> Dict[str, Any]:
        _, latest_df = self._ensure_fleet_loaded()
        meta = self.pipeline.load_metadata()
        return {
            "status": "ok",
            "model_loaded": True,
            "selected_model": meta.get("selected_model", "Unknown"),
            "feature_set": meta.get("feature_set", "unknown"),
            "num_features": meta.get("num_features", len(BASE_FEATURE_COLUMNS)),
            "fleet_engines": int(len(latest_df)),
        }

    def get_fleet_overview(
        self,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
        search: str = "",
        status_filter: str = "all",
        sort_by: str = "predicted_rul",
        sort_order: str = "asc",
    ) -> Dict[str, Any]:
        crit_th, warn_th = validate_thresholds(critical_threshold, warning_threshold)
        _, latest_df = self._ensure_fleet_loaded()
        meta = self.pipeline.load_metadata()

        engines_all: List[Dict[str, Any]] = []
        for row in latest_df.itertuples(index=False):
            unit_id = int(row.unit)
            latest_cycle = int(row.cycle)
            pred_rul = float(row.predicted_RUL)
            est_failure = round(latest_cycle + pred_rul, 1)
            maint = classify_maintenance(pred_rul, crit_th, warn_th)

            engines_all.append(
                {
                    "unit": unit_id,
                    "latest_cycle": latest_cycle,
                    "predicted_rul": round(pred_rul, 2),
                    "estimated_failure_cycle": est_failure,
                    "status": maint["status"],
                    "status_key": maint["status_key"],
                    "urgency": maint["urgency"],
                    "priority_rank": maint["priority_rank"],
                    "action": maint["action"],
                }
            )

        total_engines = len(engines_all)
        critical_count = sum(1 for e in engines_all if e["status_key"] == "critical")
        warning_count = sum(1 for e in engines_all if e["status_key"] == "warning")
        normal_count = sum(1 for e in engines_all if e["status_key"] == "normal")
        avg_rul = (
            round(float(np.mean([e["predicted_rul"] for e in engines_all])), 2)
            if total_engines
            else 0.0
        )

        sorted_by_rul = sorted(engines_all, key=lambda e: (e["predicted_rul"], e["unit"]))
        earliest_engine = sorted_by_rul[0] if sorted_by_rul else None

        # Predicted RUL distribution histogram bins (20-cycle intervals)
        ruls = [e["predicted_rul"] for e in engines_all]
        max_rul_val = max(ruls) if ruls else 160.0
        upper_edge = int(np.ceil(max(max_rul_val, 140.0) / 20.0) * 20)
        bin_edges = list(range(0, upper_edge + 20, 20))
        counts, _ = np.histogram(ruls, bins=bin_edges)
        distribution = [
            {
                "label": f"{bin_edges[i]}–{bin_edges[i + 1]}",
                "min": bin_edges[i],
                "max": bin_edges[i + 1],
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]

        # Apply search & status filter for table view
        filtered = list(engines_all)
        search_clean = (search or "").strip().lower()
        if search_clean:
            filtered = [
                e
                for e in filtered
                if search_clean in str(e["unit"])
                or search_clean in f"engine {e['unit']}"
                or search_clean in f"eng-{e['unit']:03d}"
                or search_clean in e["status"].lower()
            ]

        status_clean = (status_filter or "all").strip().lower()
        if status_clean in {"critical", "warning", "normal"}:
            filtered = [e for e in filtered if e["status_key"] == status_clean]

        valid_sort_keys = {
            "unit",
            "latest_cycle",
            "predicted_rul",
            "estimated_failure_cycle",
            "priority_rank",
        }
        sort_key = sort_by if sort_by in valid_sort_keys else "predicted_rul"
        reverse = (sort_order or "asc").strip().lower() == "desc"
        filtered.sort(key=lambda e: (e[sort_key], e["unit"]), reverse=reverse)

        return {
            "kpis": {
                "total_engines": total_engines,
                "critical_engines": critical_count,
                "warning_engines": warning_count,
                "normal_engines": normal_count,
                "average_predicted_rul": avg_rul,
                "earliest_maintenance_engine": earliest_engine,
            },
            "status_distribution": {
                "critical": critical_count,
                "warning": warning_count,
                "normal": normal_count,
            },
            "lowest_rul_engines": sorted_by_rul[:12],
            "priority_ranking": sorted_by_rul[:15],
            "rul_distribution": distribution,
            "all_engines_by_id": sorted(engines_all, key=lambda e: e["unit"]),
            "engines": filtered,
            "thresholds": {
                "critical": crit_th,
                "warning": warn_th,
                "disclaimer": THRESHOLD_DISCLAIMER,
            },
            "model_info": {
                "selected_model": meta.get("selected_model", "Trained RUL Model"),
                "feature_set": meta.get("feature_set", "time_aware"),
                "num_features": meta.get("num_features", len(BASE_FEATURE_COLUMNS)),
            },
        }

    def get_engine_list(
        self,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    ) -> List[Dict[str, Any]]:
        crit_th, warn_th = validate_thresholds(critical_threshold, warning_threshold)
        _, latest_df = self._ensure_fleet_loaded()
        items = []
        for row in latest_df.itertuples(index=False):
            maint = classify_maintenance(float(row.predicted_RUL), crit_th, warn_th)
            items.append(
                {
                    "unit": int(row.unit),
                    "latest_cycle": int(row.cycle),
                    "predicted_rul": round(float(row.predicted_RUL), 2),
                    "status": maint["status"],
                    "status_key": maint["status_key"],
                }
            )
        return items

    def get_engine_details(
        self,
        unit_id: int,
        cycle: Optional[int] = None,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    ) -> Dict[str, Any]:
        crit_th, warn_th = validate_thresholds(critical_threshold, warning_threshold)
        history_df, _ = self._ensure_fleet_loaded()

        engine_df = history_df[history_df["unit"] == int(unit_id)].sort_values(
            "cycle", kind="mergesort"
        )
        if engine_df.empty:
            raise LookupError(
                f"Engine unit {unit_id} was not found in the NASA FD001 test dataset (available units: 1–100)."
            )

        min_cycle = int(engine_df["cycle"].min())
        max_cycle = int(engine_df["cycle"].max())
        available_cycles = [int(c) for c in engine_df["cycle"].tolist()]

        if cycle is None:
            selected_cycle = max_cycle
        else:
            selected_cycle = int(cycle)
            if selected_cycle not in available_cycles:
                raise ValueError(
                    f"Cycle {selected_cycle} is not recorded for Engine {unit_id} "
                    f"(recorded range: {min_cycle}–{max_cycle})."
                )

        # Observations strictly up to the selected cycle (also used for historical simulation)
        selected_row = engine_df[engine_df["cycle"] == selected_cycle].iloc[0]
        pred_rul = float(selected_row["predicted_RUL"])
        est_failure = round(selected_cycle + pred_rul, 1)
        maint = classify_maintenance(pred_rul, crit_th, warn_th)

        # Build complete historical series for interactive graphs & client-side simulation playback
        cycles_list = [int(c) for c in engine_df["cycle"].tolist()]
        rul_series = [round(float(v), 2) for v in engine_df["predicted_RUL"].tolist()]

        sensors_payload: Dict[str, Dict[str, Any]] = {}
        available_sensors = []
        for sensor in DEGRADATION_SENSORS + ["sensor_6"]:
            meta = SENSOR_METADATA.get(
                sensor,
                {"name": sensor, "symbol": sensor, "unit": "", "description": sensor},
            )
            available_sensors.append({"id": sensor, **meta})

            raw_vals = [round(float(v), 4) for v in engine_df[sensor].tolist()]
            if sensor in DEGRADATION_SENSORS:
                roll_short = [
                    round(float(v), 4)
                    for v in engine_df[f"{sensor}_roll_mean_{SHORT_WINDOW}"].tolist()
                ]
                roll_long = [
                    round(float(v), 4)
                    for v in engine_df[f"{sensor}_roll_mean_{LONG_WINDOW}"].tolist()
                ]
                roll_std = [
                    round(float(v), 4)
                    for v in engine_df[f"{sensor}_roll_std_{SHORT_WINDOW}"].tolist()
                ]
                trend_vals = [
                    round(float(v), 4)
                    for v in engine_df[
                        f"{sensor}_trend_{SHORT_WINDOW}_{LONG_WINDOW}"
                    ].tolist()
                ]
                delta_base = [
                    round(float(v), 4)
                    for v in engine_df[f"{sensor}_delta_baseline"].tolist()
                ]
            else:
                s = engine_df[sensor]
                r5 = s.rolling(SHORT_WINDOW, min_periods=1).mean()
                r15 = s.rolling(LONG_WINDOW, min_periods=1).mean()
                roll_short = [round(float(v), 4) for v in r5.tolist()]
                roll_long = [round(float(v), 4) for v in r15.tolist()]
                roll_std = [
                    round(float(v), 4)
                    for v in s.rolling(SHORT_WINDOW, min_periods=1).std().fillna(0.0).tolist()
                ]
                trend_vals = [round(float(v), 4) for v in (r5 - r15).tolist()]
                delta_base = [
                    round(float(v), 4)
                    for v in (r5 - s.expanding(min_periods=1).mean()).tolist()
                ]

            sensors_payload[sensor] = {
                "metadata": meta,
                "raw": raw_vals,
                "roll_mean_5": roll_short,
                "roll_mean_15": roll_long,
                "roll_std_5": roll_std,
                "trend_5_15": trend_vals,
                "delta_baseline": delta_base,
            }

        # Key sensor snapshot at selected cycle
        snapshot = {
            "setting_1": round(float(selected_row["setting_1"]), 4),
            "setting_2": round(float(selected_row["setting_2"]), 4),
            "setting_3": round(float(selected_row["setting_3"]), 4),
        }
        for s_col in ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_11", "sensor_12", "sensor_15", "sensor_20"]:
            snapshot[s_col] = round(float(selected_row[s_col]), 4)

        return {
            "engine": {
                "unit": int(unit_id),
                "current_cycle": selected_cycle,
                "min_recorded_cycle": min_cycle,
                "max_recorded_cycle": max_cycle,
                "total_recorded_cycles": len(cycles_list),
                "predicted_rul": round(pred_rul, 2),
                "estimated_failure_cycle": est_failure,
                "status": maint["status"],
                "status_key": maint["status_key"],
                "urgency": maint["urgency"],
                "action": maint["action"],
                "snapshot": snapshot,
            },
            "history": {
                "cycles": cycles_list,
                "predicted_rul": rul_series,
                "sensors": sensors_payload,
            },
            "available_sensors": available_sensors,
            "simulation_notice": (
                "Historical Simulation Mode — replays recorded NASA C-MAPSS FD001 sensor cycles "
                "using strictly causal features (observations <= selected cycle). "
                "This is a historical replay simulation, not live industrial telemetry."
            ),
            "thresholds": {
                "critical": crit_th,
                "warning": warn_th,
                "disclaimer": THRESHOLD_DISCLAIMER,
            },
        }

    def get_maintenance_center(
        self,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    ) -> Dict[str, Any]:
        fleet = self.get_fleet_overview(
            critical_threshold=critical_threshold,
            warning_threshold=warning_threshold,
            sort_by="predicted_rul",
            sort_order="asc",
        )
        queue = fleet["engines"]
        critical_alerts = [e for e in queue if e["status_key"] == "critical"]
        warning_alerts = [e for e in queue if e["status_key"] == "warning"]
        normal_engines = [e for e in queue if e["status_key"] == "normal"]

        return {
            "summary": {
                "total_engines": len(queue),
                "critical_count": len(critical_alerts),
                "warning_count": len(warning_alerts),
                "normal_count": len(normal_engines),
            },
            "critical_alerts": critical_alerts,
            "warning_alerts": warning_alerts,
            "priority_queue": queue,
            "thresholds": fleet["thresholds"],
            "methodology_note": (
                "Predicted RUL values are generated directly by the trained machine learning model. "
                "Maintenance urgency tiers and inspection actions are applied on top of model outputs "
                "using the configurable project demonstration thresholds shown above."
            ),
        }

    def _parse_uploaded_dataframe(
        self, file_bytes: bytes, filename: str
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        ext = os.path.splitext(filename or "")[1].lower()
        if ext not in ALLOWED_UPLOAD_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext or 'none'}'. Please upload a .csv or .txt file."
            )

        if not file_bytes or not file_bytes.strip():
            raise ValueError("Uploaded file is empty.")

        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")

        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            raise ValueError("Uploaded file contains no data rows.")

        first_line = lines[0].strip()
        warnings_list: List[str] = []

        # Detect whether the first row is a header or raw numeric values
        delimiter = "," if "," in first_line else (";" if ";" in first_line else None)
        if delimiter:
            first_tokens = [tok.strip() for tok in first_line.split(delimiter) if tok.strip() != ""]
        else:
            first_tokens = first_line.split()

        def _is_number(tok: str) -> bool:
            try:
                float(tok)
                return True
            except ValueError:
                return False

        all_numeric_first_row = len(first_tokens) > 0 and all(_is_number(t) for t in first_tokens)

        if all_numeric_first_row:
            # Headerless format (expected 26-column NASA C-MAPSS whitespace/CSV format)
            if delimiter:
                df = pd.read_csv(io.StringIO(text), sep=delimiter, header=None)
            else:
                df = pd.read_csv(io.StringIO(text), sep=r"\s+", header=None)
            df = df.dropna(axis=1, how="all")

            if df.shape[1] != len(COLUMNS):
                raise ValueError(
                    f"Headerless file must have exactly {len(COLUMNS)} columns matching the "
                    f"NASA C-MAPSS FD001 schema (unit, cycle, setting_1..3, sensor_1..21), "
                    f"but found {df.shape[1]} columns. Include column headers for custom CSV layouts."
                )
            df.columns = COLUMNS
            detected_format = "Headerless NASA C-MAPSS 26-column format"
        else:
            # Headered CSV or whitespace-delimited TXT
            if delimiter:
                df = pd.read_csv(io.StringIO(text), sep=delimiter)
            else:
                df = pd.read_csv(io.StringIO(text), sep=r"\s+")
            df = df.dropna(axis=1, how="all")
            df.columns = [str(c).strip() for c in df.columns]
            detected_format = f"Headered {'CSV' if delimiter else 'whitespace-delimited TXT'} format"

        if df.empty:
            raise ValueError("No observation rows were found after parsing the file.")

        if "unit" not in df.columns:
            df["unit"] = 1
            warnings_list.append(
                "No 'unit' column found — all rows were assigned to Engine ID 1."
            )

        missing_required = [c for c in BASE_FEATURE_COLUMNS if c not in df.columns]
        if missing_required:
            raise ValueError(
                f"Missing required feature columns ({len(missing_required)}): "
                f"{', '.join(missing_required)}"
            )

        # Validate numeric values across unit, cycle, and all required features
        cols_to_validate = ["unit"] + BASE_FEATURE_COLUMNS
        invalid_numeric_cols = []
        imputed_counts = {}

        for col in cols_to_validate:
            original_na = int(df[col].isna().sum())
            converted = pd.to_numeric(df[col], errors="coerce")
            new_na = int(converted.isna().sum()) - original_na
            if new_na > 0:
                invalid_numeric_cols.append(f"{col} ({new_na} non-numeric)")
            if int(converted.isna().sum()) == len(df):
                raise ValueError(f"Column '{col}' contains no valid numeric values.")
            if int(converted.isna().sum()) > 0:
                imputed_counts[col] = int(converted.isna().sum())
            df[col] = converted

        if invalid_numeric_cols:
            raise ValueError(
                "Non-numeric values found in required columns: "
                + ", ".join(invalid_numeric_cols[:8])
                + ("..." if len(invalid_numeric_cols) > 8 else "")
            )

        if df["unit"].isna().any() or df["cycle"].isna().any():
            raise ValueError("Columns 'unit' and 'cycle' cannot contain missing values.")

        if (df["cycle"] <= 0).any():
            raise ValueError("Operating 'cycle' values must be positive numbers (> 0).")

        if imputed_counts:
            warnings_list.append(
                "Missing numeric readings detected in "
                + ", ".join(f"{k} ({v})" for k, v in list(imputed_counts.items())[:5])
                + " — handled by the trained median imputer."
            )

        # Ensure integer unit/cycle display where applicable
        df["unit"] = df["unit"].astype(int)
        df["cycle"] = df["cycle"].astype(int)

        short_engines = df.groupby("unit").size()
        if int((short_engines < SHORT_WINDOW).sum()) > 0:
            warnings_list.append(
                f"{int((short_engines < SHORT_WINDOW).sum())} engine(s) have fewer than {SHORT_WINDOW} "
                f"recorded cycles; causal rolling features gracefully use available cycles (min_periods=1)."
            )

        validation_report = {
            "valid": True,
            "filename": filename,
            "detected_format": detected_format,
            "rows_parsed": int(len(df)),
            "columns_detected": int(df.shape[1]),
            "engines_detected": int(df["unit"].nunique()),
            "required_features_verified": len(BASE_FEATURE_COLUMNS),
            "warnings": warnings_list,
        }
        return df, validation_report

    def process_uploaded_file(
        self,
        file_bytes: bytes,
        filename: str,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    ) -> Dict[str, Any]:
        crit_th, warn_th = validate_thresholds(critical_threshold, warning_threshold)
        df, validation_report = self._parse_uploaded_dataframe(file_bytes, filename)

        obs_counts = df.groupby("unit").size().to_dict()
        latest_preds_df = self.pipeline.predict_latest_per_engine(df)

        results: List[Dict[str, Any]] = []
        for row in latest_preds_df.itertuples(index=False):
            unit_id = int(row.unit)
            latest_cycle = int(row.cycle)
            pred_rul = round(float(row.predicted_RUL), 2)
            est_failure = round(latest_cycle + pred_rul, 1)
            maint = classify_maintenance(pred_rul, crit_th, warn_th)
            results.append(
                {
                    "unit": unit_id,
                    "observations_count": int(obs_counts.get(unit_id, 1)),
                    "latest_cycle": latest_cycle,
                    "predicted_rul": pred_rul,
                    "estimated_failure_cycle": est_failure,
                    "status": maint["status"],
                    "status_key": maint["status_key"],
                    "urgency": maint["urgency"],
                    "action": maint["action"],
                }
            )

        results.sort(key=lambda r: (r["predicted_rul"], r["unit"]))

        summary = {
            "total_engines": len(results),
            "critical_engines": sum(1 for r in results if r["status_key"] == "critical"),
            "warning_engines": sum(1 for r in results if r["status_key"] == "warning"),
            "normal_engines": sum(1 for r in results if r["status_key"] == "normal"),
            "average_predicted_rul": round(
                float(np.mean([r["predicted_rul"] for r in results])), 2
            )
            if results
            else 0.0,
        }

        return {
            "validation": validation_report,
            "summary": summary,
            "predictions": results,
            "thresholds": {
                "critical": crit_th,
                "warning": warn_th,
                "disclaimer": THRESHOLD_DISCLAIMER,
            },
        }

    def generate_sample_upload_csv(self) -> str:
        """Return a real 6-engine subset from NASA test_FD001.txt as CSV for upload testing."""
        raw_df = load_data(self.test_data_path)
        sample_units = [1, 20, 31, 49, 76, 81]
        subset = raw_df[raw_df["unit"].isin(sample_units)].sort_values(["unit", "cycle"])
        return subset.to_csv(index=False)

    def get_model_performance(self) -> Dict[str, Any]:
        meta = self.pipeline.load_metadata()
        if "official_test_metrics" not in meta:
            raise FileNotFoundError(
                "Authoritative model metadata is missing. Run `python -m src.pipeline.train_pipeline` first."
            )

        # Build residual histogram from real official test predictions
        preds = meta.get("official_test_predictions", [])
        residuals = [float(p["residual"]) for p in preds]
        if residuals:
            min_r = int(np.floor(min(residuals) / 10.0) * 10)
            max_r = int(np.ceil(max(residuals) / 10.0) * 10)
            if max_r <= min_r:
                max_r = min_r + 10
            edges = list(range(min_r, max_r + 10, 10))
            counts, _ = np.histogram(residuals, bins=edges)
            residual_hist = [
                {
                    "label": f"{edges[i]} to {edges[i + 1]}",
                    "min": edges[i],
                    "max": edges[i + 1],
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]
        else:
            residual_hist = []

        return {
            **meta,
            "residual_histogram": residual_hist,
        }


# Singleton service instance shared by Flask routes
fleet_service = FleetMonitoringService()
