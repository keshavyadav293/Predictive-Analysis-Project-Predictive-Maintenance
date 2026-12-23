import sys
from typing import Dict, List

import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging

# Original 19 non-constant / baseline features used in Units 3-5
BASE_FEATURE_COLUMNS: List[str] = [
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
    "sensor_21",
]

# 14 informative degradation sensors in NASA C-MAPSS FD001
DEGRADATION_SENSORS: List[str] = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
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
    "sensor_21",
]

SHORT_WINDOW = 5
LONG_WINDOW = 15

# Physical sensor descriptions for NASA C-MAPSS turbofan engine simulation
SENSOR_METADATA: Dict[str, Dict[str, str]] = {
    "sensor_2": {
        "name": "LPC Outlet Temperature",
        "symbol": "T24",
        "unit": "°R",
        "description": "Total temperature at Low-Pressure Compressor (LPC) outlet",
    },
    "sensor_3": {
        "name": "HPC Outlet Temperature",
        "symbol": "T30",
        "unit": "°R",
        "description": "Total temperature at High-Pressure Compressor (HPC) outlet",
    },
    "sensor_4": {
        "name": "LPT Outlet Temperature",
        "symbol": "T50",
        "unit": "°R",
        "description": "Total temperature at Low-Pressure Turbine (LPT) outlet",
    },
    "sensor_6": {
        "name": "Bypass-Duct Pressure",
        "symbol": "P15",
        "unit": "psia",
        "description": "Total pressure in bypass-duct",
    },
    "sensor_7": {
        "name": "HPC Outlet Total Pressure",
        "symbol": "P30",
        "unit": "psia",
        "description": "Total pressure at High-Pressure Compressor (HPC) outlet",
    },
    "sensor_8": {
        "name": "Physical Fan Speed",
        "symbol": "Nf",
        "unit": "rpm",
        "description": "Physical fan rotational speed",
    },
    "sensor_9": {
        "name": "Physical Core Speed",
        "symbol": "Nc",
        "unit": "rpm",
        "description": "Physical core rotational speed",
    },
    "sensor_11": {
        "name": "HPC Outlet Static Pressure",
        "symbol": "Ps30",
        "unit": "psia",
        "description": "Static pressure at High-Pressure Compressor (HPC) outlet",
    },
    "sensor_12": {
        "name": "Fuel Flow Ratio",
        "symbol": "phi",
        "unit": "pps/psi",
        "description": "Ratio of fuel flow to Ps30",
    },
    "sensor_13": {
        "name": "Corrected Fan Speed",
        "symbol": "NRf",
        "unit": "rpm",
        "description": "Corrected fan rotational speed",
    },
    "sensor_14": {
        "name": "Corrected Core Speed",
        "symbol": "NRc",
        "unit": "rpm",
        "description": "Corrected core rotational speed",
    },
    "sensor_15": {
        "name": "Bypass Ratio",
        "symbol": "BPR",
        "unit": "ratio",
        "description": "Bypass air flow ratio",
    },
    "sensor_17": {
        "name": "Bleed Enthalpy",
        "symbol": "htBleed",
        "unit": "index",
        "description": "Bleed air enthalpy level",
    },
    "sensor_20": {
        "name": "HPT Coolant Bleed",
        "symbol": "W31",
        "unit": "lbm/s",
        "description": "High-Pressure Turbine coolant bleed flow",
    },
    "sensor_21": {
        "name": "LPT Coolant Bleed",
        "symbol": "W32",
        "unit": "lbm/s",
        "description": "Low-Pressure Turbine coolant bleed flow",
    },
}


def get_time_aware_feature_columns() -> List[str]:
    """Return the deterministic list of base + time-aware engineered feature names."""
    engineered: List[str] = list(BASE_FEATURE_COLUMNS)
    for sensor in DEGRADATION_SENSORS:
        engineered.extend(
            [
                f"{sensor}_roll_mean_{SHORT_WINDOW}",
                f"{sensor}_roll_mean_{LONG_WINDOW}",
                f"{sensor}_roll_std_{SHORT_WINDOW}",
                f"{sensor}_roll_std_{LONG_WINDOW}",
                f"{sensor}_diff_1",
                f"{sensor}_trend_{SHORT_WINDOW}_{LONG_WINDOW}",
                f"{sensor}_delta_baseline",
            ]
        )
    return engineered


TIME_AWARE_FEATURE_COLUMNS: List[str] = get_time_aware_feature_columns()


def build_time_aware_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate strictly causal, engine-isolated temporal features for each observation.

    All rolling means, rolling standard deviations, consecutive differences,
    recent degradation trends, and baseline shifts are computed independently
    per engine (`unit`) using ONLY observations available at or before the
    current operating cycle (`cycle`), preventing any future or cross-engine
    data leakage.
    """
    try:
        if df.empty:
            raise ValueError("Cannot compute time-aware features on an empty DataFrame.")

        work = df.copy()
        work["_orig_order"] = np.arange(len(work))

        if "unit" not in work.columns:
            work["unit"] = 1

        if "cycle" not in work.columns:
            raise ValueError("Input DataFrame must contain a 'cycle' column.")

        # Sort chronologically per engine before computing causal temporal features
        work = work.sort_values(["unit", "cycle"], kind="mergesort").reset_index(drop=True)

        grouped = work.groupby("unit", sort=False)
        new_cols = {}

        for sensor in DEGRADATION_SENSORS:
            if sensor not in work.columns:
                raise ValueError(f"Missing required sensor column: {sensor}")

            series_grp = grouped[sensor]

            roll_mean_short = series_grp.transform(
                lambda s: s.rolling(window=SHORT_WINDOW, min_periods=1).mean()
            )
            roll_mean_long = series_grp.transform(
                lambda s: s.rolling(window=LONG_WINDOW, min_periods=1).mean()
            )
            roll_std_short = series_grp.transform(
                lambda s: s.rolling(window=SHORT_WINDOW, min_periods=1).std()
            ).fillna(0.0)
            roll_std_long = series_grp.transform(
                lambda s: s.rolling(window=LONG_WINDOW, min_periods=1).std()
            ).fillna(0.0)
            diff_1 = series_grp.diff(1).fillna(0.0)

            # Recent degradation trend: short-term average minus medium-term average
            trend_short_long = roll_mean_short - roll_mean_long

            # Shift relative to engine's own causal expanding average so far
            expanding_mean = series_grp.transform(
                lambda s: s.expanding(min_periods=1).mean()
            )
            delta_baseline = roll_mean_short - expanding_mean

            new_cols[f"{sensor}_roll_mean_{SHORT_WINDOW}"] = roll_mean_short
            new_cols[f"{sensor}_roll_mean_{LONG_WINDOW}"] = roll_mean_long
            new_cols[f"{sensor}_roll_std_{SHORT_WINDOW}"] = roll_std_short
            new_cols[f"{sensor}_roll_std_{LONG_WINDOW}"] = roll_std_long
            new_cols[f"{sensor}_diff_1"] = diff_1
            new_cols[f"{sensor}_trend_{SHORT_WINDOW}_{LONG_WINDOW}"] = trend_short_long
            new_cols[f"{sensor}_delta_baseline"] = delta_baseline

        engineered_df = pd.DataFrame(new_cols, index=work.index)
        result = pd.concat([work, engineered_df], axis=1)

        # Restore original row ordering
        result = result.sort_values("_orig_order", kind="mergesort").drop(columns=["_orig_order"])
        result.index = df.index

        return result

    except Exception as e:
        logging.error("Error occurred during time-aware feature engineering")
        raise CustomException(e, sys)
