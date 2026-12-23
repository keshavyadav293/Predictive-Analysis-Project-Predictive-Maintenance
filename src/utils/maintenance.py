from typing import Any, Dict, Tuple

import numpy as np

DEFAULT_CRITICAL_THRESHOLD = 30.0
DEFAULT_WARNING_THRESHOLD = 60.0

THRESHOLD_DISCLAIMER = (
    "Maintenance categories use configurable project-defined demonstration thresholds "
    "(Critical <= critical_threshold cycles, Warning <= warning_threshold cycles, "
    "Normal > warning_threshold cycles) and are not certified industrial safety limits."
)


def validate_thresholds(
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
) -> Tuple[float, float]:
    """Validate and sanitize configurable demonstration thresholds."""
    try:
        crit = float(critical_threshold)
        warn = float(warning_threshold)
    except (TypeError, ValueError) as exc:
        raise ValueError("Thresholds must be valid numeric values.") from exc

    if crit < 1 or crit > 200:
        raise ValueError("Critical threshold must be between 1 and 200 cycles.")
    if warn <= crit or warn > 300:
        raise ValueError(
            "Warning threshold must be greater than the critical threshold and at most 300 cycles."
        )
    return crit, warn


def classify_maintenance(
    predicted_rul: float,
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
) -> Dict[str, Any]:
    """
    Classify predicted RUL into maintenance status, urgency, and suggested action.

    Clearly separates ML model output (predicted_rul) from threshold-based
    maintenance rules.
    """
    rul = max(0.0, float(predicted_rul))

    if rul <= critical_threshold:
        return {
            "status": "Critical",
            "status_key": "critical",
            "urgency": "Immediate Action Required",
            "priority_rank": 1,
            "action": (
                "Schedule immediate borescope inspection and ground engine for priority "
                "overhaul; prepare replacement module before next dispatch."
            ),
        }

    if rul <= warning_threshold:
        return {
            "status": "Warning",
            "status_key": "warning",
            "urgency": "Plan Maintenance Soon",
            "priority_rank": 2,
            "action": (
                "Schedule preventive maintenance at next planned shop visit and increase "
                "sensor trend inspection frequency."
            ),
        }

    return {
        "status": "Normal",
        "status_key": "normal",
        "urgency": "Normal Monitoring",
        "priority_rank": 3,
        "action": (
            "Continue standard operational monitoring across upcoming cycles; no immediate "
            "maintenance intervention required."
        ),
    }


def evaluate_critical_detection(
    actual_rul: np.ndarray,
    predicted_rul: np.ndarray,
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
) -> Dict[str, Any]:
    """
    Evaluate critical maintenance alert detection performance (RUL <= critical_threshold)
    and 3-tier maintenance category agreement.
    """
    actual = np.asarray(actual_rul, dtype=float)
    predicted = np.maximum(0.0, np.asarray(predicted_rul, dtype=float))

    actual_crit = actual <= critical_threshold
    pred_crit = predicted <= critical_threshold

    tp = int(np.sum(actual_crit & pred_crit))
    fp = int(np.sum((~actual_crit) & pred_crit))
    fn = int(np.sum(actual_crit & (~pred_crit)))
    tn = int(np.sum((~actual_crit) & (~pred_crit)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    def _tier(arr: np.ndarray) -> np.ndarray:
        return np.where(
            arr <= critical_threshold,
            0,
            np.where(arr <= warning_threshold, 1, 2),
        )

    tier_accuracy = float(np.mean(_tier(actual) == _tier(predicted)))

    return {
        "critical_threshold_cycles": float(critical_threshold),
        "warning_threshold_cycles": float(warning_threshold),
        "total_evaluated": int(len(actual)),
        "actual_critical_count": int(np.sum(actual_crit)),
        "predicted_critical_count": int(np.sum(pred_crit)),
        "true_positives": tp,
        "false_positives": fp,
        "missed_critical_engines": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "tier_accuracy": round(tier_accuracy, 4),
    }
