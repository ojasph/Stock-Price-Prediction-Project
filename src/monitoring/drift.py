"""
monitoring/drift.py
-------------------
Standalone drift detection module.

Compares the current feature distribution (from the prediction log) against
the baseline statistics saved during feature engineering (Part B).

Used by:
  • metrics.py  — called every scrape interval for Prometheus gauges
  • retrain_pipeline.py (Part E) — to trigger automated retraining

Drift test: two-sample Kolmogorov-Smirnov test.
  H0: both samples come from the same distribution.
  Reject H0 (drift detected) when p_value < drift_threshold.

Usage (CLI):
    python -m src.monitoring.drift
    python -m src.monitoring.drift --report artifacts/drift_report.json
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/drift.log")


# ---------------------------------------------------------------------------
# Core drift detection
# ---------------------------------------------------------------------------

def detect_drift(
    current_df: pd.DataFrame,
    baseline_path: Path | str = "artifacts/drift_baseline/stats.json",
    drift_threshold: float = 0.05,
    min_samples: int = 30,
) -> dict[str, Any]:
    """
    Run KS-test for every feature that exists in both the current data
    and the baseline.

    Parameters
    ----------
    current_df : pd.DataFrame
        Feature values from recent predictions (each row = one prediction).
    baseline_path : Path | str
        Path to the drift baseline JSON produced by build_features.py.
    drift_threshold : float
        p-value below which drift is declared (default 0.05).
    min_samples : int
        Minimum rows required before running the test.

    Returns
    -------
    dict with keys:
        computed_at, n_samples, drift_threshold,
        any_drift_detected (bool),
        features: { feature_name: { ks_stat, p_value, drift_detected, ... } }
    """
    baseline_path = Path(baseline_path)
    if not baseline_path.exists():
        raise FileNotFoundError(
            f"Baseline not found at {baseline_path}. "
            "Run the data pipeline first."
        )

    with open(baseline_path) as fh:
        baseline = json.load(fh)

    n_samples = len(current_df)
    if n_samples < min_samples:
        logger.warning(
            f"Only {n_samples} samples available — "
            f"need at least {min_samples} for reliable drift detection."
        )

    feature_results: dict[str, dict] = {}
    any_drift = False

    np.random.seed(42)

    for feature, stats in baseline["features"].items():
        if feature not in current_df.columns:
            continue

        current_vals = current_df[feature].dropna().values
        if len(current_vals) < min_samples:
            continue

        # Approximate baseline distribution via normal sampling
        baseline_sample = np.random.normal(
            loc   = stats["mean"],
            scale = max(stats["std"], 1e-9),
            size  = 2000,
        )

        ks_stat, p_value = scipy_stats.ks_2samp(current_vals, baseline_sample)
        drift_detected   = bool(p_value < drift_threshold)

        if drift_detected:
            any_drift = True
            logger.warning(
                f"DRIFT — {feature}: KS={ks_stat:.4f}, p={p_value:.6f}"
            )

        feature_results[feature] = {
            "ks_stat":        float(ks_stat),
            "p_value":        float(p_value),
            "drift_detected": drift_detected,
            "current_mean":   float(current_vals.mean()),
            "current_std":    float(current_vals.std()),
            "baseline_mean":  stats["mean"],
            "baseline_std":   stats["std"],
            "n_current":      int(len(current_vals)),
        }

    report = {
        "computed_at":       datetime.now().isoformat(),
        "n_samples":         n_samples,
        "drift_threshold":   drift_threshold,
        "any_drift_detected": any_drift,
        "n_features_tested": len(feature_results),
        "n_drifted":         sum(1 for v in feature_results.values() if v["drift_detected"]),
        "features":          feature_results,
    }

    status = "DRIFT DETECTED" if any_drift else "No drift"
    logger.info(
        f"[drift] {status} | "
        f"{report['n_drifted']}/{report['n_features_tested']} features drifted"
    )

    return report


# ---------------------------------------------------------------------------
# Load current data from prediction log
# ---------------------------------------------------------------------------

def load_current_features(log_path: Path | str) -> pd.DataFrame:
    """
    Read feature vectors from the JSONL prediction log.

    Parameters
    ----------
    log_path : Path | str
        Path to prediction_log.jsonl (written by the API).

    Returns
    -------
    pd.DataFrame
        One row per logged prediction, columns = feature names.
    """
    log_path = Path(log_path)
    if not log_path.exists():
        logger.warning(f"Prediction log not found: {log_path}")
        return pd.DataFrame()

    rows = []
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if "features" in record:
                    rows.append(record["features"])
            except json.JSONDecodeError:
                continue

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run drift detection against the prediction log.")
    parser.add_argument("--baseline", type=str, default="artifacts/drift_baseline/stats.json")
    parser.add_argument("--log",      type=str, default="data/predictions/prediction_log.jsonl")
    parser.add_argument("--report",   type=str, default="artifacts/drift_report.json")
    parser.add_argument("--config",   type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg             = load_config(args.config)
    drift_threshold = cfg["monitoring"]["drift_threshold"]

    current_df = load_current_features(args.log)

    if current_df.empty:
        print("[drift] No prediction data found. Send some requests to the API first.")
        return

    report = detect_drift(
        current_df      = current_df,
        baseline_path   = args.baseline,
        drift_threshold = drift_threshold,
    )

    # Save report
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2)

    print(f"[drift] any_drift={report['any_drift_detected']} | "
          f"{report['n_drifted']}/{report['n_features_tested']} features | "
          f"report → {report_path}")


if __name__ == "__main__":
    main()
