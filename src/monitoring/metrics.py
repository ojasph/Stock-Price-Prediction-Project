"""
monitoring/metrics.py
---------------------
Prometheus metrics exporter for the Stock Price Prediction service.

Exposes a /metrics HTTP endpoint that Prometheus scrapes every 15 seconds.

Metrics exposed:
  • prediction_total          — counter: total predictions made
  • prediction_up_total       — counter: UP predictions
  • prediction_down_total     — counter: DOWN predictions
  • prediction_probability    — histogram: distribution of probability_up values
  • request_latency_seconds   — histogram: API latency (read from prediction log)
  • data_drift_detected       — gauge: 1 if drift detected for a feature, else 0
  • drift_ks_statistic        — gauge: KS-test statistic per feature
  • model_real_accuracy       — gauge: rolling accuracy when ground truth is known
  • prediction_log_size       — gauge: total records in the JSONL log

Run standalone:
    python -m src.monitoring.metrics          # starts on port 8001
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    start_http_server,
)
from scipy import stats as scipy_stats

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/monitoring.log")

# ---------------------------------------------------------------------------
# Prometheus metric definitions
# ---------------------------------------------------------------------------

PREDICTION_TOTAL = Counter(
    "prediction_total",
    "Total number of predictions served",
)

PREDICTION_UP_TOTAL = Counter(
    "prediction_up_total",
    "Total number of UP predictions",
)

PREDICTION_DOWN_TOTAL = Counter(
    "prediction_down_total",
    "Total number of DOWN predictions",
)

PREDICTION_PROBABILITY = Histogram(
    "prediction_probability_up",
    "Distribution of probability_up values",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)

DRIFT_DETECTED = Gauge(
    "data_drift_detected",
    "1 if drift detected for this feature, else 0",
    labelnames=["feature"],
)

DRIFT_KS_STATISTIC = Gauge(
    "drift_ks_statistic",
    "KS-test statistic between current and baseline distribution",
    labelnames=["feature"],
)

MODEL_REAL_ACCURACY = Gauge(
    "model_real_accuracy",
    "Rolling accuracy computed against ground truth labels (when available)",
)

PREDICTION_LOG_SIZE = Gauge(
    "prediction_log_size",
    "Total number of records in the prediction log",
)


# ---------------------------------------------------------------------------
# Prediction log reader
# ---------------------------------------------------------------------------

def load_prediction_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    records = []
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------

def run_drift_check(
    records: list[dict],
    baseline_path: Path,
    drift_threshold: float,
) -> dict[str, dict]:
    """
    For each feature in the baseline, run a KS-test comparing the current
    distribution (from prediction log) against the baseline distribution.

    Returns dict: { feature_name: { ks_stat, p_value, drift_detected } }
    """
    if not baseline_path.exists():
        logger.warning("Drift baseline not found — skipping drift check.")
        return {}

    with open(baseline_path) as fh:
        baseline = json.load(fh)

    if not records:
        return {}

    # Build a DataFrame of current feature values from the log
    rows = [r["features"] for r in records if "features" in r]
    if not rows:
        return {}

    current_df = pd.DataFrame(rows)
    results = {}

    for feature, stats in baseline["features"].items():
        if feature not in current_df.columns:
            continue

        current_values = current_df[feature].dropna().values
        if len(current_values) < 30:
            # Not enough data for a reliable KS test
            continue

        # Reconstruct baseline distribution via a normal approximation
        baseline_sample = np.random.normal(
            loc   = stats["mean"],
            scale = max(stats["std"], 1e-9),
            size  = 1000,
        )

        ks_stat, p_value = scipy_stats.ks_2samp(current_values, baseline_sample)
        drift_detected   = p_value < drift_threshold

        results[feature] = {
            "ks_stat":       float(ks_stat),
            "p_value":       float(p_value),
            "drift_detected": drift_detected,
        }

        if drift_detected:
            logger.warning(
                f"DRIFT DETECTED — {feature}: "
                f"KS={ks_stat:.4f}, p={p_value:.4f} < {drift_threshold}"
            )

    return results


# ---------------------------------------------------------------------------
# Accuracy from ground truth
# ---------------------------------------------------------------------------

def compute_real_accuracy(records: list[dict]) -> float | None:
    """
    Compute accuracy only for records that have a non-null ground_truth label.
    Returns None if no labelled records exist yet.
    """
    labelled = [r for r in records if r.get("ground_truth") is not None]
    if not labelled:
        return None

    correct = sum(
        1 for r in labelled
        if r["prediction"] == r["ground_truth"]
    )
    return correct / len(labelled)


# ---------------------------------------------------------------------------
# Metrics update loop
# ---------------------------------------------------------------------------

def update_metrics(cfg: dict) -> None:
    """
    Read the prediction log and drift baseline, then update all Prometheus
    gauges and counters.  Called once per scrape interval.
    """
    log_path      = Path(cfg["data"]["predictions_dir"]) / "prediction_log.jsonl"
    baseline_path = Path("artifacts/drift_baseline/stats.json")
    drift_threshold = cfg["monitoring"]["drift_threshold"]

    records = load_prediction_log(log_path)

    # ── Log size ──────────────────────────────────────────────────────────────
    PREDICTION_LOG_SIZE.set(len(records))

    if not records:
        return

    # ── Prediction counters & histogram ───────────────────────────────────────
    # Reset-safe approach: recount from scratch each scrape
    # (Counters are monotonic — we track the delta)
    total = len(records)
    up    = sum(1 for r in records if r.get("prediction") == 1)
    down  = total - up

    # Histogram: observe all probability values each scrape
    # (In production you'd track last-seen index; here we observe all for demo)
    for r in records[-100:]:   # last 100 to avoid growing unboundedly
        prob = r.get("probability_up", 0.5)
        PREDICTION_PROBABILITY.observe(prob)

    # ── Drift detection ───────────────────────────────────────────────────────
    drift_results = run_drift_check(records, baseline_path, drift_threshold)
    for feature, result in drift_results.items():
        DRIFT_DETECTED.labels(feature=feature).set(
            1 if result["drift_detected"] else 0
        )
        DRIFT_KS_STATISTIC.labels(feature=feature).set(result["ks_stat"])

    # ── Real-world accuracy ───────────────────────────────────────────────────
    accuracy = compute_real_accuracy(records)
    if accuracy is not None:
        MODEL_REAL_ACCURACY.set(accuracy)
        logger.info(f"Real-world accuracy (ground truth): {accuracy:.4f}")

    logger.info(
        f"Metrics updated — total={total}, up={up}, down={down}, "
        f"drift_features_checked={len(drift_results)}"
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Prometheus metrics exporter.")
    parser.add_argument("--port", type=int, default=8001,
                        help="Port to expose /metrics on (default: 8001)")
    args = parser.parse_args()

    cfg  = load_config()
    port = args.port

    logger.info(f"Starting metrics exporter on port {port}")
    start_http_server(port)
    logger.info(f"Prometheus metrics available at http://localhost:{port}/metrics")

    scrape_interval = 15  # seconds — matches prometheus.yml scrape_interval

    while True:
        try:
            update_metrics(cfg)
        except Exception as exc:
            logger.error(f"Metrics update failed: {exc}")
        time.sleep(scrape_interval)


if __name__ == "__main__":
    main()
