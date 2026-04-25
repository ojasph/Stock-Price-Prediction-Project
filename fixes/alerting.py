"""
monitoring/alerting.py
----------------------
Evaluates alert rules against current metrics and logs/prints violations.

In production, Prometheus + Alertmanager handle alerting via the rules file
(docker/alert_rules.yml).  This Python module provides a lightweight
equivalent that works without Docker — useful for local development and CI.

Alert rules (mirror the Prometheus rules in alert_rules.yml):
  1. HighErrorRate     — error_rate > 5%  (based on labelled ground truth)
  2. DataDriftDetected — any feature's KS p-value < drift_threshold
  3. LowAccuracy       — real-world accuracy < 50% (worse than random)

Usage (CLI):
    python -m src.monitoring.alerting
"""

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src.monitoring.drift import detect_drift, load_current_features
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/alerting.log")


@dataclass
class Alert:
    name:        str
    severity:    str          # "critical" | "warning"
    message:     str
    fired_at:    str = field(default_factory=lambda: datetime.now().isoformat())
    labels:      dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Individual alert evaluators
# ---------------------------------------------------------------------------

def check_error_rate(records: list[dict], threshold: float = 0.05) -> Alert | None:
    """
    Alert if the fraction of wrong predictions (ground truth known) > threshold.
    """
    labelled = [r for r in records if r.get("ground_truth") is not None]
    if not labelled:
        return None

    errors = sum(1 for r in labelled if r["prediction"] != r["ground_truth"])
    error_rate = errors / len(labelled)

    if error_rate > threshold:
        return Alert(
            name     = "HighErrorRate",
            severity = "critical",
            message  = (
                f"Error rate {error_rate:.2%} exceeds threshold {threshold:.0%}. "
                f"({errors}/{len(labelled)} predictions wrong)"
            ),
        )
    return None


def check_drift(
    records: list[dict],
    baseline_path: Path,
    drift_threshold: float,
) -> Alert | None:
    """
    Alert if any feature's KS-test detects distributional drift.
    """
    import pandas as pd

    rows = [r["features"] for r in records if "features" in r]
    if not rows:
        return None

    current_df = pd.DataFrame(rows)
    if len(current_df) < 30:
        return None

    report = detect_drift(current_df, baseline_path, drift_threshold)

    if report["any_drift_detected"]:
        drifted = [f for f, v in report["features"].items() if v["drift_detected"]]
        return Alert(
            name     = "DataDriftDetected",
            severity = "warning",
            message  = (
                f"Data drift detected in {len(drifted)} feature(s): "
                f"{', '.join(drifted[:5])}{'...' if len(drifted) > 5 else ''}."
            ),
            labels   = {"drifted_features": drifted},
        )
    return None


def check_accuracy(records: list[dict], min_accuracy: float = 0.50) -> Alert | None:
    """
    Alert if real-world accuracy falls below min_accuracy.
    """
    labelled = [r for r in records if r.get("ground_truth") is not None]
    if not labelled:
        return None

    correct  = sum(1 for r in labelled if r["prediction"] == r["ground_truth"])
    accuracy = correct / len(labelled)

    if accuracy < min_accuracy:
        return Alert(
            name     = "LowModelAccuracy",
            severity = "critical",
            message  = (
                f"Real-world accuracy {accuracy:.2%} is below minimum {min_accuracy:.0%}. "
                "Model may need retraining."
            ),
        )
    return None


# ---------------------------------------------------------------------------
# Main evaluation function
# ---------------------------------------------------------------------------

def evaluate_alerts(cfg: dict | None = None) -> list[Alert]:
    """
    Run all alert checks and return a list of firing Alerts.
    Logs each firing alert and saves an alert_report.json.
    """
    if cfg is None:
        cfg = load_config()

    log_path      = Path(cfg["data"]["predictions_dir"]) / "prediction_log.jsonl"
    baseline_path = Path("artifacts/drift_baseline/stats.json")
    error_thresh  = cfg["monitoring"]["alert_error_rate_threshold"]
    drift_thresh  = cfg["monitoring"]["drift_threshold"]

    # Load prediction log
    records: list[dict] = []
    if log_path.exists():
        with open(log_path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    firing: list[Alert] = []

    # Evaluate all rules
    for check_fn, kwargs in [
        (check_error_rate, {"records": records, "threshold": error_thresh}),
        (check_drift,      {"records": records, "baseline_path": baseline_path,
                            "drift_threshold": drift_thresh}),
        (check_accuracy,   {"records": records}),
    ]:
        try:
            alert = check_fn(**kwargs)
            if alert:
                firing.append(alert)
                logger.warning(f"🔴 ALERT [{alert.severity.upper()}] {alert.name}: {alert.message}")
        except Exception as exc:
            logger.error(f"Alert check {check_fn.__name__} failed: {exc}")

    if not firing:
        logger.info("✅ All alert checks passed — no alerts firing.")

    # Save report
    report_path = Path("artifacts/alert_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(
            {
                "evaluated_at":  datetime.now().isoformat(),
                "n_records":     len(records),
                "alerts_firing": [
                    {"name": a.name, "severity": a.severity, "message": a.message}
                    for a in firing
                ],
            },
            fh, indent=2,
        )

    return firing


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    cfg    = load_config()
    alerts = evaluate_alerts(cfg)

    if alerts:
        print(f"\n{'='*50}")
        print(f"  {len(alerts)} ALERT(S) FIRING")
        print(f"{'='*50}")
        for a in alerts:
            print(f"  [{a.severity.upper()}] {a.name}: {a.message}")
    else:
        print("All clear — no alerts firing.")


if __name__ == "__main__":
    main()
