"""
pipelines/retrain_pipeline.py
------------------------------
Automated retraining pipeline triggered by:
  • Data drift detected (KS-test p-value < threshold)
  • Real-world accuracy drop below threshold

Flow:
  1. Check drift report  →  any_drift_detected?
  2. Check accuracy      →  below min_accuracy?
  3. If either triggers  →  run data pipeline (re-ingest + re-feature)
  4.                     →  run training pipeline (train + evaluate + promote)
  5. Log trigger reason and new run_id to retrain_history.json

Usage (CLI):
    python -m src.pipelines.retrain_pipeline           # check & retrain if needed
    python -m src.pipelines.retrain_pipeline --force   # retrain unconditionally
    python -m src.pipelines.retrain_pipeline --dry-run # check triggers only, no retrain
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.monitoring.drift import detect_drift, load_current_features
from src.pipelines.data_pipeline import run_pipeline as run_data_pipeline
from src.pipelines.training_pipeline import run_pipeline as run_training_pipeline
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/retrain_pipeline.log")

RETRAIN_HISTORY = Path("artifacts/retrain_history.json")


# ---------------------------------------------------------------------------
# Trigger checks
# ---------------------------------------------------------------------------

def check_drift_trigger(cfg: dict) -> tuple[bool, str]:
    """
    Return (triggered, reason) based on the latest drift report.
    Re-runs drift detection from the live prediction log so we always
    use the freshest data, not a stale report file.
    """
    log_path      = Path(cfg["data"]["predictions_dir"]) / "prediction_log.jsonl"
    baseline_path = Path("artifacts/drift_baseline/stats.json")
    threshold     = cfg["monitoring"]["drift_threshold"]

    current_df = load_current_features(log_path)
    if current_df.empty or len(current_df) < 30:
        logger.info("Not enough prediction data for drift check (< 30 samples).")
        return False, "insufficient_data"

    report = detect_drift(current_df, baseline_path, threshold)

    if report["any_drift_detected"]:
        n_drifted = report["n_drifted"]
        reason = (
            f"Data drift detected in {n_drifted}/{report['n_features_tested']} "
            f"features (threshold={threshold})"
        )
        logger.warning(f"DRIFT TRIGGER: {reason}")
        return True, reason

    return False, "no_drift"


def check_accuracy_trigger(
    cfg: dict, min_accuracy: float = 0.50
) -> tuple[bool, str]:
    """
    Return (triggered, reason) if real-world accuracy is below min_accuracy.
    Reads ground_truth labels from the prediction log.
    """
    log_path = Path(cfg["data"]["predictions_dir"]) / "prediction_log.jsonl"

    if not log_path.exists():
        return False, "no_prediction_log"

    records = []
    with open(log_path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    labelled = [r for r in records if r.get("ground_truth") is not None]
    if len(labelled) < 30:
        logger.info(f"Only {len(labelled)} labelled records — skipping accuracy check.")
        return False, "insufficient_labels"

    correct  = sum(1 for r in labelled if r["prediction"] == r["ground_truth"])
    accuracy = correct / len(labelled)
    logger.info(f"Real-world accuracy: {accuracy:.4f} (min required: {min_accuracy})")

    if accuracy < min_accuracy:
        reason = (
            f"Real-world accuracy {accuracy:.2%} is below minimum {min_accuracy:.0%} "
            f"({correct}/{len(labelled)} correct)"
        )
        logger.warning(f"ACCURACY TRIGGER: {reason}")
        return True, reason

    return False, f"accuracy_ok ({accuracy:.4f})"


# ---------------------------------------------------------------------------
# Retrain history
# ---------------------------------------------------------------------------

def _load_history() -> list[dict]:
    if not RETRAIN_HISTORY.exists():
        return []
    with open(RETRAIN_HISTORY) as fh:
        return json.load(fh)


def _save_history(entry: dict) -> None:
    RETRAIN_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    history = _load_history()
    history.append(entry)
    with open(RETRAIN_HISTORY, "w") as fh:
        json.dump(history, fh, indent=2)
    logger.info(f"Retrain history updated → {RETRAIN_HISTORY}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    force: bool = False,
    dry_run: bool = False,
    min_accuracy: float = 0.50,
    min_f1: float = 0.50,
    skip_data_pipeline: bool = False,
    cfg: dict | None = None,
) -> dict:
    """
    Check triggers and retrain if needed.

    Parameters
    ----------
    force : bool
        Skip trigger checks and retrain unconditionally.
    dry_run : bool
        Evaluate triggers but do NOT retrain. Useful for CI checks.
    min_accuracy : float
        Real-world accuracy below this triggers retraining.
    min_f1 : float
        Minimum validation F1 gate for the new model.
    skip_data_pipeline : bool
        If True, skip re-ingestion and use existing processed data.
    cfg : dict | None
        Project config.

    Returns
    -------
    dict
        { triggered, trigger_reasons, retrained, run_id, stage }
    """
    if cfg is None:
        cfg = load_config()

    logger.info("=" * 60)
    logger.info("RETRAINING PIPELINE — START")
    logger.info("=" * 60)

    result = {
        "evaluated_at":   datetime.now().isoformat(),
        "triggered":      False,
        "trigger_reasons": [],
        "retrained":      False,
        "run_id":         None,
        "stage":          None,
    }

    # ── Step 1: Evaluate triggers ─────────────────────────────────────────────
    if force:
        result["triggered"] = True
        result["trigger_reasons"].append("forced")
        logger.info("Force flag set — skipping trigger checks.")
    else:
        drift_triggered, drift_reason = check_drift_trigger(cfg)
        acc_triggered,   acc_reason   = check_accuracy_trigger(cfg, min_accuracy)

        if drift_triggered:
            result["triggered"] = True
            result["trigger_reasons"].append(f"drift: {drift_reason}")

        if acc_triggered:
            result["triggered"] = True
            result["trigger_reasons"].append(f"accuracy: {acc_reason}")

        if not result["triggered"]:
            logger.info("No triggers fired — retraining not needed.")
            logger.info(f"  Drift  : {drift_reason}")
            logger.info(f"  Accuracy: {acc_reason}")
            return result

    # ── Step 2: Dry-run exits here ────────────────────────────────────────────
    if dry_run:
        logger.info("DRY RUN — triggers evaluated, no retraining performed.")
        logger.info(f"  Triggers: {result['trigger_reasons']}")
        return result

    # ── Step 3: Re-run data pipeline (optional) ───────────────────────────────
    if not skip_data_pipeline:
        logger.info("STAGE: Re-running data pipeline...")
        run_data_pipeline(cfg, skip_ingest=False)
    else:
        logger.info("Skipping data pipeline (--skip-data-pipeline flag set).")

    # ── Step 4: Re-train model ────────────────────────────────────────────────
    logger.info("STAGE: Training new model...")
    train_result = run_training_pipeline(
        min_f1       = min_f1,
        auto_promote = True,   # automatically promote to Production on success
        cfg          = cfg,
    )

    result["retrained"] = True
    result["run_id"]    = train_result["run_id"]
    result["stage"]     = train_result["stage"]

    # ── Step 5: Record history ────────────────────────────────────────────────
    _save_history({
        "retrained_at":    datetime.now().isoformat(),
        "trigger_reasons": result["trigger_reasons"],
        "run_id":          result["run_id"],
        "val_f1":          train_result["val_f1"],
        "val_roc_auc":     train_result["val_roc_auc"],
        "promoted_to":     result["stage"],
    })

    logger.info("=" * 60)
    logger.info("RETRAINING PIPELINE — COMPLETE")
    logger.info(f"  Triggers  : {result['trigger_reasons']}")
    logger.info(f"  Run ID    : {result['run_id']}")
    logger.info(f"  val_f1    : {train_result['val_f1']:.4f}")
    logger.info(f"  Stage     : {result['stage']}")
    logger.info("=" * 60)

    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Automated retraining pipeline.")
    parser.add_argument("--force",               action="store_true",
                        help="Retrain unconditionally (skip trigger checks)")
    parser.add_argument("--dry-run",             action="store_true",
                        help="Evaluate triggers only — do not retrain")
    parser.add_argument("--min-accuracy",        type=float, default=0.50,
                        help="Accuracy threshold that triggers retraining (default: 0.50)")
    parser.add_argument("--min-f1",              type=float, default=0.50,
                        help="Minimum val F1 gate for the new model (default: 0.50)")
    parser.add_argument("--skip-data-pipeline",  action="store_true",
                        help="Skip re-ingestion, use existing processed data")
    parser.add_argument("--config",              type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg    = load_config(args.config)
    result = run_pipeline(
        force               = args.force,
        dry_run             = args.dry_run,
        min_accuracy        = args.min_accuracy,
        min_f1              = args.min_f1,
        skip_data_pipeline  = args.skip_data_pipeline,
        cfg                 = cfg,
    )

    print(f"[retrain] triggered={result['triggered']}  retrained={result['retrained']}")
    if result["retrained"]:
        print(f"[retrain] run_id={result['run_id']}  stage={result['stage']}")
    elif result["trigger_reasons"]:
        print(f"[retrain] reasons={result['trigger_reasons']}")


if __name__ == "__main__":
    main()
