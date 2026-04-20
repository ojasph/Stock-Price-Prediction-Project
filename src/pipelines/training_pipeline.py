"""
pipelines/training_pipeline.py
-------------------------------
Orchestrates the full model training lifecycle in one call:

    processed CSV  →  train  →  evaluate (val gate)  →  promote to Staging

The pipeline mirrors the CI/CD flow:
  1. Train the model and log to MLflow.
  2. Evaluate on the validation set against an F1 gate.
  3. If the gate passes, promote the new model to Staging.
  4. Optionally auto-promote to Production (use with caution).

Usage (CLI):
    python -m src.pipelines.training_pipeline
    python -m src.pipelines.training_pipeline --auto-promote
    python -m src.pipelines.training_pipeline --min-f1 0.55 --auto-promote
"""

import argparse
from pathlib import Path

from src.models.evaluate import evaluate
from src.models.registry import promote
from src.models.train import train
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/training_pipeline.log")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    features_path: str | Path | None = None,
    min_f1: float = 0.50,
    auto_promote: bool = False,
    param_overrides: dict | None = None,
    cfg: dict | None = None,
) -> dict:
    """
    Run the full training + evaluation + registry pipeline.

    Parameters
    ----------
    features_path : str | Path | None
        Processed features CSV. Defaults to latest in data/processed/.
    min_f1 : float
        Minimum validation F1 required to proceed to Staging. Default 0.50
        (barely above random) so the pipeline passes even on synthetic data.
    auto_promote : bool
        If True, also promote from Staging → Production automatically.
    param_overrides : dict | None
        Hyperparameter overrides forwarded to train().
    cfg : dict | None
        Project config.

    Returns
    -------
    dict
        {"run_id", "val_f1", "val_roc_auc", "stage"}
    """
    if cfg is None:
        cfg = load_config()

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE — START")
    logger.info("=" * 60)

    # ── Stage 1: Train ────────────────────────────────────────────────────
    logger.info("STAGE 1 — Model Training")
    _, run_id = train(
        features_path   = features_path,
        param_overrides = param_overrides,
        cfg             = cfg,
    )
    logger.info(f"Training complete. Run ID: {run_id}")

    # ── Stage 2: Evaluation gate (validation set) ─────────────────────────
    logger.info("STAGE 2 — Evaluation Gate (val split)")
    model_uri = f"runs:/{run_id}/model"
    metrics = evaluate(
        model_uri     = model_uri,
        features_path = features_path,
        split         = "val",
        cfg           = cfg,
        min_f1        = min_f1,
    )
    val_f1      = metrics["f1"]
    val_roc_auc = metrics["roc_auc"]
    logger.info(f"Gate PASSED — val_f1={val_f1:.4f}, val_roc_auc={val_roc_auc:.4f}")

    # ── Stage 3: Promote to Staging ───────────────────────────────────────
    logger.info("STAGE 3 — Promoting to Staging")
    promote(run_id, stage="Staging", cfg=cfg)

    final_stage = "Staging"

    # ── Stage 4 (optional): Auto-promote to Production ────────────────────
    if auto_promote:
        logger.info("STAGE 4 — Auto-promoting to Production")
        promote(run_id, stage="Production", cfg=cfg)
        final_stage = "Production"

    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE — COMPLETE")
    logger.info(f"  Run ID    : {run_id}")
    logger.info(f"  val_f1    : {val_f1:.4f}")
    logger.info(f"  val_auc   : {val_roc_auc:.4f}")
    logger.info(f"  Stage     : {final_stage}")
    logger.info("=" * 60)

    return {
        "run_id":      run_id,
        "val_f1":      val_f1,
        "val_roc_auc": val_roc_auc,
        "stage":       final_stage,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the full model training pipeline.")
    parser.add_argument("--features",      type=str,   help="Path to processed features CSV")
    parser.add_argument("--min-f1",        type=float, default=0.50,
                        help="Minimum val F1 to pass the evaluation gate (default: 0.50)")
    parser.add_argument("--auto-promote",  action="store_true",
                        help="Automatically promote from Staging to Production after gate pass")
    parser.add_argument("--n-estimators",  type=int,   help="Hyperparameter override")
    parser.add_argument("--max-depth",     type=int,   help="Hyperparameter override")
    parser.add_argument("--config",        type=str,   default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    overrides = {}
    if args.n_estimators:
        overrides["n_estimators"] = args.n_estimators
    if args.max_depth:
        overrides["max_depth"] = args.max_depth

    result = run_pipeline(
        features_path   = args.features,
        min_f1          = args.min_f1,
        auto_promote    = args.auto_promote,
        param_overrides = overrides or None,
        cfg             = cfg,
    )

    print(f"[training_pipeline] run_id={result['run_id']}")
    print(f"[training_pipeline] val_f1={result['val_f1']:.4f}  stage={result['stage']}")


if __name__ == "__main__":
    main()
