"""
models/evaluate.py
------------------
Standalone evaluation script — loads a registered MLflow model and scores it
against a feature CSV, printing and saving a full classification report.

Used in CI/CD to gate deployment: if val-F1 drops below threshold, the
pipeline fails before the model is promoted to "Production".

Usage (CLI):
    python -m src.models.evaluate --run-id <mlflow_run_id>
    python -m src.models.evaluate --run-id <mlflow_run_id> --split test
    python -m src.models.evaluate --model-uri models:/stock-price-prediction/Production
"""

import argparse
import json
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/evaluate.log")


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def evaluate(
    model_uri: str,
    features_path: str | Path | None = None,
    split: str = "test",
    cfg: dict | None = None,
    min_f1: float | None = None,
) -> dict:
    """
    Load a model from MLflow and evaluate it on a feature CSV.

    Parameters
    ----------
    model_uri : str
        MLflow model URI, e.g. "runs:/<run_id>/model" or
        "models:/stock-price-prediction/Production".
    features_path : str | Path | None
        Path to processed features CSV. Defaults to latest in data/processed/.
    split : str
        Which time-split to evaluate on: "train", "val", or "test".
    cfg : dict | None
        Project config. Loaded from configs/config.yaml if None.
    min_f1 : float | None
        If provided, raises AssertionError when F1 falls below this threshold.
        Used by CI/CD to block bad models.

    Returns
    -------
    dict
        Full metrics dict.
    """
    if cfg is None:
        cfg = load_config()

    data_cfg = cfg["data"]
    feat_cfg = cfg["features"]

    # --- Load data ---
    if features_path is None:
        files = sorted(Path(data_cfg["processed_dir"]).glob("*.csv"))
        if not files:
            raise FileNotFoundError("No processed CSV found. Run data pipeline first.")
        features_path = files[-1]

    df = pd.read_csv(features_path, index_col="Date", parse_dates=True)
    target_col   = feat_cfg["target_column"]
    feature_cols = [c for c in df.columns if c != target_col]

    # Chronological split indices
    n         = len(df)
    train_end = int(n * data_cfg["train_split"])
    val_end   = int(n * (data_cfg["train_split"] + data_cfg["val_split"]))

    split_slices = {
        "train": slice(0, train_end),
        "val":   slice(train_end, val_end),
        "test":  slice(val_end, None),
    }
    if split not in split_slices:
        raise ValueError(f"split must be one of {list(split_slices)}; got '{split}'")

    sl   = split_slices[split]
    X    = df.iloc[sl][feature_cols]
    y    = df.iloc[sl][target_col]
    logger.info(f"Evaluating on '{split}' split: {len(X)} rows")

    # --- Load model ---
    logger.info(f"Loading model from: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    # --- Predict ---
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    # --- Metrics ---
    metrics = {
        "split":     split,
        "n_samples": int(len(y)),
        "accuracy":  float(accuracy_score(y, y_pred)),
        "f1":        float(f1_score(y, y_pred, zero_division=0)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall":    float(recall_score(y, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y, y_prob)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
    }

    # --- Print report ---
    logger.info(f"\n{classification_report(y, y_pred, target_names=['Down','Up'])}")
    logger.info(
        f"[{split}] acc={metrics['accuracy']:.4f}  "
        f"f1={metrics['f1']:.4f}  "
        f"roc_auc={metrics['roc_auc']:.4f}"
    )

    # --- Save report ---
    report_path = Path("artifacts/metrics") / f"eval_report_{split}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    logger.info(f"Evaluation report saved → {report_path}")

    # --- CI/CD gate ---
    if min_f1 is not None and metrics["f1"] < min_f1:
        raise AssertionError(
            f"F1 score {metrics['f1']:.4f} is below required threshold {min_f1}. "
            "Model will NOT be promoted."
        )

    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate a logged MLflow model.")
    parser.add_argument("--run-id",     type=str, help="MLflow run ID")
    parser.add_argument("--model-uri",  type=str, help="Full MLflow model URI (overrides --run-id)")
    parser.add_argument("--features",   type=str, help="Path to processed features CSV")
    parser.add_argument("--split",      type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Which split to evaluate on (default: test)")
    parser.add_argument("--min-f1",     type=float, default=None,
                        help="Fail if F1 falls below this value (CI/CD gate)")
    parser.add_argument("--config",     type=str, default="configs/config.yaml")
    args = parser.parse_args()

    if not args.run_id and not args.model_uri:
        parser.error("Provide either --run-id or --model-uri")

    cfg = load_config(args.config)
    uri = args.model_uri or f"runs:/{args.run_id}/model"

    metrics = evaluate(
        model_uri     = uri,
        features_path = args.features,
        split         = args.split,
        cfg           = cfg,
        min_f1        = args.min_f1,
    )
    print(f"[evaluate] F1={metrics['f1']:.4f}  ROC-AUC={metrics['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
