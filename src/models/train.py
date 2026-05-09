"""
models/train.py
---------------
Trains a classifier on the processed feature matrix and logs everything
to MLflow (parameters, metrics, model artifact, confusion matrix).

What gets logged to MLflow:
  • All hyperparameters from config.yaml
  • Train / val metrics: accuracy, F1, precision, recall, ROC-AUC
  • Confusion matrix as a JSON artifact
  • Feature importances as a CSV artifact
  • The fitted model itself (sklearn flavour)
  • Git commit hash (reproducibility requirement from guidelines)

Usage (CLI):
    python -m src.models.train
    python -m src.models.train --features data/processed/AAPL_features_*.csv
    python -m src.models.train --n-estimators 200 --max-depth 8
"""

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/train.log")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_git_commit() -> str:
    """Return the current git commit hash, or 'unknown' if not in a repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _latest_processed_csv(processed_dir: str) -> Path:
    """Return the most recently created feature CSV in processed_dir."""
    files = sorted(Path(processed_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No processed CSV found in '{processed_dir}'. "
            "Run the data pipeline first."
        )
    return files[-1]


def _split_data(
    df: pd.DataFrame,
    target_col: str,
    train_frac: float,
    val_frac: float,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Chronological train / val / test split (no shuffling — time-series data).

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test
    """
    n = len(df)
    train_end = int(n * train_frac)
    val_end   = int(n * (train_frac + val_frac))

    feature_cols = [c for c in df.columns if c != target_col]

    X_train = df.iloc[:train_end][feature_cols]
    y_train = df.iloc[:train_end][target_col]

    X_val   = df.iloc[train_end:val_end][feature_cols]
    y_val   = df.iloc[train_end:val_end][target_col]

    X_test  = df.iloc[val_end:][feature_cols]
    y_test  = df.iloc[val_end:][target_col]

    logger.info(
        f"Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)} rows"
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Return a dict of classification metrics."""
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_prob)),
    }

def build_run_name(cfg, min_f1):
    params = cfg["model"]["params"]
    return (
        f"RF_"
        f"n{params['n_estimators']}_"
        f"d{params['max_depth']}_"
        f"split{params['min_samples_split']}_"
        f"leaf{params['min_samples_leaf']}_"
        f"f1_{min_f1}"
    )
# ---------------------------------------------------------------------------
# Core training function
# ---------------------------------------------------------------------------

def train(
    features_path: str | Path | None = None,
    param_overrides: dict | None = None,
    cfg: dict | None = None,
) -> tuple[RandomForestClassifier, str]:
    """
    Train a RandomForestClassifier and log everything to MLflow.

    Parameters
    ----------
    features_path : str | Path | None
        Path to the processed features CSV. If None, uses the latest file
        found in data/processed/.
    param_overrides : dict | None
        Hyperparameter overrides (e.g. {"n_estimators": 200}).
        These take precedence over values in config.yaml.
    cfg : dict | None
        Full project config. Loaded from configs/config.yaml if None.

    Returns
    -------
    (model, run_id)
        The fitted sklearn model and the MLflow run ID.
    """
    if cfg is None:
        cfg = load_config()

    data_cfg  = cfg["data"]
    feat_cfg  = cfg["features"]
    model_cfg = cfg["model"]
    mlflow_cfg = cfg["mlflow"]

    # --- Resolve features CSV ---
    if features_path is None:
        features_path = _latest_processed_csv(data_cfg["processed_dir"])
    features_path = Path(features_path)
    logger.info(f"Loading features from {features_path}")

    df = pd.read_csv(features_path, index_col="Date", parse_dates=True)

    # --- Split ---
    X_train, y_train, X_val, y_val, X_test, y_test = _split_data(
        df,
        target_col=feat_cfg["target_column"],
        train_frac=data_cfg["train_split"],
        val_frac=data_cfg["val_split"],
    )

    # --- Hyperparameters ---
    params = {**model_cfg["params"]}
    if param_overrides:
        params.update(param_overrides)
    logger.info(f"Hyperparameters: {params}")

    # --- MLflow setup ---
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    run_name = build_run_name(cfg, min_f1 = 0.3)
    
    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info(f"MLflow run started: {run_id}")

        # ── Tag with git commit for full reproducibility ──────────────────
        git_hash = _get_git_commit()
        mlflow.set_tags({
            "git_commit":    git_hash,
            "model_type":    model_cfg["name"],
            "ticker":        data_cfg["ticker"],
            "features_file": str(features_path),
            "trained_at":    datetime.now().isoformat(),
        })

        # ── Log hyperparameters ───────────────────────────────────────────
        mlflow.log_params(params)
        mlflow.log_param("train_rows",    len(X_train))
        mlflow.log_param("val_rows",      len(X_val))
        mlflow.log_param("test_rows",     len(X_test))
        mlflow.log_param("n_features",    X_train.shape[1])

        # ── Train ─────────────────────────────────────────────────────────
        logger.info("Training RandomForestClassifier...")
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        # ── Evaluate on val and test sets ─────────────────────────────────
        for split_name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
            y_pred = model.predict(X)
            y_prob = model.predict_proba(X)[:, 1]
            metrics = _compute_metrics(y, y_pred, y_prob)

            # Log with split prefix so both sets are visible in MLflow UI
            mlflow.log_metrics({f"{split_name}_{k}": v for k, v in metrics.items()})

            logger.info(
                f"[{split_name}] acc={metrics['accuracy']:.4f}  "
                f"f1={metrics['f1']:.4f}  roc_auc={metrics['roc_auc']:.4f}"
            )

            # Confusion matrix as JSON artifact
            cm = confusion_matrix(y, model.predict(X)).tolist()
            cm_path = Path("artifacts/metrics") / f"confusion_matrix_{split_name}.json"
            cm_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cm_path, "w") as fh:
                json.dump({"split": split_name, "matrix": cm}, fh, indent=2)
            mlflow.log_artifact(str(cm_path), artifact_path="metrics")

        # ── Feature importances ───────────────────────────────────────────
        importances = pd.Series(
            model.feature_importances_, index=X_train.columns
        ).sort_values(ascending=False)

        fi_path = Path("artifacts/metrics/feature_importances.csv")
        importances.to_csv(fi_path, header=["importance"])
        mlflow.log_artifact(str(fi_path), artifact_path="metrics")
        logger.info(f"Top-5 features: {importances.head(5).to_dict()}")

        # ── Log model ─────────────────────────────────────────────────────
        mlflow.sklearn.log_model(
            sk_model        = model,
            artifact_path   = "model",
            registered_model_name = mlflow_cfg["experiment_name"],
            input_example   = X_train.head(3),
        )

        logger.info(f"Model registered. Run ID: {run_id}")

    return model, run_id


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train the stock price prediction model.")
    parser.add_argument("--features",       type=str, help="Path to processed features CSV")
    parser.add_argument("--n-estimators",   type=int, help="Number of trees (overrides config)")
    parser.add_argument("--max-depth",      type=int, help="Max tree depth (overrides config)")
    parser.add_argument("--config",         type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    overrides = {}
    if args.n_estimators:
        overrides["n_estimators"] = args.n_estimators
    if args.max_depth:
        overrides["max_depth"] = args.max_depth

    _, run_id = train(
        features_path   = args.features,
        param_overrides = overrides or None,
        cfg             = cfg,
    )
    print(f"[train] MLflow run ID: {run_id}")


if __name__ == "__main__":
    main()
