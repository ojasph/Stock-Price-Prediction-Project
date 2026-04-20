"""
models/predict.py
-----------------
Loads the Production model from the MLflow registry and runs inference.
Called by the FastAPI service (Part D) and the retraining pipeline (Part E).

Supports two modes:
  • Single row  — pass a dict of feature values, returns {prediction, probability}
  • Batch CSV   — pass a CSV path, writes predictions to data/predictions/

Usage (CLI – batch mode):
    python -m src.models.predict --features data/processed/AAPL_features_*.csv
"""

import argparse
from datetime import datetime
from pathlib import Path

import mlflow.sklearn
import pandas as pd

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/predict.log")

# Module-level model cache so the API doesn't reload on every request
_MODEL_CACHE: dict = {}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_uri: str | None = None, cfg: dict | None = None):
    """
    Load and cache the model from MLflow.

    Parameters
    ----------
    model_uri : str | None
        MLflow URI. Defaults to the Production version of the registered model.
    cfg : dict | None
        Project config. Loaded if None.

    Returns
    -------
    Fitted sklearn model.
    """
    global _MODEL_CACHE

    if cfg is None:
        cfg = load_config()

    if model_uri is None:
        experiment = cfg["mlflow"]["experiment_name"]
        version    = cfg["api"]["model_version"]
        model_uri  = f"models:/{experiment}/{version}"

    if model_uri in _MODEL_CACHE:
        return _MODEL_CACHE[model_uri]

    logger.info(f"Loading model from MLflow: {model_uri}")
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    model = mlflow.sklearn.load_model(model_uri)
    _MODEL_CACHE[model_uri] = model
    logger.info("Model loaded and cached.")
    return model


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def predict_single(features: dict, model=None, cfg: dict | None = None) -> dict:
    """
    Run inference on a single observation.

    Parameters
    ----------
    features : dict
        Feature name → value mapping.
    model : fitted sklearn model | None
        Pre-loaded model. Loaded from MLflow Production if None.
    cfg : dict | None
        Project config.

    Returns
    -------
    dict
        {prediction: int, probability_up: float, probability_down: float}
    """
    if cfg is None:
        cfg = load_config()
    if model is None:
        model = load_model(cfg=cfg)

    X = pd.DataFrame([features])
    pred  = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]

    return {
        "prediction":       pred,
        "label":            "UP" if pred == 1 else "DOWN",
        "probability_up":   float(proba[1]),
        "probability_down": float(proba[0]),
    }


def predict_batch(
    features_path: str | Path,
    model=None,
    cfg: dict | None = None,
    output_dir: str | Path | None = None,
) -> pd.DataFrame:
    """
    Run inference on a full feature CSV and save results.

    Parameters
    ----------
    features_path : str | Path
        Path to the processed features CSV.
    model : fitted sklearn model | None
    cfg : dict | None
    output_dir : str | Path | None
        Where to save the predictions CSV. Defaults to data/predictions/.

    Returns
    -------
    pd.DataFrame
        DataFrame with original features plus prediction columns appended.
    """
    if cfg is None:
        cfg = load_config()
    if model is None:
        model = load_model(cfg=cfg)

    target_col   = cfg["features"]["target_column"]
    features_path = Path(features_path)

    df = pd.read_csv(features_path, index_col="Date", parse_dates=True)
    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols]

    preds = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    results = df.copy()
    results["predicted_label"]   = preds
    results["probability_up"]    = proba
    results["probability_down"]  = 1 - proba

    # Save
    out_dir = Path(output_dir or cfg["data"]["predictions_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path  = out_dir / f"predictions_{timestamp}.csv"
    results.to_csv(out_path)
    logger.info(f"Batch predictions saved → {out_path}  ({len(results)} rows)")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run batch inference with the Production model.")
    parser.add_argument("--features",   type=str, help="Path to processed features CSV")
    parser.add_argument("--model-uri",  type=str, help="MLflow model URI (overrides Production)")
    parser.add_argument("--output-dir", type=str, help="Directory to save predictions CSV")
    parser.add_argument("--config",     type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.features is None:
        files = sorted(Path(cfg["data"]["processed_dir"]).glob("*.csv"))
        if not files:
            raise FileNotFoundError("No processed CSV found. Run the data pipeline first.")
        args.features = str(files[-1])

    model = load_model(model_uri=args.model_uri, cfg=cfg)
    results = predict_batch(args.features, model=model, cfg=cfg, output_dir=args.output_dir)
    print(f"[predict] {len(results)} predictions saved.")


if __name__ == "__main__":
    main()
