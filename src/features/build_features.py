"""
features/build_features.py
--------------------------
Transforms cleaned interim data into a model-ready feature matrix.
Also computes and saves the statistical drift baseline (Part B requirement).

Steps:
  1. Load cleaned CSV from data/interim/
  2. Compute all technical indicators (delegates to indicators.py)
  3. Build binary target: 1 if next-day return > 0, else 0
  4. Drop rows with NaN (from rolling windows)
  5. Save feature matrix to data/processed/
  6. Save drift baseline statistics to artifacts/drift_baseline/stats.json

Usage (CLI):
    python -m src.features.build_features --input data/interim/AAPL_clean.csv
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from src.features import indicators as ind
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/build_features.log")


# ---------------------------------------------------------------------------
# Baseline statistics computation (for drift detection later)
# ---------------------------------------------------------------------------

def compute_baseline_stats(df: pd.DataFrame, feature_cols: list[str]) -> dict[str, Any]:
    """
    Compute per-feature statistics that serve as the reference distribution
    for future drift detection (Part E / monitoring).

    Statistics recorded:
      mean, std, min, max,
      percentiles: [5, 25, 50, 75, 95]

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix (no NaNs).
    feature_cols : list[str]
        Names of feature columns to profile.

    Returns
    -------
    dict
        Nested dict: { feature_name: { "mean": ..., "std": ..., ... } }
    """
    baseline: dict[str, Any] = {
        "computed_at": datetime.now().isoformat(),
        "n_samples":   int(len(df)),
        "features":    {},
    }

    for col in feature_cols:
        s = df[col].dropna()
        baseline["features"][col] = {
            "mean":        float(s.mean()),
            "std":         float(s.std()),
            "min":         float(s.min()),
            "max":         float(s.max()),
            "p5":          float(np.percentile(s, 5)),
            "p25":         float(np.percentile(s, 25)),
            "p50":         float(np.percentile(s, 50)),
            "p75":         float(np.percentile(s, 75)),
            "p95":         float(np.percentile(s, 95)),
            "skewness":    float(scipy_stats.skew(s)),
            "kurtosis":    float(scipy_stats.kurtosis(s)),
            "n_missing":   int(df[col].isna().sum()),
        }

    return baseline


# ---------------------------------------------------------------------------
# Core feature engineering
# ---------------------------------------------------------------------------

def build_features(input_path: str | Path, cfg: dict | None = None) -> pd.DataFrame:
    """
    Build the complete feature matrix from a cleaned CSV.

    Parameters
    ----------
    input_path : str | Path
        Path to the cleaned interim CSV (output of data_pipeline.py).
    cfg : dict | None
        Project config dict. Loaded from configs/config.yaml if None.

    Returns
    -------
    pd.DataFrame
        Feature matrix with target column; index is the Date.
    """
    if cfg is None:
        cfg = load_config()

    feat_cfg = cfg["features"]
    data_cfg = cfg["data"]

    logger.info(f"Building features from {input_path}")
    df = pd.read_csv(input_path, index_col="Date", parse_dates=True)

    close  = df["Close"]
    high   = df["High"]
    low    = df["Low"]
    volume = df["Volume"]

    features = pd.DataFrame(index=df.index)

    # --- Returns ---
    features["log_return"]  = ind.log_return(close)
    features["pct_return"]  = ind.pct_return(close)

    # --- Moving averages ---
    for w in feat_cfg["moving_average_windows"]:
        features[f"sma_{w}"]         = ind.sma(close, w)
        features[f"close_to_sma_{w}"] = close / features[f"sma_{w}"] - 1  # normalised distance

    # --- RSI ---
    features["rsi"] = ind.rsi(close, period=feat_cfg["rsi_period"])

    # --- MACD ---
    macd_df = ind.macd(close)
    features = pd.concat([features, macd_df], axis=1)

    # --- Bollinger Bands ---
    bb_df = ind.bollinger_bands(close)
    features = pd.concat([features, bb_df], axis=1)

    # --- ATR ---
    features["atr"] = ind.atr(high, low, close)

    # --- Volatility ---
    features["volatility"] = ind.rolling_volatility(close, window=feat_cfg["volatility_window"])

    # --- Volume features ---
    features["volume_sma_5"]    = ind.sma(volume, 5)
    features["volume_ratio"]    = volume / features["volume_sma_5"]   # relative volume

    # --- Lag features (log_return) ---
    lag_df = ind.lag_features(features["log_return"], lags=feat_cfg["lag_days"])
    features = pd.concat([features, lag_df], axis=1)

    # --- Target: 1 if next-day close > today's close ---
    features[feat_cfg["target_column"]] = (close.shift(-1) > close).astype(int)

    # --- Drop NaN rows (from rolling windows and lag) ---
    before = len(features)
    features = features.dropna()
    after  = len(features)
    logger.info(f"Dropped {before - after} rows with NaN  →  {after} rows remaining")

    return features


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_features(features: pd.DataFrame, cfg: dict, ticker: str = "") -> Path:
    """Save the processed feature matrix to data/processed/."""
    output_dir = Path(cfg["data"]["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp  = datetime.now().strftime("%Y%m%d")
    label      = ticker or "stock"
    output_path = output_dir / f"{label}_features_{timestamp}.csv"

    features.to_csv(output_path)
    logger.info(f"Feature matrix saved → {output_path}  ({len(features)} rows, {features.shape[1]} cols)")
    return output_path


def save_drift_baseline(baseline: dict, output_dir: str | Path = "artifacts/drift_baseline") -> Path:
    """Save the drift baseline statistics to JSON."""
    output_path = Path(output_dir) / "stats.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as fh:
        json.dump(baseline, fh, indent=2)

    logger.info(f"Drift baseline saved → {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Build feature matrix from cleaned interim data.")
    parser.add_argument("--input",  type=str, required=True, help="Path to cleaned interim CSV")
    parser.add_argument("--ticker", type=str, default="",    help="Ticker symbol label for output filename")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    features = build_features(args.input, cfg)

    feat_cfg       = cfg["features"]
    feature_cols   = [c for c in features.columns if c != feat_cfg["target_column"]]

    # Compute and save drift baseline (train split only to avoid leakage)
    train_size     = int(len(features) * cfg["data"]["train_split"])
    train_features = features.iloc[:train_size]

    baseline = compute_baseline_stats(train_features, feature_cols)
    save_drift_baseline(baseline)

    # Save full processed feature matrix
    save_features(features, cfg, ticker=args.ticker or cfg["data"]["ticker"])

    logger.info("Feature engineering complete.")


if __name__ == "__main__":
    main()
