"""
pipelines/data_pipeline.py
--------------------------
Orchestrates the full raw → processed pipeline in one call:

    raw CSV  →  validate  →  clean (interim)  →  features  →  processed CSV
                                                              + drift baseline

This is the single entry point for the data stage.
DVC calls this via dvc.yaml; you can also run it directly.

Usage (CLI):
    python -m src.pipelines.data_pipeline
    python -m src.pipelines.data_pipeline --ticker AAPL --skip-ingest
"""

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data.ingest import fetch_stock_data
from src.data.validate import validate
from src.features.build_features import (
    build_features,
    compute_baseline_stats,
    save_drift_baseline,
    save_features,
)
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/data_pipeline.log")


# ---------------------------------------------------------------------------
# Cleaning step (raw → interim)
# ---------------------------------------------------------------------------

def clean_data(raw_path: Path, interim_dir: Path) -> Path:
    """
    Light cleaning applied after validation:
      - Forward-fill isolated missing OHLCV values (≤ 2 consecutive)
      - Drop remaining NaN rows
      - Sort by date ascending

    The validate step already guarantees <2% missing, so this is safe.

    Parameters
    ----------
    raw_path : Path
        Path to the validated raw CSV.
    interim_dir : Path
        Directory to write the cleaned CSV.

    Returns
    -------
    Path
        Path to the cleaned interim CSV.
    """
    logger.info(f"Cleaning raw data: {raw_path}")

    df = pd.read_csv(raw_path, index_col="Date", parse_dates=True)
    df = df.sort_index()

    before_rows = len(df)

    # Forward-fill short gaps (e.g. missing holiday close carried forward)
    df = df.fillna(method="ffill", limit=2)
    # Drop anything still missing
    df = df.dropna()

    after_rows = len(df)
    logger.info(f"Cleaned: {before_rows} → {after_rows} rows ({before_rows - after_rows} dropped)")

    interim_dir.mkdir(parents=True, exist_ok=True)
    stem         = raw_path.stem.replace("_raw", "")
    output_path  = interim_dir / f"{stem}_clean.csv"
    df.to_csv(output_path)

    logger.info(f"Interim data saved → {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: dict, skip_ingest: bool = False) -> dict[str, Path]:
    """
    Execute all data pipeline stages end-to-end.

    Parameters
    ----------
    cfg : dict
        Full project config (from configs/config.yaml).
    skip_ingest : bool
        If True, look for the most recent CSV in data/raw/ instead of
        fetching fresh data. Useful when re-running preprocessing only.

    Returns
    -------
    dict
        Paths produced: {"raw", "interim", "processed", "baseline"}
    """
    data_cfg = cfg["data"]
    ticker   = data_cfg["ticker"]

    # -----------------------------------------------------------------------
    # Stage 1: Ingestion
    # -----------------------------------------------------------------------
    if skip_ingest:
        raw_dir = Path(data_cfg["raw_dir"])
        raw_files = sorted(raw_dir.glob(f"{ticker}_raw_*.csv"))
        if not raw_files:
            raise FileNotFoundError(
                f"No raw CSV found for '{ticker}' in {raw_dir}. "
                "Run without --skip-ingest first."
            )
        raw_path = raw_files[-1]   # most recent
        logger.info(f"[skip-ingest] Using existing raw file: {raw_path}")
    else:
        logger.info("=" * 60)
        logger.info("STAGE 1 — Data Ingestion")
        logger.info("=" * 60)
        raw_path = fetch_stock_data(
            ticker     = ticker,
            start_date = data_cfg["start_date"],
            end_date   = data_cfg["end_date"],
            output_dir = data_cfg["raw_dir"],
        )

    # -----------------------------------------------------------------------
    # Stage 2: Validation
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STAGE 2 — Data Validation")
    logger.info("=" * 60)
    validate(raw_path, report_dir="artifacts")   # raises ValueError on failure

    # -----------------------------------------------------------------------
    # Stage 3: Cleaning
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STAGE 3 — Data Cleaning")
    logger.info("=" * 60)
    interim_path = clean_data(
        raw_path    = raw_path,
        interim_dir = Path(data_cfg["interim_dir"]),
    )

    # -----------------------------------------------------------------------
    # Stage 4: Feature Engineering + Drift Baseline
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("STAGE 4 — Feature Engineering & Drift Baseline")
    logger.info("=" * 60)
    features = build_features(interim_path, cfg)

    feat_cfg     = cfg["features"]
    feature_cols = [c for c in features.columns if c != feat_cfg["target_column"]]

    # Compute baseline on training split only (no leakage)
    train_size     = int(len(features) * data_cfg["train_split"])
    train_features = features.iloc[:train_size]
    baseline       = compute_baseline_stats(train_features, feature_cols)
    baseline_path  = save_drift_baseline(baseline)

    processed_path = save_features(features, cfg, ticker=ticker)

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    logger.info("=" * 60)
    logger.info("DATA PIPELINE COMPLETE")
    logger.info(f"  Raw        → {raw_path}")
    logger.info(f"  Interim    → {interim_path}")
    logger.info(f"  Processed  → {processed_path}")
    logger.info(f"  Baseline   → {baseline_path}")
    logger.info("=" * 60)

    return {
        "raw":       raw_path,
        "interim":   interim_path,
        "processed": processed_path,
        "baseline":  baseline_path,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the full data pipeline.")
    parser.add_argument("--config",       type=str, default="configs/config.yaml")
    parser.add_argument("--skip-ingest",  action="store_true",
                        help="Use existing raw CSV instead of fetching from Yahoo Finance")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_pipeline(cfg, skip_ingest=args.skip_ingest)


if __name__ == "__main__":
    main()
