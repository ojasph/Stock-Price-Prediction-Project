"""
data/ingest.py
--------------
Fetches historical OHLCV stock data from Yahoo Finance (via yfinance),
performs basic sanity checks, and saves raw data to data/raw/.

DVC tracks the output file — run `dvc repro` or call this script directly.

Usage (CLI):
    python -m src.data.ingest
    python -m src.data.ingest --ticker MSFT --start 2015-01-01 --end 2024-12-31
"""

import argparse
from pathlib import Path
from datetime import datetime

import pandas as pd
import yfinance as yf

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/ingest.log")


# ---------------------------------------------------------------------------
# Core function
# ---------------------------------------------------------------------------

def fetch_stock_data(
    ticker: str,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
) -> Path:
    """
    Download OHLCV data from Yahoo Finance and save as CSV.

    Parameters
    ----------
    ticker : str
        Stock ticker symbol, e.g. "AAPL".
    start_date : str
        ISO date string "YYYY-MM-DD".
    end_date : str
        ISO date string "YYYY-MM-DD".
    output_dir : str | Path
        Directory where the raw CSV will be written.

    Returns
    -------
    Path
        Path to the saved CSV file.
    """
    logger.info(f"Fetching data for {ticker} from {start_date} to {end_date}")

    # --- Download ---
    df: pd.DataFrame = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,   # Adjusts OHLCV for splits and dividends
        progress=False,
    )

    if df.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. "
            "Check the ticker symbol and date range."
        )

    # --- Flatten MultiIndex columns if present (yfinance ≥ 0.2 quirk) ---
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # --- Rename for consistency with schema.yaml ---
    df = df.rename(columns={"Adj Close": "Adj_Close"})
    df.index.name = "Date"

    logger.info(f"Downloaded {len(df)} rows  |  columns: {list(df.columns)}")

    # --- Save ---
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d")
    filename = output_path / f"{ticker}_raw_{timestamp}.csv"
    df.to_csv(filename)

    logger.info(f"Raw data saved → {filename}")
    return filename


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Ingest stock price data from Yahoo Finance.")
    parser.add_argument("--ticker",  type=str, help="Stock ticker symbol (overrides config)")
    parser.add_argument("--start",   type=str, help="Start date YYYY-MM-DD (overrides config)")
    parser.add_argument("--end",     type=str, help="End date YYYY-MM-DD (overrides config)")
    parser.add_argument("--config",  type=str, default="configs/config.yaml", help="Config file path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    ticker     = args.ticker or data_cfg["ticker"]
    start_date = args.start  or data_cfg["start_date"]
    end_date   = args.end    or data_cfg["end_date"]
    output_dir = data_cfg["raw_dir"]

    output_file = fetch_stock_data(ticker, start_date, end_date, output_dir)
    print(f"[ingest] Saved → {output_file}")


if __name__ == "__main__":
    main()
