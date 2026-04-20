"""
features/indicators.py
-----------------------
Pure functions that compute technical indicators from OHLCV price data.
Each function takes a pd.Series (or DataFrame) and returns a pd.Series.
Keeping indicator logic here (separate from the pipeline) makes it:
  - unit-testable in isolation
  - easy to add/remove indicators without touching pipeline code

Indicators implemented:
  • returns           – daily log return
  • sma               – simple moving average
  • ema               – exponential moving average
  • rsi               – relative strength index
  • macd              – MACD line & signal line
  • bollinger_bands   – upper / middle / lower bands
  • atr               – average true range (volatility proxy)
  • volatility        – rolling standard deviation of returns
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def log_return(close: pd.Series) -> pd.Series:
    """Compute daily log return: ln(P_t / P_{t-1})."""
    return np.log(close / close.shift(1)).rename("log_return")


def pct_return(close: pd.Series) -> pd.Series:
    """Compute simple percentage return: (P_t - P_{t-1}) / P_{t-1}."""
    return close.pct_change().rename("pct_return")


# ---------------------------------------------------------------------------
# Moving Averages
# ---------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple moving average over `window` periods."""
    return series.rolling(window=window).mean().rename(f"sma_{window}")


def ema(series: pd.Series, window: int) -> pd.Series:
    """Exponential moving average over `window` periods."""
    return series.ewm(span=window, adjust=False).mean().rename(f"ema_{window}")


# ---------------------------------------------------------------------------
# Momentum
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """
    Relative Strength Index.

    RSI = 100 - 100 / (1 + RS)
    where RS = average gain / average loss over `period` days.
    Values in [0, 100]: >70 overbought, <30 oversold.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).rename(f"rsi_{period}")


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    MACD line, signal line, and histogram.

    Returns a DataFrame with columns: macd_line, macd_signal, macd_hist.
    """
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = (ema_fast - ema_slow).rename("macd_line")
    signal_line = macd_line.ewm(span=signal, adjust=False).mean().rename("macd_signal")
    histogram = (macd_line - signal_line).rename("macd_hist")
    return pd.concat([macd_line, signal_line, histogram], axis=1)


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------

def bollinger_bands(
    close: pd.Series,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands (upper, middle/SMA, lower).

    Returns a DataFrame with columns: bb_upper, bb_mid, bb_lower, bb_width.
    """
    mid = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = (mid + num_std * std).rename("bb_upper")
    lower = (mid - num_std * std).rename("bb_lower")
    mid   = mid.rename("bb_mid")
    width = ((upper - lower) / mid).rename("bb_width")
    return pd.concat([upper, mid, lower, width], axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """
    Average True Range — measures market volatility.

    TR = max(High-Low, |High-PrevClose|, |Low-PrevClose|)
    ATR = EMA(TR, period)
    """
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean().rename(f"atr_{period}")


def rolling_volatility(close: pd.Series, window: int = 10) -> pd.Series:
    """
    Rolling annualised volatility = std of log returns × sqrt(252).
    """
    lr = log_return(close)
    return (lr.rolling(window).std() * np.sqrt(252)).rename(f"volatility_{window}")


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------

def lag_features(series: pd.Series, lags: list[int]) -> pd.DataFrame:
    """
    Create lagged versions of a series.

    Example: lag_features(df['log_return'], [1, 2, 3])
    Returns columns: log_return_lag1, log_return_lag2, log_return_lag3
    """
    frames = {f"{series.name}_lag{lag}": series.shift(lag) for lag in lags}
    return pd.DataFrame(frames, index=series.index)
