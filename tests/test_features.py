"""
tests/test_features.py
----------------------
Unit tests for technical indicators and the feature-building pipeline.
Run with: pytest tests/test_features.py -v
"""

import numpy as np
import pandas as pd
import pytest

from src.features import indicators as ind
from src.features.build_features import compute_baseline_stats


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def price_series() -> pd.Series:
    """Deterministic price series for reproducible indicator tests."""
    np.random.seed(0)
    prices = 100 + np.cumsum(np.random.randn(100))
    return pd.Series(prices, name="Close")


@pytest.fixture
def ohlcv_df(price_series) -> pd.DataFrame:
    close = price_series
    return pd.DataFrame(
        {
            "Open":   close * 0.99,
            "High":   close * 1.02,
            "Low":    close * 0.97,
            "Close":  close,
            "Volume": np.random.randint(1_000_000, 5_000_000, len(close)).astype(float),
        }
    )


# ---------------------------------------------------------------------------
# log_return
# ---------------------------------------------------------------------------

class TestLogReturn:
    def test_shape_matches_input(self, price_series):
        result = ind.log_return(price_series)
        assert len(result) == len(price_series)

    def test_first_value_is_nan(self, price_series):
        result = ind.log_return(price_series)
        assert pd.isna(result.iloc[0])

    def test_values_reasonable(self, price_series):
        result = ind.log_return(price_series).dropna()
        # Daily log returns for a ~100-valued series should be small
        assert result.abs().max() < 1.0


# ---------------------------------------------------------------------------
# SMA
# ---------------------------------------------------------------------------

class TestSMA:
    def test_sma_window_5(self, price_series):
        result = ind.sma(price_series, 5)
        assert result.iloc[:4].isna().all(), "First 4 values should be NaN for window=5"
        assert pd.notna(result.iloc[4])

    def test_sma_equals_manual(self, price_series):
        result = ind.sma(price_series, 5)
        manual = price_series.rolling(5).mean()
        pd.testing.assert_series_equal(result, manual.rename("sma_5"))


# ---------------------------------------------------------------------------
# RSI
# ---------------------------------------------------------------------------

class TestRSI:
    def test_rsi_range(self, price_series):
        result = ind.rsi(price_series, period=14).dropna()
        assert (result >= 0).all() and (result <= 100).all(), "RSI must be in [0, 100]"

    def test_rsi_has_enough_non_nan(self, price_series):
        result = ind.rsi(price_series, period=14)
        assert result.notna().sum() > 50


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

class TestMACD:
    def test_columns_present(self, price_series):
        result = ind.macd(price_series)
        assert set(result.columns) == {"macd_line", "macd_signal", "macd_hist"}

    def test_hist_equals_line_minus_signal(self, price_series):
        result = ind.macd(price_series).dropna()
        diff = (result["macd_line"] - result["macd_signal"] - result["macd_hist"]).abs()
        assert diff.max() < 1e-10


# ---------------------------------------------------------------------------
# ATR
# ---------------------------------------------------------------------------

class TestATR:
    def test_atr_non_negative(self, ohlcv_df):
        result = ind.atr(ohlcv_df["High"], ohlcv_df["Low"], ohlcv_df["Close"]).dropna()
        assert (result >= 0).all()


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

class TestBollingerBands:
    def test_upper_above_lower(self, price_series):
        bb = ind.bollinger_bands(price_series).dropna()
        assert (bb["bb_upper"] >= bb["bb_lower"]).all()

    def test_mid_between_bands(self, price_series):
        bb = ind.bollinger_bands(price_series).dropna()
        assert (bb["bb_mid"] >= bb["bb_lower"]).all()
        assert (bb["bb_mid"] <= bb["bb_upper"]).all()


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------

class TestLagFeatures:
    def test_lag1_shifts_by_one(self, price_series):
        result = ind.lag_features(price_series, lags=[1])
        # The lag-1 value at index 5 should equal the original value at index 4
        assert result["Close_lag1"].iloc[5] == price_series.iloc[4]

    def test_column_names(self, price_series):
        result = ind.lag_features(price_series, lags=[1, 2, 3])
        assert list(result.columns) == ["Close_lag1", "Close_lag2", "Close_lag3"]


# ---------------------------------------------------------------------------
# Baseline stats
# ---------------------------------------------------------------------------

class TestBaselineStats:
    def test_keys_present(self):
        df = pd.DataFrame({"feat_a": np.random.randn(100), "feat_b": np.random.randn(100)})
        baseline = compute_baseline_stats(df, ["feat_a", "feat_b"])

        assert "features" in baseline
        for col in ["feat_a", "feat_b"]:
            stats = baseline["features"][col]
            for key in ["mean", "std", "min", "max", "p5", "p25", "p50", "p75", "p95"]:
                assert key in stats, f"'{key}' missing for {col}"

    def test_mean_reasonable(self):
        df = pd.DataFrame({"x": np.ones(100)})
        baseline = compute_baseline_stats(df, ["x"])
        assert abs(baseline["features"]["x"]["mean"] - 1.0) < 1e-10
