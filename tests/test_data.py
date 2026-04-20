"""
tests/test_data.py
------------------
Unit tests for data ingestion and validation.
Run with: pytest tests/test_data.py -v
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.validate import (
    _check_cross_column_constraints,
    _check_min_rows,
    _check_missing_values,
    _check_required_columns,
    _check_value_bounds,
    validate,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_schema() -> dict:
    """Minimal schema mirroring src/data/schema.yaml."""
    return {
        "columns": {
            "Open":  {"dtype": "float", "required": True, "min": 0.0},
            "High":  {"dtype": "float", "required": True, "min": 0.0},
            "Low":   {"dtype": "float", "required": True, "min": 0.0},
            "Close": {"dtype": "float", "required": True, "min": 0.0},
            "Volume":{"dtype": "float", "required": True, "min": 0.0},
        },
        "constraints": {
            "high_gte_low": True,
            "max_missing_fraction": 0.02,
            "min_rows": 10,
        },
    }


@pytest.fixture
def good_df() -> pd.DataFrame:
    """A clean OHLCV DataFrame with no issues (>= min_rows threshold of 100)."""
    np.random.seed(42)
    n = 150
    close = 100 + np.cumsum(np.random.randn(n))
    data = {
        "Open":   close * 0.99,
        "High":   close * 1.01,
        "Low":    close * 0.98,
        "Close":  close,
        "Volume": np.random.randint(1_000_000, 5_000_000, n).astype(float),
    }
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame(data, index=idx)


# ---------------------------------------------------------------------------
# Column presence checks
# ---------------------------------------------------------------------------

class TestRequiredColumns:
    def test_passes_when_all_present(self, good_df, sample_schema):
        errors = _check_required_columns(good_df, sample_schema)
        assert errors == []

    def test_fails_when_column_missing(self, good_df, sample_schema):
        df = good_df.drop(columns=["Close"])
        errors = _check_required_columns(df, sample_schema)
        assert any("Close" in e for e in errors)


# ---------------------------------------------------------------------------
# Missing value checks
# ---------------------------------------------------------------------------

class TestMissingValues:
    def test_passes_with_no_missing(self, good_df, sample_schema):
        errors = _check_missing_values(good_df, sample_schema)
        assert errors == []

    def test_fails_when_too_many_missing(self, good_df, sample_schema):
        df = good_df.copy()
        df.loc[df.index[:5], "Close"] = np.nan   # 10% missing — above 2% threshold
        errors = _check_missing_values(df, sample_schema)
        assert any("Close" in e for e in errors)


# ---------------------------------------------------------------------------
# Value bound checks
# ---------------------------------------------------------------------------

class TestValueBounds:
    def test_passes_positive_prices(self, good_df, sample_schema):
        errors = _check_value_bounds(good_df, sample_schema)
        assert errors == []

    def test_fails_negative_price(self, good_df, sample_schema):
        df = good_df.copy()
        df.iloc[0, df.columns.get_loc("Close")] = -1.0
        errors = _check_value_bounds(df, sample_schema)
        assert any("Close" in e for e in errors)


# ---------------------------------------------------------------------------
# Cross-column constraint: High >= Low
# ---------------------------------------------------------------------------

class TestHighLowConstraint:
    def test_passes_valid(self, good_df, sample_schema):
        errors = _check_cross_column_constraints(good_df, sample_schema)
        assert errors == []

    def test_fails_when_high_lt_low(self, good_df, sample_schema):
        df = good_df.copy()
        # Swap High and Low for one row
        df.iloc[0, df.columns.get_loc("High")] = df.iloc[0]["Low"] - 1
        errors = _check_cross_column_constraints(df, sample_schema)
        assert len(errors) == 1


# ---------------------------------------------------------------------------
# Minimum row count
# ---------------------------------------------------------------------------

class TestMinRows:
    def test_passes_sufficient_rows(self, good_df, sample_schema):
        errors = _check_min_rows(good_df, sample_schema)
        assert errors == []

    def test_fails_too_few_rows(self, good_df, sample_schema):
        df = good_df.iloc[:5]
        errors = _check_min_rows(df, sample_schema)
        assert len(errors) == 1


# ---------------------------------------------------------------------------
# End-to-end validate() — uses the real schema.yaml
# ---------------------------------------------------------------------------

class TestValidateEndToEnd:
    def test_validate_good_data_writes_report(self, good_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "test_raw.csv"
            good_df.index.name = "Date"
            good_df.to_csv(csv_path)

            report = validate(csv_path, report_dir=tmpdir)

            assert report["passed"] is True
            assert report["errors"] == []
            assert (Path(tmpdir) / "data_validation_report.json").exists()

    def test_validate_bad_data_raises(self, good_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = good_df.copy()
            # Inject 10% missing in Close — above 2% threshold
            df.loc[df.index[:5], "Close"] = np.nan
            csv_path = Path(tmpdir) / "bad_raw.csv"
            df.index.name = "Date"
            df.to_csv(csv_path)

            with pytest.raises(ValueError, match="Data validation failed"):
                validate(csv_path, report_dir=tmpdir)
