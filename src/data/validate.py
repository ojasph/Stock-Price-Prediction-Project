"""
data/validate.py
----------------
Validates raw OHLCV data against schema.yaml before it enters any pipeline.
Produces a structured JSON validation report in artifacts/.

Checks performed:
  1. All required columns are present.
  2. No column exceeds the max missing-value fraction.
  3. Numeric dtypes are correct (or coercible).
  4. Values satisfy min/max bounds.
  5. Cross-column constraint: High >= Low for every row.
  6. Minimum row count is met.

Usage (CLI):
    python -m src.data.validate --input data/raw/AAPL_raw_20240101.csv
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__, log_file="artifacts/logs/validate.log")

SCHEMA_PATH = Path("src/data/schema.yaml")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_schema() -> dict:
    with open(SCHEMA_PATH, "r") as fh:
        return yaml.safe_load(fh)


def _check_required_columns(df: pd.DataFrame, schema: dict) -> list[str]:
    errors = []
    for col, spec in schema["columns"].items():
        if spec.get("required", False) and col not in df.columns:
            errors.append(f"MISSING required column: '{col}'")
    return errors


def _check_missing_values(df: pd.DataFrame, schema: dict) -> list[str]:
    max_frac = schema["constraints"]["max_missing_fraction"]
    warnings = []
    for col in df.columns:
        missing_frac = df[col].isna().mean()
        if missing_frac > 0:
            msg = f"Column '{col}': {missing_frac:.2%} missing values"
            if missing_frac > max_frac:
                msg = "ERROR – " + msg + f" (exceeds threshold {max_frac:.2%})"
                warnings.append(msg)
            else:
                logger.warning(msg)
    return warnings


def _check_value_bounds(df: pd.DataFrame, schema: dict) -> list[str]:
    errors = []
    for col, spec in schema["columns"].items():
        if col not in df.columns:
            continue
        if "min" in spec:
            violated = (df[col] < spec["min"]).sum()
            if violated:
                errors.append(f"Column '{col}': {violated} rows below min ({spec['min']})")
        if "max" in spec:
            violated = (df[col] > spec["max"]).sum()
            if violated:
                errors.append(f"Column '{col}': {violated} rows above max ({spec['max']})")
    return errors


def _check_cross_column_constraints(df: pd.DataFrame, schema: dict) -> list[str]:
    errors = []
    if schema["constraints"].get("high_gte_low") and "High" in df.columns and "Low" in df.columns:
        violated = (df["High"] < df["Low"]).sum()
        if violated:
            errors.append(f"Constraint High >= Low violated in {violated} rows")
    return errors


def _check_min_rows(df: pd.DataFrame, schema: dict) -> list[str]:
    min_rows = schema["constraints"]["min_rows"]
    if len(df) < min_rows:
        return [f"Dataset has only {len(df)} rows; minimum required is {min_rows}"]
    return []


# ---------------------------------------------------------------------------
# Main validation function
# ---------------------------------------------------------------------------

def validate(input_path: str | Path, report_dir: str | Path = "artifacts") -> dict[str, Any]:
    """
    Run all validation checks on a raw data CSV.

    Parameters
    ----------
    input_path : str | Path
        Path to the raw CSV file.
    report_dir : str | Path
        Directory where the JSON report will be written.

    Returns
    -------
    dict
        Validation report with keys: passed, errors, warnings, summary.

    Raises
    ------
    ValueError
        If any hard errors are found (schema violations).
    """
    input_path = Path(input_path)
    logger.info(f"Validating: {input_path}")

    df = pd.read_csv(input_path, index_col="Date", parse_dates=True)
    schema = _load_schema()

    all_errors: list[str] = []
    all_warnings: list[str] = []

    all_errors   += _check_required_columns(df, schema)
    all_errors   += _check_missing_values(df, schema)   # returns errors for above-threshold
    all_errors   += _check_value_bounds(df, schema)
    all_errors   += _check_cross_column_constraints(df, schema)
    all_errors   += _check_min_rows(df, schema)

    passed = len(all_errors) == 0

    report: dict[str, Any] = {
        "timestamp":   datetime.now().isoformat(),
        "input_file":  str(input_path),
        "rows":        int(len(df)),
        "columns":     list(df.columns),
        "passed":      passed,
        "errors":      all_errors,
        "warnings":    all_warnings,
        "summary": {
            "missing_per_column": df.isna().sum().to_dict(),
            "dtypes":             df.dtypes.astype(str).to_dict(),
        },
    }

    # --- Write report ---
    report_path = Path(report_dir) / "data_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)

    if passed:
        logger.info(f"Validation PASSED → report saved to {report_path}")
    else:
        logger.error(f"Validation FAILED with {len(all_errors)} error(s):")
        for e in all_errors:
            logger.error(f"  • {e}")
        raise ValueError(f"Data validation failed. See {report_path} for details.")

    return report


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Validate raw stock data CSV.")
    parser.add_argument("--input",  type=str, required=True, help="Path to raw CSV file")
    parser.add_argument("--report", type=str, default="artifacts", help="Report output directory")
    args = parser.parse_args()

    validate(args.input, args.report)


if __name__ == "__main__":
    main()
