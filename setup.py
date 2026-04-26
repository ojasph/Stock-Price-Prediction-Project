"""
setup.py
--------
Minimal setup so `pip install -e .` makes the `src` package importable
from anywhere — no PYTHONPATH hacks needed.

Install once:
    pip install -e .

After this, all imports like `from src.utils.logger import get_logger`
work in scripts, pytest, notebooks, and Docker without any env var.
"""

from setuptools import setup, find_packages

setup(
    name             = "stock-price-prediction",
    version          = "1.0.0",
    description      = "MLOps Stock Price Prediction Project",
    packages         = find_packages(),   # finds src/, tests/, etc.,
    install_requires = [
    "numpy>=1.24,<2.0",
    "pandas>=2.0,<3.0",
    "scipy>=1.10,<2.0",
    "scikit-learn>=1.3,<2.0",
    "yfinance>=0.2.30",

    "mlflow>=2.10,<3.0",

    "fastapi>=0.110,<1.0",
    "uvicorn[standard]>=0.27,<1.0",
    "pydantic>=2.5,<3.0",

    "PyYAML>=6.0",

    "prometheus-client>=0.19",

    # testing
    "pytest>=7.4",
    "httpx>=0.26",

    # DVC (core only, no heavy extras)
    "dvc>=3.0,<4.0",
    ]
)
