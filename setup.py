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
    packages         = find_packages(),   # finds src/, tests/, etc.
    python_requires  = ">=3.11",
    install_requires = [
        "numpy>=1.26",
        "pandas>=2.1",
        "scikit-learn>=1.4",
        "scipy>=1.12",
        "yfinance>=0.2.38",
        "mlflow>=2.12",
        "fastapi>=0.111",
        "uvicorn[standard]>=0.29",
        "pydantic>=2.7",
        "pyyaml>=6.0",
        "prometheus-client>=0.20",
        "pytest>=8.2",
        "httpx>=0.27",
    ],
)
