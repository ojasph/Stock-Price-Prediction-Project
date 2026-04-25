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
)
