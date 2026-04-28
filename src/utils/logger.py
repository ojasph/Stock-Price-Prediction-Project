"""
utils/logger.py
---------------
Centralised logging setup for the entire project.

Usage:
    from src.utils.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Starting training...")
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: str | None = None, level: int = logging.INFO) -> logging.Logger:
    """
    Return a logger that writes to stdout (and optionally a file).

    Parameters
    ----------
    name : str
        Usually __name__ of the calling module.
    log_file : str | None
        If provided, logs are also written to this file path.
    level : int
        Logging level (default INFO).
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers when the module is imported multiple times
    if logger.handlers:
        return logger

    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- stdout handler ---
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    # --- optional file handler ---
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
