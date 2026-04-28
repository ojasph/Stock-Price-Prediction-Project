"""
utils/config_loader.py
----------------------
Loads YAML config files and exposes them as Python dicts.
All pipeline scripts import config from here — no hardcoded values anywhere.

Usage:
    from src.utils.config_loader import load_config
    cfg = load_config()                 # loads configs/config.yaml
    cfg = load_config("configs/model_config.yaml")
"""
from __future__ import annotations

from pathlib import Path
import yaml
from src.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_CONFIG = Path("configs/config.yaml")


def load_config(path: str | Path = _DEFAULT_CONFIG) -> dict:
    """
    Load a YAML config file and return its contents as a dict.

    Parameters
    ----------
    path : str | Path
        Path to the YAML file (relative to project root or absolute).

    Returns
    -------
    dict
        Parsed config values.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path.resolve()}")

    with open(config_path, "r") as fh:
        config = yaml.safe_load(fh)

    logger.info(f"Loaded config from {config_path.resolve()}")
    return config
