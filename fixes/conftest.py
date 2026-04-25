"""
conftest.py
-----------
Pytest root configuration file.

Adds the project root to sys.path so that `from src.xxx import yyy`
works in all test files without needing PYTHONPATH=. or pip install -e .

Place this file in the project root (same level as src/ and tests/).
Pytest discovers it automatically — no imports needed in test files.
"""

import sys
from pathlib import Path

# Insert project root at the front of sys.path
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
