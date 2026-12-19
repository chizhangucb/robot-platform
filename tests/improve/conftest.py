"""Shared A10 fixtures (``a10_kit``): one small trained checkpoint per test session, copied for each test."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from a10_kit import clean_stations, golden, trained  # noqa: E402,F401
from a11_kit import pair, pair_golden  # noqa: E402,F401
