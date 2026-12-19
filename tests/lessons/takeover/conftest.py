"""The takeover rig from ``tests/rescue/takeover_kit.py``."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rescue"))

from rplat.safety import reset_stations  # noqa: E402


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()
