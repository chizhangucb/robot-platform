import sys
from pathlib import Path

import pytest

from rplat.safety import reset_stations

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "adapters"))  # fake_servers (B03)


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()
