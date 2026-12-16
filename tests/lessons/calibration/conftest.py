import pytest

from _helpers.station_world import World
from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "home")
