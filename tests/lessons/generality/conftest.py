import pytest

from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()
