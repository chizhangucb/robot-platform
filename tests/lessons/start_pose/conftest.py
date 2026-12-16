import pytest

from _helpers.start_pose_bench import Bench
from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def bench(tmp_path):
    return lambda **kw: Bench(tmp_path, **kw)
