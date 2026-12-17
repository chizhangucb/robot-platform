import pytest

from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A throwaway platform home with fakes allowed, for the library calls and the command line alike."""
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    return h


from rollout_kit import fleet, fleet_golden  # noqa: E402,F401  (C02: ten stations with checkpoints, per test)
