import pytest

from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def clean_stations(monkeypatch):
    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN", "RPLAT_ALLOW_FAKES"):
        monkeypatch.delenv(k, raising=False)
    reset_stations()
    yield
    reset_stations()
