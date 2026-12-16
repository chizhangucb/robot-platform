import pytest
from b13_kit import EveryStation

from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def bound_ledger(clean_stations, monkeypatch):
    """Spent start tokens kept in one in-memory store every station names as its own (a real arm needs that)."""
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT

    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    monkeypatch.setattr(SPENT, "_stations", EveryStation(store.key))
    return SPENT
