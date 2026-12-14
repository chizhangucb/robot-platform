import pytest

from rplat import slots
from rplat.safety import SafetyLimits, System0, reset_stations



@pytest.fixture(autouse=True)
def clean_stations():
    """Every test starts with no station latches or ledgers, and leaves none behind."""
    reset_stations()
    yield
    reset_stations()


class EveryStation(dict):
    """Station id -> store key, where every station names the same store."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def get(self, station_id, default=None):
        return self.key


@pytest.fixture(autouse=True)
def spent_tokens_in_the_stations_store(clean_stations, monkeypatch):
    """A real arm starts only when spent start tokens are kept in the station's own store (A06). These lessons
    are about other rules, so the ledger is bound to one in-memory store that every station here names as its own.
    The rule itself is tested in ``tests/station/test_station_token_store.py``."""
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT

    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    monkeypatch.setattr(SPENT, "_stations", EveryStation(store.key))

@pytest.fixture
def robot():
    r = slots.create("robot", "fake")
    r.connect()
    return r


@pytest.fixture
def system0(robot):
    """System 0 over the fake robot: ``system0(max_step=0.1, ...)`` sets limits, ``fk=``/``force=`` pass through."""
    built = []

    def build(**kw):
        extra = {k: kw.pop(k) for k in ("fk", "force", "teleop", "line") if k in kw}
        kw.setdefault("watchdog_s", 0.5)
        built.append(System0(robot, SafetyLimits.from_equipment(robot.equipment(), **kw), **extra))
        return built[-1]
    yield build
    for s0 in built:
        s0.stop()
