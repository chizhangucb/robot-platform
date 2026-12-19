import pytest

from _helpers.system0_rig import Clock, EveryStation, limits_for
from rplat import slots
from rplat.safety import System0, reset_stations


@pytest.fixture(autouse=True)
def clean_stations():
    """Every test starts with no station latches or ledgers, and leaves none behind."""
    reset_stations()
    yield
    reset_stations()


@pytest.fixture(autouse=True)
def spent_tokens_in_the_stations_store(clean_stations, monkeypatch):
    """A real arm starts only when spent start tokens are kept in the station's own store (A06). These tests are
    about other rules, so the ledger is bound to one in-memory store that every station here names as its own.
    The rule itself is tested in ``tests/station/test_station_token_store.py``."""
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT

    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    monkeypatch.setattr(SPENT, "_stations", EveryStation(store.key))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def robot(clock):
    r = slots.create("robot", "fake", clock=clock.seconds)
    r.connect()
    return r


@pytest.fixture
def lim(robot):
    """Limits for the fake robot: ``lim(max_step=0.1, ...)``."""
    return lambda **kw: limits_for(robot, **kw)


@pytest.fixture
def make(robot, clock):
    """System 0 over the fake robot on the hand clock."""
    built = []

    def build(limits=None, **kw):
        kw.setdefault("clock_ns", clock)
        built.append(System0(kw.pop("robot", robot), limits or limits_for(robot), **kw))
        return built[-1]

    yield build
    for s0 in built:
        s0.stop()  # no watchdog thread outlives its test
