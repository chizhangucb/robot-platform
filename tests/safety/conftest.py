import pytest

from rplat import slots
from rplat.safety import SafetyLimits, System0, reset_stations


class Clock:
    """A monotonic clock the test moves by hand. The watchdog and the fake robot read it too, so the watchdog
    never trips unless the test moves it, and pose readings are always fresh."""

    def __init__(self, ns: int = 1_000_000_000):
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9

    def tick(self, s: float) -> None:
        self.ns += int(s * 1e9)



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


def limits_for(robot, **kw) -> SafetyLimits:
    kw.setdefault("watchdog_s", 2.0)
    kw.setdefault("max_step", 10.0)  # speed (3 units/s on the fake) is then the only motion limit
    return SafetyLimits.from_equipment(robot.equipment(), **kw)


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
