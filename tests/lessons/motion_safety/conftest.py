import pytest

from rplat import slots
from rplat.safety import SafetyLimits, System0, reset_stations



@pytest.fixture(autouse=True)
def clean_stations():
    """Every test starts with no station latches or ledgers, and leaves none behind."""
    reset_stations()
    yield
    reset_stations()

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
