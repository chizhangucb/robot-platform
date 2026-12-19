"""Helpers for System 0 over the fake robot (tests/safety, tests/lessons/motion_safety)."""

from rplat.safety import SafetyLimits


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


class EveryStation(dict):
    """Station id -> store key, where every station names the same store."""

    def __init__(self, key):
        super().__init__()
        self.key = key

    def get(self, station_id, default=None):
        return self.key


def limits_for(robot, **kw) -> SafetyLimits:
    kw.setdefault("watchdog_s", 2.0)
    kw.setdefault("max_step", 10.0)  # speed (3 units/s on the fake) is then the only motion limit
    return SafetyLimits.from_equipment(robot.equipment(), **kw)
