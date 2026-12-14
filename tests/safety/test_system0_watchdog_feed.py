"""PR 26 review round 3 (Codex), System 0 side: one expiry rule for the watchdog thread, the write gate and every
feed; an expired watchdog latches and is never revived by a feed; the deadline (API v2) at its boundaries; legacy
callers unchanged. In memory only."""
import importlib.util
import json
import subprocess
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

from rplat import slots
from rplat.safety import SafetyLimits, StopLatched, System0
from rplat.safety.watchdog import Watchdog

ROOT = Path(__file__).resolve().parents[2]
BASE = "471bdf7"  # main before A06: System 0 API version 1


class Clock:
    """System 0's clock. ``slow_writes`` makes the first read after the arm receives a write jump forward: the
    write took that long."""

    def __init__(self):
        self.ns = 1_000_000_000
        self.slow = None

    def __call__(self):
        if self.slow is not None:
            robot, sent, ns = self.slow
            if len(robot.sent) > sent:
                self.slow = None
                self.ns += ns
        return self.ns


class Parked(Watchdog):
    """The real watchdog's rules (expiry, feed, lock) with a thread that has not been scheduled yet."""

    def __init__(self, timeout_ns):
        super().__init__(timeout_ns / 1e9, lambda s: None)
        self._alive = False

    @property
    def alive(self):
        return self._alive

    def arm(self, now_ns):
        self.last_ns, self.tripped, self._alive = now_ns, False, True
        self._stop = threading.Event()

    def disarm(self):
        self._alive = False
        self._stop.set()


class ScheduledClock(Clock):
    """Parks the real watchdog thread before its first clock read, then lets it check once more."""

    def __init__(self):
        super().__init__()
        self.worker_waiting = threading.Event()
        self.release = threading.Event()
        self.worker_checked_once = threading.Event()
        self.worker_reads = 0

    def __call__(self):
        if threading.current_thread().name == "system0-watchdog":
            self.worker_reads += 1
            if self.worker_reads == 1:
                self.worker_waiting.set()
                assert self.release.wait(3)
            else:
                self.worker_checked_once.set()
            return self.ns
        return super().__call__()


def rig(cls=System0, **kw):
    clock = Clock()
    robot = slots.create("robot", "fake", clock=lambda: clock.ns / 1e9)
    robot.connect()
    limits = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=0.2, max_step=0.15, **kw)
    callbacks = {}
    if "max_force" in kw:
        callbacks["force"] = lambda: 0.0
    if "workspace" in kw:
        callbacks["fk"] = lambda q: np.zeros(3)
    s0 = cls(robot, limits, clock_ns=clock, **callbacks)
    s0._watchdog = Parked(200_000_000)
    return clock, robot, s0


def slow_writes(robot, clock, seconds):
    clock.slow = (robot, len(robot.sent), round(seconds * 1e9))


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_deadline_boundary_and_feed(offset):
    clock, robot, s0 = rig()
    s0.start()
    clock.ns += 100_000_000
    before = robot.q.copy()
    step = s0.command(np.full(6, 0.1), deadline_ns=clock.ns + offset)
    assert step.stale == (offset <= 0)
    assert s0._watchdog.last_ns == clock.ns  # stamped with when the write started
    if step.stale:
        assert step.clamped == () and np.array_equal(step.applied, before)
        assert np.array_equal(robot.sent[-1], before)
    assert not s0.latched
    s0.stop()


@pytest.mark.parametrize("callback", ["force", "fk"])
@pytest.mark.parametrize("effect", ["deadline", "stop", "watchdog"])
def test_slow_checks_cannot_bypass_deadline_stop_or_watchdog(callback, effect):
    clock, robot, s0 = rig(**({"max_force": 10.0} if callback == "force" else
                              {"workspace": ((-1, -1, -1), (1, 1, 1))}))
    s0.start()
    clock.ns += 100_000_000
    deadline = clock.ns + 10_000_000
    last = s0._watchdog.last_ns

    def slow(*args):
        clock.ns += 110_000_000 if effect == "watchdog" else 15_000_000
        if effect == "stop":
            s0.latch.set("operator stop during slow safety check")
        return 0.0 if callback == "force" else np.zeros(3)

    setattr(s0, "_" + callback, slow)
    try:
        if effect == "deadline":
            before = robot.q.copy()
            step = s0.command(np.full(6, 0.1), deadline_ns=deadline)
            assert step.stale and np.array_equal(step.applied, before)
            assert np.array_equal(robot.sent[-1], before)
        else:
            with pytest.raises(StopLatched):
                s0.command(np.full(6, 0.1), deadline_ns=deadline)
            assert robot.sent == [] and s0._watchdog.last_ns == last
    finally:
        s0.stop()


def test_a_dead_watchdog_refuses_a_stale_hold():
    clock, robot, s0 = rig()
    s0.start()
    last = s0._watchdog.last_ns
    s0._watchdog.disarm()
    with pytest.raises(StopLatched):
        s0.command(np.zeros(6), deadline_ns=clock.ns)
    assert not robot.sent and s0._watchdog.last_ns == last


@pytest.mark.parametrize("deadline", [True, False])
def test_a_slow_write_cannot_erase_a_watchdog_expiry_before_its_thread_runs(deadline):
    # a 400 ms write across a 200 ms watchdog: rows, stale holds and plain commands alike
    clock, robot, s0 = rig()
    s0.start()
    clock.ns += 100_000_000
    slow_writes(robot, clock, 0.4)
    try:
        with pytest.raises(StopLatched, match="watchdog"):
            s0.command(np.ones(6), deadline_ns=clock.ns if deadline else None)
        assert s0.latched and not s0.armed and s0._watchdog.tripped
    finally:
        s0.stop()


@pytest.mark.parametrize("path", ["exact_expiry", "slow_write"])
def test_the_real_watchdog_expiry_cannot_be_erased_by_a_stale_hold(path):
    clock = ScheduledClock()
    robot = slots.create("robot", "fake", clock=lambda: clock.ns / 1e9)
    robot.connect()
    limits = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=0.2, max_step=0.15)
    s0 = System0(robot, limits, clock_ns=clock)
    s0.start()
    assert clock.worker_waiting.wait(1)
    clock.ns += 200_000_000 if path == "exact_expiry" else 100_000_000
    if path == "slow_write":
        slow_writes(robot, clock, 0.4)
    try:
        with pytest.raises(StopLatched, match="watchdog"):
            s0.command(np.ones(6), deadline_ns=clock.ns)
        clock.release.set()
        assert s0.latched and not s0.armed
    finally:
        clock.release.set()
        s0.stop()


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_an_expired_watchdog_cannot_be_fed_by_a_stale_hold(offset):
    clock, robot, s0 = rig()
    s0.start()
    last = s0._watchdog.last_ns
    clock.ns = last + s0._watchdog.timeout_ns + offset
    try:
        if offset < 0:
            assert s0.command(np.ones(6), deadline_ns=clock.ns).stale
        else:  # at the timeout counts as expired, the same rule the thread uses
            with pytest.raises(StopLatched):
                s0.command(np.ones(6), deadline_ns=clock.ns)
            assert not robot.sent and s0._watchdog.last_ns == last
    finally:
        s0.stop()


def test_the_write_gate_and_the_thread_share_one_expiry_rule():
    wd = Watchdog(0.2, lambda s: None)
    wd.last_ns = 1_000
    assert not wd.expired(1_000 + wd.timeout_ns - 1)
    assert wd.expired(1_000 + wd.timeout_ns)
    assert not wd.feed(5_000, 1_000 + wd.timeout_ns) and wd.tripped and wd.last_ns == 1_000
    assert not wd.feed(5_000, 2_000)  # tripped stays tripped: no feed revives it


def _baseline_class():
    try:
        source = subprocess.run(["git", "show", f"{BASE}:src/rplat/safety/system0.py"], cwd=ROOT, check=True,
                                capture_output=True, text=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"git history with {BASE} is not available")
    module = types.ModuleType("review_baseline_system0")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{BASE}/system0.py", "exec"), module.__dict__)
    return module.System0


@pytest.mark.parametrize("target", [[0.0] * 6, [0.2] * 6, [9.0] * 6, [-9.0] * 6])
def test_omitting_the_deadline_gives_the_version_1_output(target):
    old = _baseline_class()
    outputs = []
    for cls in (old, System0):
        clock, robot, s0 = rig(cls)
        s0._watchdog = Parked(200_000_000) if cls is System0 else s0._watchdog
        s0.start()
        steps = []
        for elapsed in (0, 1, 20_000_000, 180_000_000):
            clock.ns += elapsed
            st = s0.command(target)
            steps.append((st.commanded.tolist(), st.applied.tolist(), st.clamped, st.t_ns))
        s0.stop()
        outputs.append((steps, [r.tolist() for r in robot.sent],
                        {k: v for k, v in s0.counts.items() if k != "stale"}))
    assert outputs[0] == outputs[1]


def test_only_a_system0_v2_entry_was_added_to_the_freeze():
    current = json.loads((ROOT / "tests/rules/frozen_contracts.json").read_text())
    assert current["system0"]["1"] == {"sha256": "c616328100f7f843f6a9483f15ef980c1188b3868ec4d4b9ed61a283d11566b1",
                                       "adr": "docs/adr/0010-contract-freeze.md"}
    assert current["system0"]["2"]["adr"] == "docs/adr/0014-system0-row-deadline.md"
    spec = importlib.util.spec_from_file_location("review_freeze", ROOT / "tests/rules/test_contract_freeze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.test_every_frozen_surface_matches_its_recorded_version()
