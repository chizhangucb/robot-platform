"""C03 the station side of the line handshake, unit by unit, on the fake PLC with a stand-in System 0."""
import contextlib

import pytest

from rplat import slots
from rplat.fleet.line import COUNT_MAX, LineCycle, LineFault, LineRefused, SimulatedLine, check_line
from rplat.safety.system0 import GateRefused
from rplat.slots import LineIO, SignalSpec

TASK = "task_0000000000000000"


class FakeClock:
    """Each read moves time on by ``step`` ns, so a wait's deadline comes without real waiting."""

    def __init__(self, step=1_000_000):
        self.t, self.step = 0, step

    def __call__(self):
        self.t += self.step
        return self.t


class StandIn:
    """What LineCycle needs of System 0: its line, its events, and the line output call (recorded, not written)."""

    def __init__(self, line):
        self.line, self.session_id = line, None
        self.events = [{"type": "motion_started", "t_ns": 5}]
        self.writes = []

    def line_output(self, signal, value):
        self.writes.append((signal, value))

    def hold(self, reason):
        self.held = reason


@pytest.fixture
def plc():
    p = slots.create("line_io", "fake")
    p.connect()
    yield p
    p.disconnect()


def cycle(plc, **kw):
    kw = {"wait_s": 0.5, "poll_s": 0.0001, "clock_ns": FakeClock(), **kw}
    lc = LineCycle(plc, **kw)
    lc.bind(StandIn(plc), TASK)
    return lc


def script(plc, steps):
    """The line's side as a script: on the n-th read of the line, inject these inputs."""
    n = {"k": 0}
    orig = plc.read

    def read(name):
        n["k"] += 1
        for signal, value in steps.get(n["k"], ()):
            plc.inject(signal, value)
        return orig(name)

    plc.read = read


def test_a_rising_cycle_start_is_answered_and_logged(plc):
    lc = cycle(plc)
    plc.inject("part_present", True)
    script(plc, {3: [("cycle_start", True)]})
    assert lc.wait(0) is True and lc.ended is None
    assert lc.cycles == 0  # taken, not yet answered: it counts once System 0 arms for it
    e = lc.log[-1]
    assert (e["kind"], e["signal"], e["value"], e["cycle"]) == ("signal", "cycle_start", True, 1)
    assert isinstance(e["t_ns"], int) and isinstance(e["wall_ns"], int)


def test_a_start_already_high_is_not_a_start(plc):
    """Left over from before (or never dropped after the last done): the station needs it low first."""
    plc.inject("part_present", True)
    plc.inject("cycle_start", True)
    lc = cycle(plc)
    assert lc.wait(0) is False and lc.cycles == 0
    assert lc.ended == "no cycle start within 0.5 s"
    # dropped, then raised again: now it is a start
    script(plc, {2: [("cycle_start", False)], 5: [("cycle_start", True)]})
    lc2 = cycle(plc)
    assert lc2.wait(0) is True


def test_after_a_cycle_the_start_must_drop_before_the_next(plc):
    plc.inject("part_present", True)
    lc = cycle(plc)
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is True
    lc.armed()
    assert lc.wait(1) is False and lc.cycles == 1  # still high: the same start, never answered twice


def test_no_part_present_refuses_that_start_and_keeps_waiting(plc):
    lc = cycle(plc)
    script(plc, {2: [("cycle_start", True)], 6: [("cycle_start", False)], 8: [("part_present", True)],
                 10: [("cycle_start", True)]})
    assert lc.wait(0) is True
    lc.armed()
    assert lc.cycles == 1
    refused = [e for e in lc.log if e["kind"] == "refused"]
    assert len(refused) == 1 and "no part" in refused[0]["why"]


def test_the_changeover_gate_at_the_edge_ends_the_session(plc):
    plc.inject("part_present", True)
    lc = cycle(plc, gate=lambda task: [f"changeover open for {task}"])
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is False and lc.cycles == 0
    assert lc.ended == f"changeover gate: changeover open for {TASK}"
    assert lc.s0.writes == []


def test_a_line_that_cannot_be_read_answers_nothing(plc):
    lc = cycle(plc)
    plc.disconnect()
    assert lc.wait(0) is False and lc.ended.startswith("reading cycle_start failed: RuntimeError")


def test_a_reading_that_is_not_a_bool_answers_nothing(plc):
    lc = cycle(plc)
    plc.read = lambda name: 1
    assert lc.wait(0) is False and "not True or False" in lc.ended


def test_outputs_go_through_system_0_only(plc):
    lc = cycle(plc)
    lc.armed()
    lc.finished()
    assert lc.s0.writes == [("done", False), ("count", 1), ("done", True)]
    assert plc.read("done") is False  # the stand-in wrote nothing: only System 0 writes outputs


def test_bind_refuses_a_system_0_without_this_line(plc):
    lc = LineCycle(plc, 1.0)
    other = StandIn(slots.create("line_io", "fake"))
    with pytest.raises(LineRefused, match="without this line"):
        lc.bind(other, TASK)
    with pytest.raises(LineRefused, match="bind first"):
        lc.wait(0)


def test_an_unstored_log_stops_the_next_cycle(plc):
    def broken(e):
        raise OSError("disk full")

    plc.inject("part_present", True)
    lc = cycle(plc, record=broken)
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is True  # nothing to store before the first start
    lc.armed()
    lc.finished()
    assert lc.wait(1) is False and lc.ended == "storing the line log failed: OSError: disk full"
    assert len(lc._unstored) > 0  # kept, never dropped


def test_stored_log_entries_leave_the_queue_in_order(plc):
    got = []
    plc.inject("part_present", True)
    lc = cycle(plc, record=got.append)
    script(plc, {2: [("cycle_start", True)]})
    lc.wait(0)
    lc.armed()
    lc.finished()
    lc.flush()
    assert got == lc.log and lc._unstored == []


class _Line(LineIO):
    FAKE = True

    def __init__(self, specs):
        self._s = specs

    def connect(self):
        pass

    def disconnect(self):
        pass

    def signals(self):
        return self._s

    def read(self, signal):
        return False

    def write_output(self, signal, value):  # noqa: D102 (never called here)
        raise AssertionError


@pytest.mark.parametrize("specs,why", [
    ((SignalSpec("done", "out", "bool"),), "no 'cycle_start' signal"),
    ((SignalSpec("cycle_start", "in", "bool"),), "no 'done' signal"),
    ((SignalSpec("cycle_start", "out", "bool"), SignalSpec("done", "out", "bool")), "'cycle_start' is out bool"),
    ((SignalSpec("cycle_start", "in", "bool"), SignalSpec("done", "out", "int")), "'done' is out int"),
    ((SignalSpec("cycle_start", "in", "bool"), SignalSpec("done", "out", "bool"),
      SignalSpec("part_present", "in", "int")), "'part_present' is in int"),
    ((SignalSpec("cycle_start", "in", "bool"), SignalSpec("done", "out", "bool"),
      SignalSpec("count", "in", "int")), "'count' is in int"),
])
def test_a_line_without_the_handshake_signals_is_refused(specs, why):
    with pytest.raises(LineRefused, match=why):
        check_line(_Line(specs))


@pytest.mark.parametrize("kw", [{"wait_s": 0}, {"wait_s": -1}, {"wait_s": True}, {"wait_s": float("nan")},
                                {"wait_s": 1, "poll_s": 0}, {"wait_s": 1, "poll_s": 2}])
def test_bad_waits_are_refused(plc, kw):
    with pytest.raises(ValueError):
        LineCycle(plc, **kw)


def test_a_simulated_line_needs_inject():
    with pytest.raises(LineRefused, match="inject"):
        SimulatedLine(_Line(()), 1)


def test_a_gate_that_cannot_be_read_is_closed(plc):
    def broken(task):
        raise OSError("meta store gone")

    plc.inject("part_present", True)
    lc = cycle(plc, gate=broken)
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is False and lc.cycles == 0
    assert lc.ended == "changeover gate: the changeover record cannot be read: OSError: meta store gone"


# ------------------------------------------------------------ round 1 (PR 123): the last check, the count, refusals


def test_a_changeover_opened_after_the_start_was_taken_refuses_the_episode_before_it_arms(plc):
    """Codex: the gate read at the edge only; a changeover opened during the warm-up still armed. Read again inside
    ``arming``: closed, it refuses with the gate's reason, writes nothing and counts nothing."""
    plc.inject("part_present", True)
    state = {"open": False}
    lc = cycle(plc, gate=lambda task: ["changeover ev_x is open"] if state["open"] else [])
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is True
    state["open"] = True  # opened during the warm-up
    entered = []
    with pytest.raises(GateRefused, match="changeover gate: changeover ev_x is open"):
        with lc.arming():
            entered.append(True)  # System0.start would run here
    assert entered == [] and lc.cycles == 0 and lc.s0.writes == []
    assert lc.ended == "changeover gate: changeover ev_x is open"
    assert lc.log[-1]["kind"] == "ended" and lc.log[-1]["cycle"] == 1


def test_the_last_gate_read_and_the_start_run_under_the_changeover_lock(plc):
    """The gate is read with the lock held, and the lock is let go only after the start returned."""
    plc.inject("part_present", True)
    trail = []

    @contextlib.contextmanager
    def lock():
        trail.append("lock")
        try:
            yield
        finally:
            trail.append("unlock")

    def gate(task):
        trail.append("gate")
        return []

    lc = cycle(plc, gate=gate, lock=lock)
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is True
    trail.clear()
    with lc.arming():
        trail.append("start")
    assert trail == ["lock", "gate", "start", "unlock"]


def test_arming_with_no_start_taken_is_refused(plc):
    lc = cycle(plc)
    with pytest.raises(GateRefused, match="no cycle start was taken"):
        with lc.arming():
            pass


def test_a_start_that_never_armed_is_not_counted_and_is_logged_refused(plc):
    """Live lane: a stop latch set while the station waits; System 0 refuses the start, nothing moves, and the
    cycle was counted as answered. Now it counts only once armed, and the end of the session logs it refused."""
    plc.inject("part_present", True)
    lc = cycle(plc)
    script(plc, {2: [("cycle_start", True)]})
    assert lc.wait(0) is True
    lc.close("GateRefused: motion gate refused: stop latch is set (stop button)")
    assert lc.cycles == 0
    e = lc.log[-1]
    assert (e["kind"], e["cycle"], e["signal"]) == ("refused", 1, "cycle_start") and "stop latch" in e["why"]


def test_the_count_wraps_after_its_top(plc):
    """At 65535 the next count was 65536, past a Modbus register: the write failed and a finished episode was
    recorded as a fault. It wraps to 0."""
    plc._values["count"] = COUNT_MAX  # the PLC's register at its top (its held value, no output write)
    lc = cycle(plc)
    lc.finished()
    assert lc.s0.writes == [("count", 0), ("done", True)]
    assert [e["value"] for e in lc.log if e.get("signal") == "count"] == [0]


@pytest.mark.parametrize("bad", [COUNT_MAX + 1, -1, 2**31 - 1])
def test_a_count_outside_the_register_range_holds(plc, bad):
    plc._values["count"] = bad  # what the PLC holds (no output write: only System 0 writes outputs)
    lc = cycle(plc)
    with pytest.raises(LineFault, match=f"reading count failed: ValueError: count read {bad}, not a whole number"):
        lc.finished()
    assert lc.s0.writes == [] and "reading count failed" in lc.s0.held
