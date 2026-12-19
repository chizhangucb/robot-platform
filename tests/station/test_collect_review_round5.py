"""A07 round 5 review (Codex): the gaps between holds.

Round 4 latched a stop inside a held write. Round 5 found the gaps between holds:

1. A stop could wait on failure-report I/O. A Ctrl-C during the first armed ``joint_states``, before its hold was in
   place (or while it waited for the writer's lock), ran ``fail()`` before any latch: a stalled ``record_failed``
   write kept System 0 armed and unlatched.
2. An applied control tick could vanish from a file indexed as whole. A Ctrl-C between System 0's command and the
   tick's records lost the applied action, and the file still said ``recording_complete``.

The fix is for the class, not the two windows. The loop keeps the stop handler in place from before System 0 arms
until after it disarms (``stop_signals.watching``), and the handler's first step is the latch: no I/O, no lock. A
tick runs held from its command to its records. And System 0 counts every arm write it starts
(``System0.arm_writes``): the loop writes ``recording_complete`` only if the file holds one applied action per write,
else the recording carries a named problem (``applied_unrecorded``) and is never indexed.

Each test here failed before the fix. The sweep sends a real SIGINT and a real SIGTERM at every line of the armed
loop of a real collect run.
"""

import gc
import os
import signal
import sys
import threading
import time
import traceback

import pytest
from collect_kit import LATCH_MS, teleop_rig
from mcap.stream_reader import StreamReader

from rplat import stop_signals
from rplat.adapters.robot.sim6 import HOME, Sim6Arm, Sim6Fault
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.data.index import Index
from rplat.data.session import WHOLE, SessionReader, applied_topic, control_topic
from rplat.platform import Platform
from rplat.safety import System0, reset_stations
from rplat.schema import InitialCondition
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring
from rplat.station.loop import (
    FILE_FAILED,
    FILE_INDEXED,
    ControlLoop,
    SessionInterrupted,
    _GuardedWriter,
    index_pending,
    recording_problem,
)

WS = snap.LOCAL_WORKSPACE_ID
STALL_S = 0.05


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def collect(p, **kw):
    args = dict(
        teleop="sim_leader",
        episodes=1,
        episode_s=0.2,
        workspace_id=WS,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
        device_kwargs={"waypoints": [(0.2,) * 6]},
    )
    return collect_sim_session(p, SimWiring(control_hz=50.0), **{**args, **kw})


def _close(rig):
    rig.loop.close()
    rig.writer.close()
    rig.driver.device.disconnect()
    rig.robot.disconnect()


# ---------------------------------------------------------------- 1. a stop never waits on failure-report I/O


def _first_armed_state_write(tmp_path, nth):
    """Codex's probe, at every line: a SIGINT on the ``nth`` line event of the guard while it writes the first armed
    ``joint_states``; from the signal on, every file write stalls ``STALL_S`` (the failure report included). Returns
    whether System 0 was latched, and whether it was armed and unlatched, while the write stalled."""
    rig = teleop_rig(tmp_path, SimLeader(), episode_s=0.2)
    seen = {}
    original = rig.writer._fw.add

    def add(*a):
        if "t_kill" in seen and "latched" not in seen:
            time.sleep(STALL_S / 2)
            seen["latched"] = rig.s0.latched
            seen["armed_unlatched"] = rig.s0.armed and not rig.s0.latched
            seen["ms"] = (time.monotonic_ns() - seen["t_kill"]) / 1e6
            time.sleep(STALL_S / 2)
        return original(*a)

    rig.writer._fw.add = add
    code, n, first = _GuardedWriter.call.__code__, [0], []

    def trace(frame, event, arg):
        if frame.f_code is not code or "t_kill" in seen:
            return None
        if frame.f_locals.get("name") != "joint_states" or not rig.s0.armed:
            return None
        if not first:
            first.append(frame)
        if frame is not first[0]:
            return None  # only the first armed joint_states call

        def line(frame, event, arg):
            if event == "line" and "t_kill" not in seen:
                n[0] += 1
                if n[0] == nth:
                    seen["line"] = frame.f_lineno
                    seen["t_kill"] = time.monotonic_ns()
                    os.kill(os.getpid(), signal.SIGINT)
            return line

        return line

    sys.settrace(trace)
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        seen["ended"] = "finished"
    except BaseException as e:  # noqa: BLE001
        seen["ended"] = type(e).__name__
    finally:
        sys.settrace(None)
        _close(rig)
    seen["latched_at_end"] = rig.s0.latched
    return seen


def test_a_ctrl_c_at_any_line_of_the_first_armed_state_write_latches_before_any_stalled_io(tmp_path):
    lines, nth = [], 1
    while True:
        (tmp_path / str(nth)).mkdir()
        seen = _first_armed_state_write(tmp_path / str(nth), nth)
        if "t_kill" not in seen:
            break  # past the guard's last line
        lines.append(seen)
        nth += 1
    assert len(lines) >= 5, lines
    for s in lines:
        assert s["latched_at_end"], s
        if "latched" in s:  # a write stalled after the signal: the latch never waited for it
            assert s["latched"] and not s["armed_unlatched"], s
            assert s["ms"] < STALL_S * 1e3, s
    print(
        f"\nfirst armed joint_states: SIGINT at each of {len(lines)} line events of the guard: latched every time, "
        f"{sum('latched' in s for s in lines)} with a stalled write after the signal"
    )


def test_a_ctrl_c_while_the_guard_waits_for_the_writers_lock_latches_at_once(tmp_path):
    """Codex's probe: another thread holds the writer's lock, stalled in a write; the loop's thread waits for the
    lock. Before the fix the Ctrl-C landed before the hold, so nothing latched until the stall ended."""
    rig = teleop_rig(tmp_path, SimLeader())
    g = rig.loop.w
    rig.s0.start()
    entered, release = threading.Event(), threading.Event()
    original = rig.writer.event

    def event(name, *a, **kw):
        if name == "background":
            entered.set()
            assert release.wait(2)
        return original(name, *a, **kw)

    rig.writer.event = event
    worker = threading.Thread(target=lambda: g.event("background", {}, t_ns=rig.loop._now()))
    worker.start()
    assert entered.wait(2)
    seen = {}

    def stop():
        time.sleep(0.03)
        seen["t_kill"] = time.monotonic_ns()
        os.kill(os.getpid(), signal.SIGINT)
        end = time.monotonic() + 0.05
        while not rig.s0.latched and time.monotonic() < end:
            pass
        seen["ms"] = (time.monotonic_ns() - seen["t_kill"]) / 1e6
        seen["latched"] = rig.s0.latched
        release.set()

    thread = threading.Thread(target=stop)
    thread.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            g.event("main", {}, t_ns=rig.loop._now())
    finally:
        release.set()
        worker.join(2)
        thread.join(2)
        rig.s0.hold("test end")
        _close(rig)
    assert seen["latched"] and seen["ms"] < LATCH_MS, seen
    assert g.failure is None  # the main write waited, then ran: nothing failed


# ---------------------------------------------------------------- 2. applied means recorded, or the file says so


def _applied(path):
    return len(list(SessionReader(path).messages([applied_topic("follower")])))


def test_a_ctrl_c_between_the_command_and_its_records_keeps_the_applied_tick(tmp_path):
    """Codex's probe: a Ctrl-C on entry to ``_record_step``, after System 0 applied the command. The tick is held from
    its command to its records, so the applied action is written before the interrupt is raised."""
    p = Platform.ephemeral(tmp_path / "home")
    code = ControlLoop._record_step.__code__
    seen = {}

    def trace(frame, event, arg):
        if event == "line" and frame.f_code is code and not seen and frame.f_locals["self"].w.raw._episode is not None:
            loop = frame.f_locals["self"]
            seen.update(writes=getattr(loop.s0, "arm_writes", None), t_issue=frame.f_locals["t_issue"])
            os.kill(os.getpid(), signal.SIGINT)
        return trace

    sys.settrace(trace)
    try:
        with pytest.raises(SessionInterrupted) as got:
            collect(p)
    finally:
        sys.settrace(None)
    out = got.value.result
    steps = list(SessionReader(out.path).messages([control_topic("follower")]))
    assert any(m.log_time_ns == seen["t_issue"] for m in steps), "the interrupted tick is not in the file"
    assert out.file_state == FILE_INDEXED and recording_problem(out.path) is None
    assert _applied(out.path) == seen["writes"]


def test_an_arm_write_that_raises_after_reaching_the_arm_never_leaves_a_file_indexed_as_whole(tmp_path, monkeypatch):
    """System 0 called the arm, the arm took the command and moved, then the call raised (the simulator faulted
    after its step): the loop has no applied action to record. Before the fix the file was sealed, indexed and whole,
    missing the command the arm got."""
    p = Platform.ephemeral(tmp_path / "home")
    real = Sim6Arm._health
    n = [0]

    def health(self):
        n[0] += 1
        return "injected fault after the step" if n[0] == 8 else real(self)

    monkeypatch.setattr(Sim6Arm, "_health", health)
    with pytest.raises(Sim6Fault) as got:
        collect(p)
    note = " ".join(getattr(got.value, "__notes__", []))
    assert FILE_FAILED in note, note
    assert Index(p.home / "index").rows("session") == []
    path = next((p.home / "sessions").glob("*.mcap"))
    assert recording_problem(path) is not None
    report = []
    assert index_pending(p, report) == [] and report


def test_any_interrupt_between_the_command_and_its_records_is_a_named_problem(tmp_path, monkeypatch):
    """The count covers every gap, not only the signal path: a ``BaseException`` raised by code between System 0's
    command and the records (here the margin bookkeeping) leaves an applied write with no record, and the file says
    so instead of saying it is whole."""
    p = Platform.ephemeral(tmp_path / "home")
    real = ControlLoop.system0_margin_ns
    n = [0]

    class Cut(BaseException):
        pass

    def margin(self):
        n[0] += 1
        if n[0] == 6:
            raise Cut("between the command and its records")
        return real(self)

    monkeypatch.setattr(ControlLoop, "system0_margin_ns", margin)
    with pytest.raises(Cut) as got:
        collect(p)
    note = " ".join(getattr(got.value, "__notes__", []))
    assert FILE_FAILED in note, note
    path = next((p.home / "sessions").glob("*.mcap"))
    assert recording_problem(path) is not None
    assert Index(p.home / "index").rows("session") == []


def test_mark_whole_names_the_gap_and_never_writes_the_marker(tmp_path):
    rig = teleop_rig(tmp_path, SimLeader(), episode_s=0.1)
    rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
    rig.loop.close()
    assert rig.loop.unrecorded_writes() is None
    rig.s0.arm_writes += 1  # one write the file does not hold
    assert rig.loop.mark_whole() is False
    assert rig.loop.w.failure["part"] == "applied_unrecorded"
    assert "System 0 wrote" in rig.loop.w.failure["error"]
    rig.writer.close()
    rig.driver.device.disconnect()
    rig.robot.disconnect()
    assert recording_problem(rig.path) is not None


# ---------------------------------------------------------------- the sweep: every line of the armed loop


WATCH = ("rplat/station/loop.py", "rplat/stop_signals.py")
RUN_EPISODE = ControlLoop.run_episode.__code__


class _Run:
    """One collect run's ground truth, independent of System 0's own counter: the commands the simulated arm itself
    took (``Sim6Arm.sent``), and when the stop latch was first seen set, from a stop hook that runs right after
    System 0's, with how many the arm had taken by then and by the signal."""

    def __init__(self):
        self.s0s, self.t_kill, self.t_latch, self.at_latch, self.at_kill = [], None, None, None, None
        self.armed_at_kill, self.ours_at_kill, self.left = False, False, None

    def sent(self):
        return sum(len(s.robot.sent) for s in self.s0s)

    def hook(self, name):
        if self.t_latch is None and any(s.latched for s in self.s0s):
            self.t_latch = time.monotonic_ns()
            self.at_latch = self.sent()
        return None

    @property
    def writes(self):
        return self.sent()

    @property
    def after_latch(self):
        return 0 if self.at_latch is None else self.sent() - self.at_latch

    @property
    def unlatched_after_kill(self):
        return 0 if self.at_kill is None or self.t_latch is not None else self.sent() - self.at_kill


class _Sweep:
    """Lists every line event in loop.py and stop_signals.py from the first ``run_episode`` call to its return (the
    whole armed episode, warm-up to disarm), keyed by line and whether a hold was open. With ``at`` (such a key) it
    sends ``sig`` at that key's first event."""

    def __init__(self, run, at=None, sig=signal.SIGINT):
        self.run, self.at, self.sig = run, at, sig
        self.state, self.lines, self.where = 0, [], None  # 0 before, 1 inside the first run_episode, 2 after

    def __call__(self, frame, event, arg):
        if frame.f_code is RUN_EPISODE and self.state == 0 and event == "call":
            self.state = 1
            return self._top
        if self.state != 1 or not frame.f_code.co_filename.endswith(WATCH):
            return None
        return self._line

    def _top(self, frame, event, arg):
        if event == "return":
            self.state = 2
            return None
        return self._line(frame, event, arg)

    def _line(self, frame, event, arg):
        if self.state != 1:
            return None
        if event == "return" and frame.f_code is RUN_EPISODE:
            self.state = 2
            return None
        if event == "line":
            key = (
                f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}",
                "held" if stop_signals.holding() else "unheld",
            )
            self.lines.append(key)
            if key == self.at and self.where is None:
                self.where = key
                self.run.armed_at_kill = any(s.armed for s in self.run.s0s)
                self.run.ours_at_kill = getattr(signal.getsignal(self.sig), "_rplat_hold", False)
                self.run.at_kill = self.run.sent()
                self.run.t_kill = time.monotonic_ns()
                os.kill(os.getpid(), self.sig)
        return self._line


def _swept_run(home, monkeypatch, at=None, sig=signal.SIGINT):
    reset_stations()
    run = _Run()
    init = System0.__init__

    def s0_init(self, *a, **kw):
        init(self, *a, **kw)
        run.s0s.append(self)
        stop_signals.on_stop_signal(run.hook)  # after System 0's own: the latch is set when it runs

    monkeypatch.setattr(System0, "__init__", s0_init)
    installs = []  # where the stop handler went in and out, so a run that leaves it in place says from where
    install, uninstall = stop_signals._install, stop_signals._uninstall

    def logged(fn, name):
        def wrapper(*a, **kw):  # S1: ``_install(terminate=...)`` for an armed scope's SIGTERM and SIGHUP
            if name == "uninstall":
                installs.append("uninstall called")
            out = fn(*a, **kw)
            where = " < ".join(
                f"{f.filename.rsplit('/', 1)[-1]}:{f.lineno}:{f.name}"
                for f in reversed(traceback.extract_stack(limit=6)[:-1])
            )
            installs.append(f"{name}->{out} {threading.current_thread().name} {where}")
            return out

        return wrapper

    monkeypatch.setattr(stop_signals, "_install", logged(install, "install"))
    monkeypatch.setattr(stop_signals, "_uninstall", logged(uninstall, "uninstall"))
    p = Platform.ephemeral(home)
    tr = _Sweep(run, at, sig)
    switch_before = sys.getswitchinterval()
    sys.settrace(tr)
    try:
        try:
            collect(p)
            verdict = "finished"
        except SessionInterrupted as e:
            verdict = e.result.file_state
        except BaseException as e:  # noqa: BLE001
            verdict = f"{type(e).__name__}: {e}"
    finally:
        sys.settrace(None)
        monkeypatch.setattr(System0, "__init__", init)
        monkeypatch.setattr(stop_signals, "_install", install)
        monkeypatch.setattr(stop_signals, "_uninstall", uninstall)
    st = getattr(stop_signals, "_st", None)
    if st is not None and (
        st.installed
        or st.blocks
        or st.came
        or st.busy
        or signal.getsignal(signal.SIGINT) is not signal.default_int_handler
    ):
        run.left = (
            f"stop handler state left behind: {vars(st)}, SIGINT handler {signal.getsignal(signal.SIGINT)}; "
            f"trail: {[x for x in installs if '->False' not in x][-8:]}, last: {installs[-2:]}"
        )
        print(f"\n{run.left}")  # whole, where an assertion message would be cut short
        for s, h in list(st.old.items()) or [(signal.SIGINT, signal.default_int_handler)]:
            signal.signal(s, h)  # put it right, so the next point starts clean
        signal.signal(signal.SIGINT, signal.default_int_handler)
        if st.mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, st.mask)
        if st.wake is not None:
            signal.set_wakeup_fd(st.wake)
        if st.switch is not None:
            sys.setswitchinterval(st.switch[0])
        st.__init__()
    from rplat.station.loop import _FastSwitch

    if _FastSwitch._users or sys.getswitchinterval() != switch_before:
        run.left = (run.left or "") + (
            f" episode switch interval left behind: {_FastSwitch._users} episode(s) "
            f"counted, interval {sys.getswitchinterval()} (was {switch_before})"
        )
        print(f"\n{run.left}")
        _FastSwitch._users = 0
        sys.setswitchinterval(switch_before)
    from rplat.station.loop import _FrozenHeap  # round 7: the heap count too

    if _FrozenHeap._users:
        run.left = (run.left or "") + f" episode heap count left behind: {_FrozenHeap._users} episode(s) counted"
        print(f"\n{run.left}")
        _FrozenHeap._users = 0
        gc.unfreeze()
    index_pending(p, [])  # a catch-up must not index what the run refused either
    bad = []
    for r in Index(p.home / "index").rows("session"):
        path = p.home / r["raw_log_key"]
        n = _applied(path)
        why = recording_problem(path)
        if why is not None or n != run.writes or _lost(path):
            bad.append(f"indexed: {why}; {run.writes} arm writes, {n} applied actions in the file")
    return tr, run, verdict, bad


def _lost(path):
    """Messages on disk that the indexed read does not see."""
    channels, streamed = {}, set()
    with open(path, "rb") as f:
        for rec in StreamReader(f, emit_chunks=False).records:
            kind = type(rec).__name__
            if kind == "Channel":
                channels[rec.id] = rec.topic
            elif kind == "Message":
                streamed.add((channels[rec.channel_id], rec.sequence))
    return streamed - {(m.topic, m.sequence) for m in SessionReader(path).messages(decode=False)}


def sweep(tmp_path, monkeypatch, sig, limit=None):
    """Every distinct point of the armed loop, with ``sig`` sent there. Returns the points and every failure."""
    count, _, verdict, bad = _swept_run(tmp_path / "count", monkeypatch)
    # the untouched run must finish, or the sweep lists only the lines before whatever stopped it (S1 round 3: a
    # TypeError in the sweep's own wrapper left 24 points and no failure)
    assert verdict == "finished" and bad == [], (verdict, bad)
    points = list(dict.fromkeys(count.lines))
    if limit is not None:
        points = points[:limit]
    failures, fired, indexed, held, before, t0 = [], 0, 0, 0, 0, time.monotonic()
    for i, at in enumerate(points):
        for attempt in range(3):  # a run that took another path (the sweep's own tracing on a slow machine)
            tr, run, verdict, bad = _swept_run(tmp_path / f"{sig}.{i}.{attempt}", monkeypatch, at, sig)
            if tr.where is not None:
                break
        else:
            failures.append((at, "never reached"))
            continue
        fired += 1
        before += not run.ours_at_kill
        held += at[1] == "held"
        indexed += verdict == FILE_INDEXED or (verdict == "finished")
        if run.left:
            failures.append((at, verdict, run.left))
        if run.armed_at_kill and not run.ours_at_kill:
            failures.append((at, verdict, "armed without the stop handler in place"))
        if run.t_latch is None:
            # before the handler is in place (the episode's first lines, nothing armed) the signal is the previous
            # handler's: a Ctrl-C raises there and nothing arms after it
            if run.ours_at_kill or run.armed_at_kill or (sig == signal.SIGINT and run.unlatched_after_kill):
                failures.append(
                    (
                        at,
                        verdict,
                        f"not latched (armed {run.armed_at_kill}, our handler "
                        f"{run.ours_at_kill}, {run.unlatched_after_kill} arm writes after)",
                    )
                )
        elif (run.t_latch - run.t_kill) / 1e6 >= LATCH_MS:
            failures.append((at, verdict, f"latched after {(run.t_latch - run.t_kill) / 1e6:.3f} ms"))
        if run.after_latch:
            failures.append((at, verdict, f"{run.after_latch} arm writes after the latch"))
        failures += [(at, verdict, b) for b in bad]
    return points, fired, held, indexed, before, failures, time.monotonic() - t0


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_stop_signal_at_every_line_of_the_armed_loop_latches_at_once_and_loses_no_applied_tick(
    tmp_path, monkeypatch, sig
):
    terms = []
    old = signal.signal(signal.SIGTERM, lambda s, f: terms.append(s)) if sig == signal.SIGTERM else None
    try:
        points, fired, held, indexed, before, failures, took = sweep(tmp_path, monkeypatch, sig)
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    by_file = {}
    for line, _ in points:
        by_file[line.split(":")[0]] = by_file.get(line.split(":")[0], 0) + 1
    print(
        f"\nsweep {signal.Signals(sig).name}: {len(points)} points (line, hold or not) of the armed loop "
        f"({', '.join(f'{k} {v}' for k, v in sorted(by_file.items()))}); {fired} fired, {held} inside a hold, "
        f"{before} before the handler was in place (nothing armed yet), "
        f"{indexed} runs indexed their file; {len(failures)} failures; {took:.1f} s, load average "
        f"{os.getloadavg()[0]:.2f}"
    )
    assert failures == [], failures[:5]
    assert len(points) > 200 and held > 0 and indexed > 0
    if sig == signal.SIGTERM:
        assert len(terms) == fired  # the previous handler still ran, once per run


def test_the_whole_marker_is_written_only_with_every_applied_action(tmp_path):
    """The marker's check, read back from a run's file: as many applied actions as System 0 wrote."""
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    assert out.file_state == FILE_INDEXED
    types = [e["type"] for e in SessionReader(out.path).events()]
    assert WHOLE in types
    assert _applied(out.path) > 0
