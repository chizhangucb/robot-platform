"""A07 round 4 review (Codex): a stop is never deferred, and a write is complete only when the writer returned it.

1. A stop waited on recording I/O. A Ctrl-C held during a write was not latched until the write returned, so a
   stalled write kept the arm unlatched. Now the handler sets every System 0's stop latch at once
   (``rplat.stop_signals``); only the interrupt waits. The same for SIGTERM, SIGHUP and SIGQUIT.
2. The guard took "the writer has no problem" as "the write finished". A Ctrl-C before the writer's hold lost the
   tick's control step and the file was still indexed whole. Now the guard holds the whole call, sets its
   completion token only once the writer returned it, and marks the recording failed for anything that escapes
   before; a tick's three records are held as one.

Each test here failed before the fix. The sweep sends a real Ctrl-C at every line of the guarded write path of a
real collect run, before, inside and after the hold.
"""

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest
from collect_kit import CI, LATCH_MS, teleop_rig
from mcap.exceptions import EndOfFile
from mcap.stream_reader import StreamReader

from rplat import stop_signals
from rplat.adapters import mcap_io
from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.data.index import Index
from rplat.data.session import (
    WHOLE,
    SessionError,
    SessionMeta,
    SessionReader,
    SessionWriter,
    control_topic,
    recover_unsealed,
    recovered_path,
)
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import InitialCondition, new_id
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring
from rplat.station.loop import (
    FILE_INDEXED,
    CloseResult,
    ControlLoop,
    RecordingFailed,
    SessionInterrupted,
    Stopped,
    _GuardedWriter,
    end_session,
    index_pending,
    recording_problem,
)

WS = snap.LOCAL_WORKSPACE_ID


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def collect(p, **kw):
    args = dict(
        teleop="sim_leader", episodes=1, episode_s=0.2, workspace_id=WS, allow_fakes=True, sim_time=True, threaded=False
    )
    return collect_sim_session(p, SimWiring(control_hz=50.0), **{**args, **kw})


@contextlib.contextmanager
def _cpu_load(n):
    """``n`` processes that spin: the latch has to come through a busy machine."""
    procs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(n)]
    try:
        time.sleep(0.5)
        yield
    finally:
        for p in procs:
            p.kill()
        for p in procs:
            p.wait()


# ---------------------------------------------------------------- 1. a stop is never deferred


def _stalled_stop(tmp_path, sig):
    """One episode on sim6 whose first armed control-step write stalls in the file layer; a thread sends ``sig``
    mid stall. Returns the latch latency (ms, from the latch's own stamp), whether the write was still stalled when
    the latch was seen, motor writes before the signal and in all, and how the episode ended."""
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2)
    original = rig.writer._fw.add
    channel = rig.writer._streams[control_topic("follower")].channel
    seen = {}
    threads = []

    def stop():
        seen["commands"] = rig.s0.counts["commands"]  # the loop is stalled in the writer: no command in flight
        seen["t_kill"] = time.monotonic_ns()
        os.kill(os.getpid(), sig)
        end = time.monotonic() + 1.0
        while not rig.s0.latched and time.monotonic() < end:
            pass
        seen["stalled"] = not release.is_set()
        time.sleep(0.02)  # the write stays stuck a while after the latch
        release.set()

    release = threading.Event()

    def add(ch, *a):
        if ch == channel and rig.s0.armed and not threads:
            th = threading.Thread(target=stop)
            threads.append(th)
            th.start()
            assert release.wait(5)  # the stall: on the loop's own thread, inside the held write
        return original(ch, *a)

    rig.writer._fw.add = add
    ended = None
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
    except (KeyboardInterrupt, Stopped) as e:
        ended = type(e).__name__
    finally:
        for th in threads:
            th.join(5)
        rig.loop.close()
        rig.writer.close()
        rig.driver.device.disconnect()
        rig.robot.disconnect()
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert sets, "the latch was never set"
    stamp = sets[0]
    events = [e["type"] for e in SessionReader(rig.path).events()]
    return {
        "ms": (stamp["t_ns"] - seen["t_kill"]) / 1e6,
        "stalled": seen["stalled"],
        "reason": stamp["reason"],
        "before": seen["commands"],
        "after": rig.s0.counts["commands"],
        "ended": ended,
        "recorded": "stop_latch" in events,
    }


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_stop_signal_mid_stalled_write_latches_at_once_and_the_arm_gets_nothing_after(tmp_path, sig):
    terms = []
    old = signal.signal(signal.SIGTERM, lambda s, f: terms.append(s)) if sig == signal.SIGTERM else None
    n_load = os.cpu_count() or 4
    try:
        with _cpu_load(n_load):
            runs = []
            for i in range(10):
                (tmp_path / f"r{i}").mkdir()
                runs.append(_stalled_stop(tmp_path / f"r{i}", sig))
            load = os.getloadavg()
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)
    ms = sorted(r["ms"] for r in runs)
    name = signal.Signals(sig).name
    print(
        f"\n{name} mid stalled write, {n_load} spinning processes, load average {load[0]:.2f} {load[1]:.2f} "
        f"{load[2]:.2f}: latch after {ms[0]:.3f} ms min, {ms[len(ms) // 2]:.3f} ms median, {ms[-1]:.3f} ms max "
        f"over {len(runs)} runs"
    )
    for r in runs:
        assert r["stalled"], "the latch waited for the stalled write"
        assert r["reason"] == f"operator stop: {name}"
        assert r["after"] == r["before"], "the arm got a write after the stop latch"
        assert r["recorded"], "the stop_latch event is in the session file, written once the write was done"
    assert ms[-1] < LATCH_MS, ms
    if sig == signal.SIGTERM:  # the previous handler still ran, once per run, after the write
        assert terms == [signal.SIGTERM] * len(runs)
        assert {r["ended"] for r in runs} == {"Stopped"}  # the next tick met the latch
    else:
        assert {r["ended"] for r in runs} == {"KeyboardInterrupt"}


def test_sigterm_with_its_default_action_ends_the_process_only_after_the_held_block(tmp_path):
    """The hook latches once, within ``LATCH_MS`` of the signal and inside the held block; the follow-up runs after the
    block, and only then does SIGTERM's default action end the process. On this Mac the hook also comes before the
    block's next line (a file write, about 0.1 ms); on CI's shared runners the stop thread can be scheduled after it."""
    out = tmp_path / "trace.txt"
    script = textwrap.dedent(f"""
        import os, signal, time
        from rplat import stop_signals

        def log(s):
            with open({str(out)!r}, "a") as f:
                f.write(s + "\\n")

        done = []
        sent = []

        def hook(name):  # once, as a latch is set once: it may be called by the stop thread and the main thread
            if done:
                return None
            done.append(name)
            log("hook " + name + " " + repr((time.perf_counter() - sent[0]) * 1000))
            return lambda: log("follow-up")

        stop_signals.on_stop_signal(hook)
        with stop_signals.held():
            sent.append(time.perf_counter())
            os.kill(os.getpid(), signal.SIGTERM)
            log("block done")
        log("after")
    """)
    r = subprocess.run([sys.executable, "-c", script], timeout=60)
    assert r.returncode == -signal.SIGTERM
    lines = out.read_text().splitlines()
    hooks = [i for i, line in enumerate(lines) if line.startswith("hook SIGTERM ")]
    assert len(hooks) == 1, lines
    latch_ms = float(lines[hooks[0]].split()[-1])
    assert latch_ms < LATCH_MS, lines
    assert [line for line in lines if not line.startswith("hook ")] == ["block done", "follow-up"], lines
    assert hooks[0] < lines.index("follow-up"), lines  # latched inside the block, before its follow-up
    if not CI:
        assert hooks[0] == 0, lines


def test_an_ignored_stop_signal_stays_ignored_and_does_not_latch():
    calls = []

    def hook(name):
        calls.append(name)

    stop_signals.on_stop_signal(hook)
    old = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with stop_signals.held():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
            os.kill(os.getpid(), signal.SIGHUP)
        assert calls == []
        with pytest.raises(KeyboardInterrupt):
            with stop_signals.held():
                os.kill(os.getpid(), signal.SIGINT)
                assert calls == ["SIGINT"]  # at once, inside the block
    finally:
        signal.signal(signal.SIGHUP, old)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_nested_holds_raise_the_interrupt_once_after_the_outermost():
    order = []
    with pytest.raises(KeyboardInterrupt):
        with stop_signals.held():
            with stop_signals.held():
                os.kill(os.getpid(), signal.SIGINT)
                order.append("inner done")
            order.append("outer done")
    assert order == ["inner done", "outer done"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# ---------------------------------------------------------------- 2. complete only when the writer returned it


def _meta(sid=None):
    return SessionMeta(
        session_id=sid or new_id("ses"),
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="teleop",
        planner_adapter="none",
        started_at_ns=1_000_000_000,
    )


class _Cut:
    """A writer whose control-step write is cut short by an interrupt it never noticed: no ``problem`` of its own."""

    def __init__(self):
        self.problem = None

    def mark_problem(self, why):
        self.problem = self.problem or why

    def event(self, *a, **kw):
        return 0

    def control_step(self, *a, **kw):
        raise KeyboardInterrupt


def test_an_interrupt_escaping_a_write_marks_the_recording_failed_even_if_the_writer_saw_no_problem():
    g = _GuardedWriter(_Cut(), lambda: 0)
    with pytest.raises(KeyboardInterrupt):
        g.control_step("follower", 1, 0, control_source="human", takeover_phase="autonomous")
    assert g.failure is not None and g.failure["part"] == "control_step"
    assert g.raw.problem is not None


def _line_sigint(code, nth=1):
    """A tracer that sends a real SIGINT at the ``nth`` line event of ``code``."""
    hit, seen = [], [0]

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None

        def line(frame, event, arg):
            if event == "line" and not hit:
                seen[0] += 1
                if seen[0] == nth:
                    hit.append(frame.f_lineno)
                    os.kill(os.getpid(), signal.SIGINT)
            return line

        return line

    return trace, hit


@pytest.mark.parametrize("nth", range(2, 12))
def test_a_ctrl_c_on_any_line_of_the_guard_is_held_through_the_write_or_never_lets_the_file_say_whole(tmp_path, nth):
    """Round 4 asserted a Ctrl-C on the guard's second line marked the recording failed. Round 5 puts the hold first,
    before the lock, so a Ctrl-C on any line of the guard is held until the write is done: the write is in the file
    and nothing failed. Either way a file never says it is whole while missing the write."""
    w = SessionWriter(tmp_path / "s.mcap", _meta())
    w.add_arm("follower", ["a"], 50.0)
    g = _GuardedWriter(w, lambda: 2_000_000_000)
    trace, hit = _line_sigint(_GuardedWriter.call.__code__, nth=nth)
    sys.settrace(trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            g.control_step("follower", 2_000_000_000, 0, control_source="human", takeover_phase="autonomous")
    finally:
        sys.settrace(None)
    assert hit
    if g.failure is None:
        assert w.problem is None and w.mark_whole() is not None
        w.close()
        assert len(list(SessionReader(w.path).messages([control_topic("follower")]))) == 1
        assert recording_problem(w.path) is None
    else:
        w.close()
        assert recording_problem(w.path) is not None  # no marker: never indexed


def test_a_ctrl_c_held_through_a_whole_guarded_write_is_no_failure_and_the_write_is_in_the_file(tmp_path):
    w = SessionWriter(tmp_path / "s.mcap", _meta())
    w.add_arm("follower", ["a"], 50.0)
    g = _GuardedWriter(w, lambda: 2_000_000_000)
    trace, hit = _line_sigint(SessionWriter.control_step.__code__)
    sys.settrace(trace)
    try:
        with pytest.raises(KeyboardInterrupt):
            g.control_step("follower", 2_000_000_000, 0, control_source="human", takeover_phase="autonomous")
    finally:
        sys.settrace(None)
    assert hit and g.failure is None and w.problem is None
    assert w.mark_whole() is not None
    w.close()
    assert len(list(SessionReader(w.path).messages([control_topic("follower")]))) == 1
    assert recording_problem(w.path) is None


def test_a_ctrl_c_before_the_writers_hold_never_indexes_a_file_missing_the_control_step(tmp_path):
    """Codex's probe: a Ctrl-C on a line of ``SessionWriter.control_step`` before its own hold."""
    p = Platform.ephemeral(tmp_path / "home")
    code = SessionWriter.control_step.__code__
    hit = []

    def trace(frame, event, arg):
        if event == "line" and frame.f_code is code and not hit and frame.f_locals["self"]._episode is not None:
            hit.append(frame.f_lineno)
            os.kill(os.getpid(), signal.SIGINT)
        return trace

    sys.settrace(trace)
    try:
        with pytest.raises(SessionInterrupted) as got:
            collect(p)
    finally:
        sys.settrace(None)
    assert hit
    out = got.value.result
    bad = _missing_data(out.path)
    assert bad == [], bad
    print(f"\nprobe: Ctrl-C at control_step line {hit[0]}: {out.file_state}")


# ---------------------------------------------------------------- the sweep


def _missing_data(path):
    """What an indexed file lacks: a tick with a commanded action but no control step (or the other way round),
    an applied action no control step points at (or one pointed at that is not there), and any message a stream
    read finds that the indexed read does not."""
    rd = SessionReader(path)
    out = []
    for role in {s.role for s in rd.streams() if s.role}:
        if not any(s.topic == control_topic(role) for s in rd.streams()):
            continue
        cmd = [m.log_time_ns for m in rd.messages([f"/arm/{role}/action/commanded"])]
        app = [m.log_time_ns for m in rd.messages([f"/arm/{role}/action/applied"])]
        steps = list(rd.messages([control_topic(role)]))
        ctl = [m.log_time_ns for m in steps]
        pointed = []
        for m in steps:
            t = m.data["applied_time"]
            ns = t["sec"] * 1_000_000_000 + t["nanosec"]
            if ns:
                pointed.append(ns)
        if sorted(cmd) != sorted(ctl):
            out.append(f"{role}: {len(cmd)} commanded, {len(ctl)} control steps")
        if sorted(app) != sorted(pointed):
            out.append(f"{role}: {len(app)} applied, {len(pointed)} control steps with an applied time")
    channels, streamed = {}, set()
    with open(path, "rb") as f:
        for rec in StreamReader(f, emit_chunks=False).records:
            kind = type(rec).__name__
            if kind == "Channel":
                channels[rec.id] = rec.topic
            elif kind == "Message":
                streamed.add((channels[rec.channel_id], rec.sequence))
    lost = streamed - {(m.topic, m.sequence) for m in rd.messages(decode=False)}
    if lost:
        out.append(f"{len(lost)} messages on disk the indexed read does not see")
    return out


WATCH = (
    "rplat/station/loop.py",
    "rplat/data/session.py",
    "rplat/adapters/mcap_io.py",
    "rplat/stop_signals.py",
    "mcap/writer.py",
    "mcap/records.py",
    "mcap/data_stream.py",
)
#: in loop.py, only the guarded write path: the guard and the tick's records
LOOP_PATH = {"call", "fail", "_fail", "__getattr__", "_record_step", "_event", "on_system0_event"}
RECORD_STEP = ControlLoop._record_step.__code__
GUARD_CALL = _GuardedWriter.call.__code__


def _op(frame):
    """The guarded write in progress at ``frame`` (the guard's ``name``), or None (the tick's record hold)."""
    while frame is not None:
        if frame.f_code is GUARD_CALL:
            return frame.f_locals.get("name")
        frame = frame.f_back
    return None


class _Sweep:
    """Lists the line events on the guarded write path of one tick (from the first ``_record_step`` of the open
    episode to the next), each keyed by line, whether a hold was in place, and which guarded write it belongs to.
    With ``at`` (such a key) it sends a real SIGINT at that key's first event."""

    def __init__(self, at=None):
        self.at, self.window, self.lines, self.where, self.held = at, 0, [], None, None

    def __call__(self, frame, event, arg):
        code = frame.f_code
        if code is RECORD_STEP:
            if self.window == 0 and frame.f_locals["self"].w.raw._episode is not None:
                self.window = 1
            elif self.window == 1:
                self.window = 2
        if self.window != 1 or not code.co_filename.endswith(WATCH):
            return None
        if code.co_filename.endswith("loop.py") and code.co_name not in LOOP_PATH:
            return None
        return self._line

    def _line(self, frame, event, arg):
        if self.window != 1:
            return None
        if event == "line":
            held = stop_signals.holding()
            key = (
                f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}",
                "held" if held else "unheld",
                _op(frame),
            )
            self.lines.append(key)
            if key == self.at:
                self.window, self.where, self.held = 2, key, held
                os.kill(os.getpid(), signal.SIGINT)
                return None
        return self._line


def _swept_run(home, at):
    reset_stations()
    p = Platform.ephemeral(home)
    tr = _Sweep(at)
    sys.settrace(tr)
    try:
        try:
            collect(p)
            verdict = "finished"
        except SessionInterrupted as e:
            verdict = e.result.file_state
        except KeyboardInterrupt as e:
            verdict = f"KeyboardInterrupt {e}"
    finally:
        sys.settrace(None)
    report = []
    index_pending(p, report)  # a catch-up must not index what the run refused either
    idx = Index(p.home / "index")
    bad = []
    for r in idx.rows("session"):
        path = p.home / r["raw_log_key"]
        why = recording_problem(path)
        missing = _missing_data(path)
        if why is not None or missing:
            bad.append((tr.where, verdict, why, missing))
    return tr, verdict, len(idx.rows("session")), bad


def test_a_ctrl_c_at_every_line_of_the_guarded_write_path_never_indexes_a_file_missing_data(tmp_path):
    count = _swept_run(tmp_path / "count", None)[0]
    assert count.window == 2 and len(count.lines) > 100, (count.window, len(count.lines))
    points = list(dict.fromkeys(count.lines))  # every distinct key, in the order the tick first reaches it
    by_file, by_op = {}, {}
    for line, _, op in points:
        by_file[line.split(":")[0]] = by_file.get(line.split(":")[0], 0) + 1
        by_op[str(op)] = by_op.get(str(op), 0) + 1
    bad, indexed, refused, held, unheld, unfired, retried = [], 0, 0, 0, 0, [], 0
    t0 = time.monotonic()
    for i, at in enumerate(points):
        for attempt in range(3):  # a run that took another path (a watchdog trip on a slow machine) is run again
            tr, verdict, n_indexed, b = _swept_run(tmp_path / f"s{i}.{attempt}", at)
            bad += b
            if tr.where is not None:
                break
            retried += 1
        else:
            unfired.append(at)
            continue
        held += bool(tr.held)
        unheld += not tr.held
        indexed += n_indexed > 0
        refused += n_indexed == 0
    print(
        f"\nsweep: {len(points)} points (line, hold or not, guarded write) on one tick's guarded write path "
        f"({len(count.lines)} line events; by file {', '.join(f'{k} {v}' for k, v in sorted(by_file.items()))}; "
        f"by write {', '.join(f'{k} {v}' for k, v in sorted(by_op.items()))}); {held} landed inside a hold, {unheld} "
        f"before or after one; {indexed} runs indexed a file, {refused} indexed none; {len(bad)} indexed files "
        f"missing data; {retried} reruns; {time.monotonic() - t0:.1f} s, load average {os.getloadavg()[0]:.2f}"
    )
    assert bad == [], bad[:5]
    assert unfired == [], unfired
    assert held > 0 and unheld > 0 and indexed > 0


def test_a_ctrl_c_on_the_markers_first_line_is_held_through_it_and_latches_the_station(tmp_path):
    """The marker is a guarded write too: a Ctrl-C on its first line latches at once and lands after it, so the
    file is whole and indexed. The ``stop_latch`` event comes after the marker: refused, listed, not in the file."""
    p = Platform.ephemeral(tmp_path / "home")
    code = SessionWriter.mark_whole.__code__
    hit = []

    def trace(frame, event, arg):
        if event == "line" and frame.f_code is code and not hit:
            hit.append(frame.f_lineno)
            os.kill(os.getpid(), signal.SIGINT)
        return trace

    sys.settrace(trace)
    try:
        with pytest.raises(SessionInterrupted) as got:
            collect(p)
    finally:
        sys.settrace(None)
    assert hit
    out = got.value.result
    assert out.file_state == FILE_INDEXED
    types = [e["type"] for e in SessionReader(out.path).events()]
    assert WHOLE in types and "stop_latch" not in types[types.index(WHOLE) :]
    assert "refused after the recording was marked whole (not in the file): event stop_latch" in out.stopped
    assert _missing_data(out.path) == []


# ---------------------------------------------------------------- 3. never seal a file that has a problem (Grok)


def _stream_read(path):
    """(topic, sequence) of every message a stream read of the file finds, torn tail and all."""
    channels, found = {}, set()
    with open(path, "rb") as f:
        try:
            for rec in StreamReader(f, emit_chunks=False).records:
                kind = type(rec).__name__
                if kind == "Channel":
                    channels[rec.id] = rec.topic
                elif kind == "Message":
                    found.add((channels[rec.channel_id], rec.sequence))
        except EndOfFile:
            pass
    return found


def _kept(path):
    """What a reader of the file will ever get: the sealed file's indexed read, or for a file left unsealed, its
    recovered copy. None when neither is possible."""
    if SessionReader(path).sealed:
        return {(m.topic, m.sequence) for m in SessionReader(path).messages(decode=False)}, "sealed"
    try:
        rec = recover_unsealed(path)
    except Exception as e:  # noqa: BLE001
        return None, f"unsealed and not recoverable: {type(e).__name__}: {e}"
    return {(m.topic, m.sequence) for m in SessionReader(rec.path).messages(decode=False)}, "recovered"


def test_a_chunk_close_that_fails_after_its_chunk_reached_the_file_is_never_sealed_over(tmp_path):
    """Grok's probe: ENOSPC on the message index right after a commit's chunk record is in the file."""
    t = [1_000_000_000]
    w = SessionWriter(
        tmp_path / "o.mcap",
        _meta(),
        clock_ns=lambda: t[0],
        commit_wait_s=10.0,
        chunk_seconds=100.0,
        chunk_bytes=1 << 30,
    )
    w.add_arm("follower", ["elbow"], 50.0)
    w.begin_episode(new_id("ep"), source="sim", t_ns=t[0])
    acked = []
    for i in range(4):
        t[0] += 20_000_000
        acked.append(("/arm/follower/joint_states", w.joint_states("follower", t[0], [0.1 * i])))
    t[0] += 20_000_000
    w.end_episode("finished", t_ns=t[0])
    t[0] += 20_000_000_000
    blob, real = w._fw._f, w._fw._f.write
    phase = {"header": False, "payload": False, "failed": False}

    def write(data):
        if phase["payload"] and not phase["failed"]:
            phase["failed"] = True
            raise OSError(28, "No space left on device")
        n = real(data)
        if phase["header"] and not phase["payload"]:
            phase["payload"] = True
        elif not phase["header"] and data[:1] == b"\x06":
            phase["header"] = True
        return n

    blob.write = write
    with pytest.raises(OSError):
        w.poll()
    blob.write = real
    assert phase["failed"] and w.problem is not None
    assert w._pending is not None and not w.committed  # the commit never became durable: not done
    with pytest.raises(SessionError):
        w.mark_whole({"episodes": 1})
    w.close()
    assert not SessionReader(w.path).sealed and "left unsealed" in w.left_unsealed
    kept, how = _kept(w.path)
    assert how == "recovered" and [a for a in acked if a not in kept] == []


def _fault_run(path, at):
    """A two episode session driven the way the loop drives it (through the guard) and ended the way a run ends
    (``end_session``), with the ``at``-th file write, flush or fsync after setup failing with ENOSPC. Returns the
    writes the run was told succeeded, the writer and the run's verdict."""
    t = [1_000_000_000]
    w = SessionWriter(path, _meta(), clock_ns=lambda: t[0], commit_wait_s=0.05, chunk_seconds=0.1)
    g = _GuardedWriter(w, lambda: t[0])
    g.call("add_arm", "follower", ["a", "b"], 30.0)
    g.call("add_camera", "cam", 30.0)
    n, hit = [0], []
    blob = w._fw._f
    real = {"write": blob.write, "flush": blob.flush}
    real_fsync = mcap_io.os.fsync

    def faulty(name, fn):
        def call(*a):
            n[0] += 1
            if n[0] == at:
                hit.append(name)
                raise OSError(28, f"No space left on device (injected in {name})")
            return fn(*a)

        return call

    blob.write, blob.flush = faulty("write", real["write"]), faulty("flush", real["flush"])
    mcap_io.os.fsync = faulty("fsync", real_fsync)

    class Loop:
        def close(self):
            return CloseResult([], g.failure)

        def mark_whole(self, interrupted=False):
            return g.failure is None and g.call("event", WHOLE, {"episodes": 2}, t_ns=t[0])[0]

    acked = []

    def put(topic, fn, *a, **kw):
        try:
            ok, seq = g.call(fn, *a, **kw)
        except RecordingFailed:
            return
        if ok and seq is not None:
            acked.append((topic, seq))

    try:
        put("/session/events", "event", "clock_sync", {"offset_ns": 0}, t_ns=t[0])
        for _ in range(2):
            put(None, "begin_episode", new_id("ep"), source="sim", t_ns=t[0])
            for k in range(8):
                t[0] += 33_000_000
                put("/arm/follower/joint_states", "joint_states", "follower", t[0], [0.1 * k, 0.2])
                put("/camera/cam/image/compressed", "image", "cam", t[0], b"\xff\xd8" + bytes(200))
                put("/arm/follower/action/commanded", "action_commanded", "follower", t[0], [0.1, 0.2])
                put(
                    "/arm/follower/control_step",
                    "control_step",
                    "follower",
                    t[0],
                    k,
                    control_source="human",
                    takeover_phase="none",
                )
            put(None, "end_episode", "finished", t_ns=t[0])
            t[0] += 33_000_000
            put("/arm/follower/joint_states", "joint_states", "follower", t[0], [0.0, 0.0])
            put("/camera/cam/image/compressed", "image", "cam", t[0], b"\xff\xd8" + bytes(200))
            with contextlib.suppress(RecordingFailed):
                g.call("poll")
        ended = end_session(Loop(), w, path, [])
    finally:
        blob.write, blob.flush = real["write"], real["flush"]
        mcap_io.os.fsync = real_fsync
    if not w._closed:
        w.abandon()
    return acked, w, ended, n[0], hit


def test_a_full_disk_at_any_file_write_never_loses_a_written_sample(tmp_path):
    """Every write, flush and fsync the library and writer make after setup (chunk closes, commits, the marker and
    the seal) fails in turn. Each sample written to the file survives, in the sealed file or in the recovery of
    the file left unsealed, never in neither; a file is never sealed over a problem; and every commit the writer
    counts as done is in what survives. (A sample still in the chunk whose close the disk refused never reached
    the file: it is counted, not lost by the writer.)"""
    total = _fault_run(tmp_path / "count.mcap", 0)[3]
    assert total > 20
    bad, sealed, recovered, kinds, never = [], 0, 0, {}, 0
    for at in range(1, total + 1):
        acked, w, ended, _, hit = _fault_run(tmp_path / f"f{at}.mcap", at)
        if not hit:
            continue
        kinds[hit[0]] = kinds.get(hit[0], 0) + 1
        kept, how = _kept(w.path)
        if kept is None:
            bad.append((at, hit, how))
            continue
        sealed += how == "sealed"
        recovered += how == "recovered"
        if how == "sealed" and w.problem is not None:
            bad.append((at, hit, f"sealed over a problem: {w.problem}"))
        on_disk = _stream_read(w.path)  # the bytes in the file, chunk by chunk, footer or not
        never += len([a for a in acked if a not in on_disk])  # the full disk took them before they got there
        lost = [a for a in acked if a in on_disk and a not in kept]
        if lost:
            bad.append((at, hit, how, f"{len(lost)} written samples lost", lost[:3]))
        done = {e for *_, e in w._committed}
        rd = SessionReader(w.path if how == "sealed" else recovered_path(w.path))
        commits = {e["episode_id"] for e in rd.events() if e["type"] == "episode_commit"}
        if done - commits:
            bad.append((at, hit, how, f"commits counted done but not kept: {sorted(done - commits)}"))
        if ended.indexable and how != "sealed":
            bad.append((at, hit, "indexable but not sealed"))
    print(
        f"\nfault sweep: {total} file writes, flushes and fsyncs after setup, each failed once "
        f"({', '.join(f'{k} {v}' for k, v in sorted(kinds.items()))}): {sealed} sealed, {recovered} left unsealed "
        f"and recovered, {len(bad)} bad; {never} samples acked into a chunk the full disk refused (never on disk)"
    )
    assert bad == [], bad[:5]
    assert recovered > 0
