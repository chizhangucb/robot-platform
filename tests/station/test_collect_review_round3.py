"""A07 round 3 review: a recording is indexable only if every write into it succeeded and none was interrupted.

Three blockers, one root: the file could be marked whole, or sealed and indexed, after a write failed or was cut
short. Codex: a write after ``recording_complete`` reached the file (or failed) and a catch-up indexed what the run
called failed. Live lane: a Ctrl-C inside a block save dropped a chunk from the index and the run still marked the
file whole. Grok: a failed commit was dropped from pending, so the seal retry wrote no commit and the run indexed it.
Each test here failed before the fix; the sweep sends a real Ctrl-C at hundreds of points through the writer.
"""

import os
import signal
import sys
import threading

import mcap.writer as mcap_writer
import pytest
from mcap.stream_reader import StreamReader

from rplat.adapters.mcap_io import FileWriter
from rplat.data.index import Index
from rplat.data.session import (
    WHOLE,
    MarkedWhole,
    SessionError,
    SessionMeta,
    SessionReader,
    SessionWriter,
)
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import new_id
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring
from rplat.station.loop import (
    FILE_FAILED,
    FILE_INDEXED,
    CloseResult,
    ControlLoop,
    RecordingFailed,
    SessionInterrupted,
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


def _pending_writer(path):
    """A writer with one ended episode still waiting for its commit (a camera that has not caught up)."""
    t = [1_000_000_000]
    w = SessionWriter(path, _meta(path.stem), clock_ns=lambda: t[0], commit_wait_s=10.0)
    w.add_camera("cam_top", 30.0)
    w.begin_episode(new_id("ep"), source="sim", t_ns=t[0])
    t[0] = 2_000_000_000
    w.end_episode("finished", t_ns=t[0])
    t[0] = 3_000_000_000
    assert w._pending is not None
    return w


class _Loop:
    """What ``end_session`` needs of a loop that closed cleanly: the marker goes through the writer."""

    def __init__(self, w):
        self.w = w

    def close(self):
        return CloseResult()

    def mark_whole(self, interrupted=False):
        return self.w.problem is None and self.w.mark_whole({"episodes": 1}) is not None


def _missing(path):
    """(topic, sequence) of every message a stream read of the file finds that the indexed read does not: data
    that was written but that no reader of the sealed file will ever see."""
    channels, streamed = {}, set()
    with open(path, "rb") as f:
        for rec in StreamReader(f, emit_chunks=False).records:
            kind = type(rec).__name__
            if kind == "Channel":
                channels[rec.id] = rec.topic
            elif kind == "Message":
                streamed.add((channels[rec.channel_id], rec.sequence))
    seen = {(m.topic, m.sequence) for m in SessionReader(path).messages(decode=False)}
    return streamed - seen


# ---------------------------------------------------------------- Codex: nothing writes after the marker


def test_a_write_after_the_marker_is_refused_and_the_run_and_catch_up_agree(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    event = SessionWriter.event
    loop_event = ControlLoop._event
    reached = []

    def failing_event(self, typ, *a, **kw):
        if typ in ("stop_latch", "record_failed"):
            reached.append(typ)
            raise OSError("injected disk write error")
        return event(self, typ, *a, **kw)

    stops: list[threading.Thread] = []
    mark_whole = ControlLoop.mark_whole

    def event_then_stop(self, typ, *a, **kw):
        out = loop_event(self, typ, *a, **kw)
        if typ == WHOLE:  # a stop on another thread, right after the marker and before the seal
            th = threading.Thread(target=lambda: self.on_system0_event({"type": "stop_latch_set", "reason": "op"}))
            th.start()
            stops.append(th)
        return out

    def mark_whole_then_wait(self, *a, **kw):
        # mark_whole holds the writer's lock through its last check and the marker, so the stop's write waits for
        # it: joined once it returns (still before the seal), never inside it (a 5 s wait, then a race)
        try:
            return mark_whole(self, *a, **kw)
        finally:
            for th in stops:
                th.join(5)
                assert not th.is_alive()

    monkeypatch.setattr(ControlLoop, "_event", event_then_stop)
    monkeypatch.setattr(ControlLoop, "mark_whole", mark_whole_then_wait)
    monkeypatch.setattr(SessionWriter, "event", failing_event)
    out = collect(p)
    monkeypatch.undo()
    assert reached == []  # refused before the file: the stop event after the marker never reached the writer's I/O
    types = [e["type"] for e in SessionReader(out.path).events()]
    assert types.count(WHOLE) == 1 and "stop_latch" not in types
    assert out.file_state == FILE_INDEXED  # the file is whole: the refused write came after the marker
    assert "refused after the recording was marked whole" in (out.stopped or "")  # and it is reported
    assert "event stop_latch" in out.stopped
    assert index_pending(p) == []  # catch-up agrees with the run


def test_the_writer_refuses_and_lists_every_data_write_after_the_marker(tmp_path):
    w = SessionWriter(tmp_path / "s.mcap", _meta(), clock_ns=lambda: 2_000_000_000)
    w.add_arm("follower", ["a"], 30.0)
    w.mark_whole({"episodes": 0})
    for write in (
        lambda: w.event("stop_latch", {}),
        lambda: w.joint_states("follower", 3, [0.0]),
        lambda: w.begin_episode(new_id("ep"), source="sim"),
        lambda: w.mark_whole({}),
        lambda: w.add_camera("cam", 30.0),
    ):
        with pytest.raises(MarkedWhole):
            write()
    assert w.refused == [
        "event stop_latch",
        "/arm/follower/joint_states",
        "episode_start",
        "add_stream /camera/cam/image/compressed",
    ]
    w.close()
    assert recording_problem(w.path) is None and w.problem is None


def test_the_guard_takes_a_refused_write_as_no_failure(tmp_path):
    w = SessionWriter(tmp_path / "s.mcap", _meta(), clock_ns=lambda: 2_000_000_000)
    g = _GuardedWriter(w, lambda: 2_000_000_000)
    g.mark_whole({})
    assert g.call("event", "stop_latch", {}) == (False, None) and g.failure is None
    w.close()


# ---------------------------------------------------------------- Live lane: Ctrl-C inside a block save


def test_a_ctrl_c_inside_a_block_save_lands_after_it_and_no_indexed_data_is_lost(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    real = mcap_writer.ChunkIndex
    n = []

    def chunk_index(*a, **kw):  # the chunk is on disk, not yet in the chunk index
        n.append(1)
        if len(n) == 3:
            os.kill(os.getpid(), signal.SIGINT)
        return real(*a, **kw)

    monkeypatch.setattr(mcap_writer, "ChunkIndex", chunk_index)
    with pytest.raises(SessionInterrupted) as got:
        collect(p, episode_s=2.0)
    monkeypatch.undo()
    out = got.value.result
    assert len(n) >= 3
    assert out.file_state == FILE_INDEXED  # the save finished before the Ctrl-C landed: the file is whole
    assert _missing(out.path) == set()
    eps = Index(p.home / "index").episodes(out.session_id)
    assert eps and all("incomplete" not in e.validity_flags for e in eps)


@pytest.mark.parametrize("where", ["close_chunk", "add"])
def test_an_interrupt_inside_a_write_is_a_problem_and_the_file_is_never_marked_whole(tmp_path, monkeypatch, where):
    p = Platform.ephemeral(tmp_path / "home")
    real = getattr(FileWriter, where)
    n = []

    # the 300th message lands after the arm moved: a cut during setup drops the file instead (S3, CHI-1004)
    at = 2 if where == "close_chunk" else 300

    def cut(self, *a, **kw):  # cut short from inside (not a SIGINT, which is held): the write may be half done
        n.append(1)
        if len(n) == at:
            raise KeyboardInterrupt()
        return real(self, *a, **kw)

    monkeypatch.setattr(FileWriter, where, cut)
    with pytest.raises(SessionInterrupted) as got:
        collect(p, episode_s=2.0)
    monkeypatch.undo()
    out = got.value.result
    assert out.file_state == FILE_FAILED and not Index(p.home / "index").sessions()
    assert WHOLE not in {e["type"] for e in SessionReader(out.path).events()}
    report = []
    assert index_pending(p, report) == [] and len(report) == 1  # catch-up skips it by name


# ---------------------------------------------------------------- Grok: a failed commit stays pending


def _boom_with_sigint(monkeypatch, calls):
    real = SessionWriter._write_commit_record

    def boom(self, *a, **k):
        calls.append(1)
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGINT)  # held: it lands as a KeyboardInterrupt once the write call ends
            raise OSError(5, "Input/output error")
        return real(self, *a, **k)

    monkeypatch.setattr(SessionWriter, "_write_commit_record", boom)


def test_a_failed_commit_under_a_held_ctrl_c_is_kept_and_never_marked_whole(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    path = p.home / "sessions" / f"{new_id('ses')}.mcap"
    path.parent.mkdir(parents=True)
    w = _pending_writer(path)
    calls = []
    _boom_with_sigint(monkeypatch, calls)
    with pytest.raises(KeyboardInterrupt) as got:
        w.event(WHOLE, {"episodes": 1})  # the marker commits every episode first
    assert isinstance(got.value.__context__, OSError)
    assert w._pending is not None and "OSError" in w.problem and not w.whole  # kept, not hidden by the Ctrl-C
    ended = end_session(_Loop(w), w, path, [])
    monkeypatch.undo()
    assert len(calls) == 1  # the seal added nothing: no second commit
    # round 4 (Grok): never sealed with a problem; left unsealed, so recovery keeps every sample written
    assert not ended.sealed and not ended.indexable and ended.left_unsealed and ended.failed
    types = [e["type"] for e in SessionReader(path).events()]
    assert WHOLE not in types and "episode_commit" not in types
    report = []
    assert index_pending(p, report) == [] and "not sealed" in report[0]


def test_a_failed_commit_in_the_seal_is_kept_and_the_retry_adds_nothing(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    path = p.home / "sessions" / f"{new_id('ses')}.mcap"
    path.parent.mkdir(parents=True)
    w = _pending_writer(path)
    calls = []
    _boom_with_sigint(monkeypatch, calls)

    class Loop(_Loop):
        def mark_whole(self, interrupted=False):
            return True  # a loop that says whole without the writer: the writer's own word still decides

    ended = end_session(Loop(w), w, path, [])
    monkeypatch.undo()
    assert len(calls) == 1 and w._pending is not None and "OSError" in w.problem
    assert isinstance(ended.interrupt, KeyboardInterrupt) and not ended.indexable
    assert any("Input/output error" in x for x in ended.problems)
    assert "episode_commit" not in [e["type"] for e in SessionReader(path).events()]
    assert index_pending(p) == []


def test_catch_up_skips_a_sealed_whole_file_missing_a_commit(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    path = p.home / "sessions" / f"{new_id('ses')}.mcap"
    path.parent.mkdir(parents=True)
    w = _pending_writer(path)
    monkeypatch.setattr(SessionWriter, "_commit", lambda self, pend, session_end=False: None)  # a lost commit
    w.mark_whole({"episodes": 1})
    w.close()
    monkeypatch.undo()
    why = recording_problem(path)
    assert why is not None and "0 episode_commit records for 1 episode_start" in why
    report = []
    assert index_pending(p, report) == [] and path.name in report[0]


def test_a_failed_marker_write_leaves_the_file_unsealed(tmp_path, monkeypatch):
    path = tmp_path / "m.mcap"
    w = SessionWriter(path, _meta(), clock_ns=lambda: 2_000_000_000)
    w.event("clock_sync", {})
    real = FileWriter.close_chunk
    monkeypatch.setattr(FileWriter, "close_chunk", lambda self: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        w.mark_whole({})
    monkeypatch.setattr(FileWriter, "close_chunk", real)
    assert w.whole and "disk full" in w.problem
    with pytest.raises(SessionError, match="not sealing"):
        w.close()  # the marker may be in the chunk buffer: sealing it would let a catch-up index it
    assert not SessionReader(path).sealed and recording_problem(path) is not None
    w.abandon()


def test_a_failure_the_guard_saw_marks_the_writer_too(tmp_path):
    w = SessionWriter(tmp_path / "g.mcap", _meta(), clock_ns=lambda: 2_000_000_000)
    g = _GuardedWriter(w, lambda: 2_000_000_000)
    with pytest.raises(RecordingFailed):
        g.joint_states("nobody", 1, [0.0])  # not registered: the guard fails the recording
    assert w.problem is not None
    with pytest.raises(SessionError, match="not marking"):
        w.mark_whole({})
    w.close()


# ---------------------------------------------------------------- the sweep: a real Ctrl-C at many points


WATCH = (
    "rplat/data/session.py",
    "rplat/adapters/mcap_io.py",
    "mcap/writer.py",
    "mcap/records.py",
    "mcap/data_stream.py",
)


class _Tracer:
    """Counts line events in the writer and the mcap library (main thread) and sends a real SIGINT at line ``at``."""

    def __init__(self, at):
        self.at, self.n, self.on, self.where, self.held = at, 0, True, None, False

    def __call__(self, frame, event, arg):
        if not self.on or not frame.f_code.co_filename.endswith(WATCH):
            return None
        return self._line

    def _line(self, frame, event, arg):
        if event == "line" and self.on:
            self.n += 1
            if self.n == self.at:
                self.on = False
                self.where = f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}"
                self.held = signal.getsignal(signal.SIGINT) is not signal.default_int_handler
                os.kill(os.getpid(), signal.SIGINT)
        return self._line


def _one_run(path, at):
    """A small two episode session written the way the loop writes it (through the guard), then ended the way a
    run ends (``end_session``), with a real Ctrl-C at line ``at`` of the writer code. Returns the run's verdict and
    every write the run was told succeeded."""
    t = [1_000_000_000]
    w = SessionWriter(path, _meta(path.stem), clock_ns=lambda: t[0], commit_wait_s=0.05, chunk_seconds=0.1)
    g = _GuardedWriter(w, lambda: t[0])

    class Loop:
        def close(self):
            return CloseResult([], g.failure)

        def mark_whole(self, interrupted=False):
            return g.failure is None and g.call("event", WHOLE, {"episodes": 2}, t_ns=t[0])[0]

    acked = []

    def put(topic, fn, *a, **kw):
        ok, seq = g.call(fn, *a, **kw)
        if ok and seq is not None:
            acked.append((topic, seq))

    tr = _Tracer(at)
    sys.settrace(tr)
    try:
        put(None, "add_arm", "follower", ["a", "b"], 30.0)
        put(None, "add_camera", "cam", 30.0)
        put("/session/events", "event", "clock_sync", {"offset_ns": 0}, t_ns=t[0])
        for _ in range(2):
            put("/session/events", "begin_episode", new_id("ep"), source="sim", t_ns=t[0])
            for k in range(12):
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
            put("/session/events", "end_episode", "finished", t_ns=t[0])
            t[0] += 33_000_000
            put("/arm/follower/joint_states", "joint_states", "follower", t[0], [0.0, 0.0])
            put("/camera/cam/image/compressed", "image", "cam", t[0], b"\xff\xd8" + bytes(200))
            g.call("poll")
    except KeyboardInterrupt:
        pass
    try:
        ended = end_session(Loop(), w, path, [])
    except KeyboardInterrupt:  # landed outside every step: the run would re-raise it after this
        ended = end_session(Loop(), w, path, [])
    finally:
        sys.settrace(None)
    if not w._closed:
        w.abandon()
    return ended, acked, tr


def test_a_ctrl_c_anywhere_in_the_writer_never_leaves_an_indexed_file_missing_written_data(tmp_path):
    total = _one_run(tmp_path / "count.mcap", 10**12)[2].n
    assert total > 3_000
    points = list(range(1, total, max(1, total // 330)))
    assert len(points) >= 300
    bad, indexable, refused, held = [], 0, 0, 0
    for i, at in enumerate(points):
        path = tmp_path / f"s{i}.mcap"
        ended, acked, tr = _one_run(path, at)
        held += tr.held
        try:
            why = recording_problem(path)
            if ended.indexable:
                indexable += 1
                got = {(m.topic, m.sequence) for m in SessionReader(path).messages(decode=False)}
                lost = [a for a in acked if a not in got] + sorted(_missing(path))
                if why is not None or lost:
                    bad.append((at, tr.where, why, lost[:3]))
            else:
                refused += 1
                if ended.sealed and why is None:  # a catch-up would index what the run refused
                    bad.append((at, tr.where, "run refused, catch-up would index", ended.problems))
        except Exception as e:  # noqa: BLE001 - an indexable file that cannot be read back is a bad point too
            bad.append((at, tr.where, f"{type(e).__name__}: {e}"))
    print(
        f"sweep: {len(points)} Ctrl-C points ({held} landed inside a held write), {indexable} indexable, "
        f"{refused} refused, {len(bad)} bad"
    )
    assert bad == [], bad[:5]
    assert indexable > 0 and held > 0
