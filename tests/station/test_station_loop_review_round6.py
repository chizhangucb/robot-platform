"""PR 26 review round 6 (Codex): once the recording has failed nothing else reaches the file, from any thread; a
marker counts as written only when it was; a failure in finalisation ends the episode through the hold path; a
failed or unsealed recording is never indexed; close and reset wait one deadline."""

import dataclasses
import sys
import threading

import numpy as np
import pytest
from loop_kit import Counting, rig
from test_station_executor import inp

import rplat.station.executor as executor_module
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.data.session import SessionReader, SessionWriter
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import PredictedFrame, PredictedStates, Session
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.executor import PolicyError
from rplat.station.loop import RecordingFailed, run_sim_session


@pytest.fixture(autouse=True)
def clean():
    reset_stations()
    switch = sys.getswitchinterval()
    yield
    sys.setswitchinterval(switch)
    reset_stations()


def events(r, kind=None):
    return [e for e in r.read().events() if kind is None or e["type"] == kind]


class Futures(Counting):
    CAPABILITIES = Counting.CAPABILITIES | {"predicted_futures"}

    def infer(self, x):
        ch = super().infer(x)
        return ch.model_copy(
            update={
                "predicted_states": PredictedStates(names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data),
                "predicted_frames": (PredictedFrame(role="review_cam", offset=0, format="jpeg", data=b"image"),),
            }
        )


def pending(r):
    """A call whose reply runs only when the test says so."""
    ex = r.loop.executor
    jobs = []

    class Worker:
        def is_alive(self):
            return True

        def join(self, timeout):
            pass

    class Jobs:
        def put(self, item, timeout=None):
            if item is not None:
                jobs.append(item)

    ex._threaded, ex._worker, ex._jobs = True, Worker(), Jobs()
    ex._reset_timeout = 0
    ex.wait = lambda timeout: ex._in_flight is None
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=0)
    call = ex.request(inp(ex.policy), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=())
    return ex, call, jobs


# ---------------------------------------------------------------- 1. one lock for the check and the write


@pytest.mark.parametrize("part", ["chunk", "predicted_states", "predicted_frame"])
@pytest.mark.parametrize("accepted", [False, True])
def test_reply_parts_form_an_ordered_prefix_without_retries(tmp_path, part, accepted):
    p = Futures()
    r = rig(tmp_path, p)
    ex = r.loop.executor
    ex.frame_roles = frozenset({"review_cam"})
    r.writer.add_stream("/policy/predicted/review_cam/image", kind="predicted_image", role="review_cam")
    calls = []
    for _ in range(3):
        calls.append(ex.request(inp(p), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=()))
        r.clock.sleep_until(r.clock.mono_ns() + 20_000_000)
    trace = []
    parts = ["chunk", "predicted_states", "predicted_frame"]
    for name in parts:
        original = getattr(r.writer, name)

        def observed(*a, _name=name, _original=original, **kw):
            item = (kw["policy_call_id"], _name)
            trace.append(item)
            if item == (calls[1].call_id, part):
                if accepted:
                    _original(*a, **kw)
                raise OSError("ordered fault")
            return _original(*a, **kw)

        setattr(r.writer, name, observed)
    closed = r.loop.close()
    r.loop.close()
    r.writer.close()
    expected = [(c.call_id, name) for c in calls for name in parts]
    fault = expected.index((calls[1].call_id, part))
    assert trace == expected[: fault + 1] and len(trace) == len(set(trace))
    assert closed.record_failure["part"] == part
    topic = {
        "/policy/chunk": "chunk",
        "/policy/predicted_states": "predicted_states",
        "/policy/predicted/review_cam/image": "predicted_frame",
    }
    actual = [(m.data["policy_call_id"], topic[m.topic]) for m in r.read().messages() if m.topic in topic]
    assert actual == expected[: fault + int(accepted)]
    assert len(events(r, "record_failed")) == 1


def test_a_system0_event_in_progress_finishes_before_the_failure_and_nothing_follows_record_failed(tmp_path):
    # the reviewer's probe paused a System 0 event inside the write; with the check and the write under one lock,
    # the failing write waits for it, so the event lands before record_failed, never after
    r = rig(tmp_path, Counting())
    entered, release = threading.Event(), threading.Event()
    event = r.writer.event

    def scheduled_event(kind, *a, **kw):
        if kind == "stop_latch":
            entered.set()
            assert release.wait(3)
        return event(kind, *a, **kw)

    r.writer.event = scheduled_event

    def failed_chunk(*a, **kw):
        raise OSError("disk fault")

    r.writer.chunk = failed_chunk
    latch = threading.Thread(target=r.s0.latch.set, args=("operator stop during recording",))
    latch.start()
    raised = []

    def write():
        try:
            r.loop.w.chunk(0)
        except RecordingFailed as e:
            raised.append(e)

    try:
        assert entered.wait(1)
        writer = threading.Thread(target=write)
        writer.start()
        writer.join(0.1)
        assert writer.is_alive()  # waits on the lock the paused event holds
        release.set()
        latch.join(1)
        writer.join(1)
        assert raised and r.loop.w.failure is not None
        r.loop.close()
        r.writer.close()
        # write order (sequence): the latch stamps its own clock, so log times are not comparable in this rig
        kinds = [e["type"] for e in sorted(events(r), key=lambda e: e["sequence"])]
        assert kinds.index("stop_latch") < kinds.index("record_failed")
        assert kinds[kinds.index("record_failed") + 1 :] == []
    finally:
        release.set()
        latch.join(1)
        r.writer.close()


def test_a_system0_event_after_the_failure_never_reaches_the_file(tmp_path):
    r = rig(tmp_path, Counting())

    def failed_chunk(*a, **kw):
        raise OSError("disk fault")

    r.writer.chunk = failed_chunk
    with pytest.raises(RecordingFailed):
        r.loop.w.chunk(0)
    t = threading.Thread(target=r.s0.latch.set, args=("operator stop after the failure",))
    t.start()
    t.join(1)
    r.loop.close()
    r.writer.close()
    kinds = [e["type"] for e in sorted(events(r), key=lambda e: e["sequence"])]
    assert "stop_latch" not in kinds and kinds[-1] == "record_failed"


# ---------------------------------------------------------------- 2. a marker counts only when written


def test_close_reports_a_marker_suppressed_by_an_earlier_recording_failure(tmp_path):
    r = rig(tmp_path, Counting())
    ex, call, _ = pending(r)
    original = r.writer.chunk
    r.writer.chunk = lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full"))
    with pytest.raises(RecordingFailed):
        r.loop.w.chunk(0, policy_call_id="previous")
    result = r.loop.close()
    r.writer.chunk = original
    r.writer.close()
    assert call.call_id in result.abandoned
    assert not events(r, "call_abandoned")


def test_repeated_close_keeps_a_failed_marker_in_the_close_result(tmp_path):
    r = rig(tmp_path, Counting())
    ex, call, _ = pending(r)
    original = r.writer.event

    def event(kind, *a, **kw):
        if kind == "call_abandoned":
            raise OSError("marker write failed")
        return original(kind, *a, **kw)

    r.writer.event = event
    first = r.loop.close()
    second = r.loop.close()
    r.writer.event = original
    r.writer.close()
    assert first.abandoned == second.abandoned == [call.call_id]


def test_a_problem_write_failure_does_not_hide_the_pending_abandonment_marker(tmp_path):
    r = rig(tmp_path, Counting())
    ex, call, _ = pending(r)
    ex._problems.append({"what": "latency", "policy_call_id": call.call_id, "error": "ValueError: invalid latency"})
    original = r.writer.event

    def event(kind, *a, **kw):
        if kind == "policy_call_problem":
            raise OSError("problem event write failed")
        return original(kind, *a, **kw)

    r.writer.event = event
    result = r.loop.close()
    r.writer.event = original
    r.writer.close()
    assert call.call_id in result.abandoned


def test_a_reply_after_the_abandonment_marker_is_dropped_and_the_marker_written_once(tmp_path):
    r = rig(tmp_path, Counting())
    ex, call, jobs = pending(r)
    first = r.loop.close()
    assert call.abandoned
    ex._run(*jobs[0])
    second = r.loop.close()
    r.writer.close()
    markers = [e["data"]["policy_call_id"] for e in events(r, "call_abandoned")]
    assert first.abandoned == second.abandoned == []
    assert markers == [call.call_id] and not list(r.read().messages(["/policy/chunk"]))


# ---------------------------------------------------------------- one deadline, close and reset


@pytest.mark.parametrize("waited, idle", [(0.125, False), (0.025, True)])
def test_executor_close_uses_one_deadline_and_abandons_before_any_late_reply(tmp_path, monkeypatch, waited, idle):
    r = rig(tmp_path, Counting())
    ex, call, jobs = pending(r)
    ex._reset_timeout = 0.125
    elapsed = [0.0]
    monkeypatch.setattr(executor_module.time, "monotonic", lambda: elapsed[0])

    def wait(timeout):
        elapsed[0] += waited
        if idle:
            ex._run(*jobs[0])
        return idle

    def join(timeout):
        elapsed[0] += timeout

    ex.wait = wait
    ex._worker.join = join
    ex.close()
    assert elapsed[0] <= ex._reset_timeout
    assert call.abandoned == (not idle)
    if not idle:
        ex._run(*jobs[0])
        assert ex.arrived() == []
    r.loop.close()
    r.writer.close()


def test_the_whole_loop_close_spends_one_wait_budget(tmp_path, monkeypatch):
    r = rig(tmp_path, Counting())
    ex, call, _ = pending(r)
    ex._reset_timeout = 0.125
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=0.125)
    elapsed = [0.0]
    monkeypatch.setattr(executor_module.time, "monotonic", lambda: elapsed[0])

    def wait(timeout):
        elapsed[0] += timeout
        return False

    ex.wait = wait
    r.loop.close()
    r.writer.close()
    assert elapsed[0] <= ex._reset_timeout and call.abandoned


def test_a_reply_landing_between_the_deadline_and_the_abandon_is_dropped(tmp_path, monkeypatch):
    r = rig(tmp_path, Counting())
    ex, call, jobs = pending(r)
    ex._reset_timeout = 0.125

    def wait(timeout):
        ex._run(*jobs[0])  # the worker publishes after the wait timed out, before close takes the lock
        return False

    ex.wait = wait
    ex.close()
    r.loop._flush_calls(wait=False)
    r.writer.close()
    assert call.abandoned and not list(r.read().messages(["/policy/chunk"]))
    assert [e["data"]["policy_call_id"] for e in events(r, "call_abandoned")] == [call.call_id]


def test_reset_abandons_at_one_wait_and_drops_the_late_reply(tmp_path):
    r = rig(tmp_path, Counting())
    ex, call, jobs = pending(r)
    ex._reset_timeout = 0.125
    elapsed = [0.0]

    class Done:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def wait_for(self, predicate, timeout):
            assert not predicate()
            elapsed[0] += timeout
            return False

        def notify_all(self):
            pass

    ex._done = Done()
    with pytest.raises(PolicyError):
        ex.reset()
    assert elapsed[0] == ex._reset_timeout and call.abandoned
    ex._run(*jobs[0])
    assert ex.arrived() == []
    r.loop.close()
    r.writer.close()


# ---------------------------------------------------------------- 3. every recording failure takes the hold path


def _traced(r):
    trace = []
    hold, stop = r.s0.hold, r.s0.stop

    def holding(reason):
        trace.append("hold")
        return hold(reason)

    def stopping():
        trace.append("stop")
        return stop()

    r.s0.hold, r.s0.stop = holding, stopping
    return trace


@pytest.mark.parametrize(
    "part", ["chunk", "joint_states", "action_commanded", "action_applied", "control_step", "begin_episode"]
)
def test_a_tick_recording_failure_takes_the_safety_path(tmp_path, part):
    r = rig(tmp_path, Counting(), episode_s=0.1)
    original = getattr(r.writer, part)
    trace = _traced(r)

    def broken(*a, **kw):
        trace.append("failed")
        raise OSError("deterministic disk failure")

    setattr(r.writer, part, broken)
    try:
        with pytest.raises(RecordingFailed):
            r.loop.run_episode()
        assert trace == ["failed", "hold", "stop"]
        assert r.s0.latched and not r.s0.armed
        writes = len(r.robot.sent)
        with pytest.raises(RecordingFailed):
            r.loop.run_episode()
        assert len(r.robot.sent) == writes
        assert r.loop.close().record_failure["part"] == part
    finally:
        setattr(r.writer, part, original)
        r.writer.close()
    report = gate_session(r.path)
    assert not report.passed and "missing_fields" in [c.name for c in report.failed]


@pytest.mark.parametrize("part", ["motion_stopped", "end_episode", "post_end_joint_states", "control_loop"])
def test_a_finalisation_recording_failure_takes_the_safety_path_and_never_finishes(tmp_path, part):
    r = rig(tmp_path, Counting(), episode_s=0.1)
    trace = _traced(r)
    method = {
        "motion_stopped": "event",
        "end_episode": "end_episode",
        "post_end_joint_states": "joint_states",
        "control_loop": "event",
    }[part]
    original = getattr(r.writer, method)
    fired = []

    def broken(*a, **kw):
        should_fail = (
            part == "end_episode"
            or part == "post_end_joint_states"
            and not r.s0.armed
            and r.writer._pending is not None
            or part in ("motion_stopped", "control_loop")
            and a[0] == part
        )
        if should_fail and not fired:
            fired.append(True)
            trace.append("failed")
            raise OSError("deterministic finalization failure")
        return original(*a, **kw)

    setattr(r.writer, method, broken)
    try:
        with pytest.raises(RecordingFailed):  # never returns a finished episode
            r.loop.run_episode()
        assert fired and "hold" in trace and trace.index("failed") < trace.index("hold")
        assert r.s0.latched and not r.s0.armed
    finally:
        setattr(r.writer, method, original)
        r.loop.close()
        r.writer.close()
    assert not gate_session(r.path).passed


# ---------------------------------------------------------------- 4. never index a failed or unsealed recording


def _watch_ingest(monkeypatch):
    ingest, indexed = Index.ingest, []

    def observe(self, *a, **kw):
        indexed.append(a[0])
        return ingest(self, *a, **kw)

    monkeypatch.setattr(Index, "ingest", observe)
    return indexed


@pytest.mark.parametrize("part", ["chunk", "event", "end_episode"])
def test_the_runner_never_indexes_a_failed_recording(tmp_path, monkeypatch, part):
    original = getattr(SessionWriter, part)
    writes = []

    def broken(self, *a, **kw):
        if part != "event" or a[0] == "control_loop":
            writes.append(part)
            raise OSError("guarded recording write failed")
        return original(self, *a, **kw)

    monkeypatch.setattr(SessionWriter, part, broken)
    indexed = _watch_ingest(monkeypatch)
    p = Platform.ephemeral(tmp_path / "home")
    out = run_sim_session(
        p,
        SimWiring(control_hz=50),
        episodes=1,
        episode_s=0.1,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        sim_time=True,
        threaded=False,
        allow_fakes=True,
        policy_name="scripted",
    )
    assert writes and out.stopped and indexed == []
    with pytest.raises(KeyError):
        p.meta.get(Session, out.session_id)


def test_the_runner_never_indexes_when_sealing_fails(tmp_path, monkeypatch):
    initialize = SessionWriter.__init__
    writers = []

    def init(self, *a, **kw):
        initialize(self, *a, **kw)
        writers.append(self)
        self._original_finish = self._fw.finish

        def broken_finish():
            raise OSError("footer write failed")

        self._fw.finish = broken_finish

    monkeypatch.setattr(SessionWriter, "__init__", init)
    indexed = _watch_ingest(monkeypatch)
    p = Platform.ephemeral(tmp_path / "home")
    try:
        out = run_sim_session(
            p,
            SimWiring(control_hz=50),
            episodes=1,
            episode_s=0.1,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            sim_time=True,
            threaded=False,
            allow_fakes=True,
            policy_name="scripted",
        )
        assert "sealing the file failed" in out.stopped and indexed == []
        assert not SessionReader(out.path).sealed
        with pytest.raises(KeyError):
            p.meta.get(Session, out.session_id)
    finally:
        for w in writers:
            w._fw.finish = w._original_finish
            w.close()
