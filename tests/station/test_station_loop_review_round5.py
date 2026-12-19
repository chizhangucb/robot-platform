"""PR 26 review round 5 (Codex), with the coordinator's ruling: no retries. The first write that fails ends the
recording: the episode holds and ends, one best-effort ``record_failed`` event names the part, nothing else is
written, nothing is ever written twice, and the A02 gate refuses the episode. Abandoned calls are taken off their
list only once their marker is written. Close and reset wait one deadline, never two."""

import dataclasses
import logging
import sys
import threading
import time

import numpy as np
import pytest
from loop_kit import ROLE, Counting, rig
from test_station_executor import Clock, executor, inp

from rplat.adapters.robot.sim6 import HOME
from rplat.data.gate import gate_session
from rplat.safety import reset_stations
from rplat.schema import InitialCondition, PredictedFrame, PredictedStates
from rplat.station.executor import ChunkExecutor
from rplat.station.loop import CloseResult, RecordingFailed


@pytest.fixture(autouse=True)
def clean():
    reset_stations()
    switch = sys.getswitchinterval()
    yield
    sys.setswitchinterval(switch)
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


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


TOPICS = {
    "chunk": "/policy/chunk",
    "predicted_states": "/policy/predicted_states",
    "predicted_frame": "/policy/predicted/review_cam/image",
}


def futures_rig(tmp_path, **kw):
    p = Futures()
    r = rig(tmp_path, p, **kw)
    r.loop.executor.frame_roles = frozenset({"review_cam"})
    r.writer.add_stream("/policy/predicted/review_cam/image", kind="predicted_image", role="review_cam")
    return p, r


def request(p, r):
    return r.loop.executor.request(inp(p), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=())


def ids(r, topic):
    return [m.data["policy_call_id"] for m in sorted(r.read().messages([topic]), key=lambda m: m.sequence)]


def events(r, kind):
    return [e["data"] for e in r.read().events() if e["type"] == kind]


# ---------------------------------------------------------------- 1 and 3: no retry, no duplicate, no overtaking


@pytest.mark.parametrize("part", TOPICS)
def test_a_failed_write_ends_the_recording_so_no_later_reply_overtakes_it(tmp_path, part):
    p, r = futures_rig(tmp_path)
    first = request(p, r)
    r.clock.sleep_until(r.clock.mono_ns() + 20_000_000)
    second = request(p, r)
    original = getattr(r.writer, part)

    def fail_first(*a, **kw):
        if kw["policy_call_id"] == first.call_id:
            raise OSError("first reply write failed")
        return original(*a, **kw)

    setattr(r.writer, part, fail_first)
    try:
        res = r.loop.close()  # never raises for a recording failure
        assert isinstance(res, CloseResult) and res.record_failure["part"] == part
        r.writer.close()
        for topic in TOPICS.values():
            assert second.call_id not in ids(r, topic)  # nothing after the failure, so nothing out of order
            assert ids(r, topic).count(first.call_id) <= 1
        assert events(r, "record_failed") == [
            {"part": part, "error": "OSError: first reply write failed", "policy_call_id": first.call_id}
        ]
    finally:
        setattr(r.writer, part, original)
        r.writer.close()


@pytest.mark.parametrize("part", TOPICS)
def test_a_write_error_after_the_record_was_accepted_never_writes_it_twice(tmp_path, part):
    p, r = futures_rig(tmp_path)
    call = request(p, r)
    topic = TOPICS[part]
    original = r.writer._poll
    failed = []

    def fail_after_put():
        if r.writer._chunk and r.writer._chunk[-1][0] == topic and not failed:
            failed.append(True)
            raise OSError("post-acceptance commit or flush failed")
        return original()

    r.writer._poll = fail_after_put
    try:
        r.loop.close()
        r.writer.close()
        assert ids(r, topic).count(call.call_id) <= 1
        assert len(events(r, "record_failed")) == 1
    finally:
        r.writer._poll = original
        r.writer.close()


def test_a_failed_write_mid_episode_holds_ends_the_episode_and_the_gate_refuses_it(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.5, sensors=True)
    original = r.writer.chunk
    n = {"chunks": 0}

    def chunk(*a, **kw):
        n["chunks"] += 1
        if n["chunks"] == 4:
            raise OSError("disk full")
        return original(*a, **kw)

    r.writer.chunk = chunk
    with pytest.raises(RecordingFailed, match="disk full"):
        r.loop.run_episode(ic())
    assert not r.s0.armed and r.s0.latched  # held, through the normal safety path
    sent = len(r.robot.sent)
    with pytest.raises(RecordingFailed):  # no further episode on a failed recording
        r.loop.run_episode(ic())
    assert len(r.robot.sent) == sent
    res = r.loop.close()
    r.writer.close()
    assert res.record_failure["part"] == "chunk"
    rd = r.read()
    types = [e["type"] for e in rd.events()]
    i = types.index("record_failed")
    assert all(t in ("episode_end", "episode_commit") for t in types[i + 1 :])  # only the writer's own sealing
    report = gate_session(r.path)
    assert not report.passed
    assert [c.name for c in report.failed] == ["missing_fields"]
    assert "recording failed" in report.failed[0].findings[0].message


# ---------------------------------------------------------------- 2: the abandonment marker


def _hung_rig(tmp_path, timeout=0):
    entered, release = threading.Event(), threading.Event()

    class Held(Counting):
        def infer(self, x):
            entered.set()
            assert release.wait(2)
            return super().infer(x)

    p = Held()
    r = rig(tmp_path, p)
    r.loop.executor.close()
    ex = ChunkExecutor(
        p,
        r.loop.actions,
        steps_per_call=5,
        period_s=0.02,
        clock_ns=r.loop._now,
        dt=0.02,
        horizon=10,
        threaded=True,
        reset_timeout_s=timeout,
    )
    r.loop.executor = ex
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=0)
    call = ex.request(inp(p), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=())
    assert entered.wait(1)
    return r, ex, call, release


def test_a_failed_abandonment_marker_keeps_the_call_listed_and_close_does_not_raise(tmp_path):
    r, ex, call, release = _hung_rig(tmp_path)
    original = r.writer.event

    def fail_marker(kind, *a, **kw):
        if kind == "call_abandoned":
            raise OSError("event write failed")
        return original(kind, *a, **kw)

    r.writer.event = fail_marker
    try:
        res = r.loop.close()
        assert res.abandoned == [call.call_id]  # still listed: the caller sees it
        assert res.record_failure == {"part": "event", "error": "OSError: event write failed"}
        release.set()
        assert ex.wait(1)
        ex._worker.join(1)
        r.writer.event = original
        r.writer.close()
        assert events(r, "record_failed") == [res.record_failure]
        assert call.call_id not in ids(r, "/policy/chunk")
    finally:
        release.set()
        r.writer.event = original
        r.writer.close()


def test_an_abandoned_reply_returning_during_the_seal_never_writes(tmp_path, caplog):
    r, ex, call, release = _hung_rig(tmp_path)
    original_finish = r.writer._fw.finish
    writes = []
    original_put = r.writer._put

    def observe_put(topic, *a, **kw):
        writes.append((topic, r.writer._closed))
        return original_put(topic, *a, **kw)

    def finish_with_reply():
        assert call.abandoned
        release.set()
        assert ex.wait(1)
        assert ex.arrived() == []
        return original_finish()

    r.writer._put = observe_put
    r.writer._fw.finish = finish_with_reply
    try:
        with caplog.at_level(logging.WARNING, logger="rplat.station.executor"):
            assert r.loop.close().abandoned == []
            r.writer.close()
            ex._worker.join(1)
            r.loop.close()
        assert call.abandoned and not ex._worker.is_alive()
        assert call.call_id in caplog.text and "dropped" in caplog.text
        assert not ids(r, "/policy/chunk")
        assert [e["policy_call_id"] for e in events(r, "call_abandoned")] == [call.call_id]
        assert not any(sealed for _, sealed in writes)
    finally:
        release.set()
        ex._worker.join(1)
        r.writer.close()


# ---------------------------------------------------------------- 4: one deadline for close


def test_close_abandons_at_one_reset_timeout_not_after_a_second_wait():
    p, clock = Counting(), Clock()
    ex = executor(p, clock, reset_timeout_s=0.125)
    call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    ex._in_flight = call  # a call that never finishes; every fake wait advances sim time by its timeout
    clock.ns = 0
    trace = []

    def wait(timeout):
        trace.append(("wait", timeout, call.abandoned))
        clock.ns += round(timeout * 1e9)
        return False

    class Worker:
        def is_alive(self):
            return True

        def join(self, timeout):
            trace.append(("join", timeout, call.abandoned))
            clock.ns += round(timeout * 1e9)

    class Jobs:
        def put(self, job, timeout):
            trace.append(("put", timeout, call.abandoned))

    ex._threaded, ex._worker, ex._jobs, ex.wait = True, Worker(), Jobs(), wait
    ex.close()
    assert clock.ns <= round(ex._reset_timeout * 1e9)
    assert call.abandoned and ex.abandoned() == [call]


def test_a_real_hung_worker_close_spends_one_reset_timeout():
    entered, release = threading.Event(), threading.Event()

    class Hung(Counting):
        def infer(self, x):
            entered.set()
            assert release.wait(3)
            return super().infer(x)

    p, clock = Hung(), Clock()
    ex = executor(p, clock, threaded=True, reset_timeout_s=0.05)
    call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    assert entered.wait(1)
    try:
        start = time.monotonic()
        ex.close()
        assert time.monotonic() - start < 0.075 and call.abandoned
    finally:
        release.set()
        ex._worker.join(1)


def test_a_reply_after_the_close_deadline_is_abandoned_before_a_join_could_deliver_it():
    p, clock = Counting(), Clock()
    ex = executor(p, clock, reset_timeout_s=0.125)
    job = []

    class Jobs:
        def put(self, item, timeout=None):
            if item is not None:
                job.append(item)

    class Worker:
        def is_alive(self):
            return True

        def join(self, timeout):
            clock.ns += round(timeout * 1e9 / 2)
            ex._run(*job[0])

    def wait(timeout):
        clock.ns += round(timeout * 1e9)
        return False

    ex._threaded, ex._worker, ex._jobs, ex.wait = True, Worker(), Jobs(), wait
    call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
    ex.close()
    assert call.abandoned and ex.abandoned() == [call]
