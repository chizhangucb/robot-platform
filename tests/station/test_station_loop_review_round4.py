"""PR 26 review round 4 (Codex), the recording path: a reply is recorded only when every part is written, retried
until close, and an explicit ``record_failed`` if it never is; a hung call is ``call_abandoned`` and its late
reply never touches a sealed file; no failure in the worker strands a call or kills the worker unseen."""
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
from rplat.safety import reset_stations
from rplat.schema import InitialCondition, PredictedStates
from rplat.slots import PolicyInput
from rplat.station.executor import ChunkExecutor, PolicyError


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
        return ch.model_copy(update={"predicted_states": PredictedStates(
            names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data)})


def topics(r):
    msgs = list(r.read().messages())
    chunks = [m.data["policy_call_id"] for m in msgs if m.topic == "/policy/chunk"]
    futures = [m.data["policy_call_id"] for m in msgs if m.topic == "/policy/predicted_states"]
    return chunks, futures


def events(r, kind):
    return [e["data"] for e in r.read().events() if e["type"] == kind]


def install_worker(r, policy, timeout=0.01):
    r.loop.executor.close()
    ex = ChunkExecutor(policy, r.loop.actions, steps_per_call=5, period_s=0.02, clock_ns=r.loop._now, dt=0.02,
                       horizon=10, threaded=True, futures=True, reset_timeout_s=timeout)
    r.loop.executor = ex
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=0, warm_up=False)
    return ex


def request(r, ex):
    return ex.request(PolicyInput(observations={f"{ROLE}/joint_states": np.zeros(6)}), obs_ns=r.loop._now(),
                      anchor=np.zeros(6), consumed=())


# ---------------------------------------------------------------- 1. recorded only once every part is written


def test_a_futures_write_that_fails_once_is_retried_and_nothing_is_written_twice(tmp_path):
    p = Futures()
    r = rig(tmp_path, p, episode_s=0.04)
    ex = r.loop.executor
    calls = [ex.request(inp(p), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=()) for _ in range(2)]
    original = r.writer.predicted_states
    attempts = []

    def fail_once(*a, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("transient recording failure")
        return original(*a, **kw)

    r.writer.predicted_states = fail_once
    try:
        r.loop.close()  # the close flush retries; never raises for a reply
        assert all(c.recorded for c in calls)
        r.writer.close()
        chunks, futures = topics(r)
        for c in calls:
            assert chunks.count(c.call_id) == 1 and futures.count(c.call_id) == 1
        assert not events(r, "record_failed")
    finally:
        r.writer.predicted_states = original
        r.writer.close()


def test_a_reply_that_never_records_gets_record_failed_at_close(tmp_path):
    p = Futures()
    r = rig(tmp_path, p, episode_s=0.04)
    call = r.loop.executor.request(inp(p), obs_ns=r.loop._now(), anchor=np.zeros(6), consumed=())

    def broken(*a, **kw):
        raise OSError("disk full")

    r.writer.predicted_states = broken
    r.loop.close()
    r.writer.close()
    failed = events(r, "record_failed")
    assert failed == [{"policy_call_id": call.call_id, "error": "OSError: disk full"}]
    chunks, futures = topics(r)
    assert chunks.count(call.call_id) == 1 and call.call_id not in futures


def test_a_write_that_fails_mid_episode_is_retried_on_the_next_tick(tmp_path):
    p = Futures()
    r = rig(tmp_path, p, episode_s=0.2)
    original = r.writer.predicted_states
    attempts = []

    def fail_once(*a, **kw):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("transient")
        return original(*a, **kw)

    r.writer.predicted_states = fail_once
    res = r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert res.end_reason == "finished"
    chunks, futures = topics(r)
    assert sorted(chunks) == sorted(futures) and len(set(chunks)) == len(chunks)
    assert not events(r, "record_failed")


# ---------------------------------------------------------------- 2. a hung call is abandoned, explicitly


def test_close_gives_up_on_a_hung_call_explicitly_and_its_late_reply_never_touches_the_file(tmp_path, caplog,
                                                                                          monkeypatch):
    entered, release = threading.Event(), threading.Event()
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", lambda a: thread_errors.append(a.exc_value))

    class Hung(Futures):
        def infer(self, x):
            entered.set()
            assert release.wait(3)
            return super().infer(x)

    p = Hung()
    r = rig(tmp_path, p)
    ex = install_worker(r, p)
    call = request(r, ex)
    assert entered.wait(1)
    try:
        t = time.monotonic()
        r.loop.close()  # bounded: the reset timeout, never forever
        assert time.monotonic() - t < 1.0
        r.writer.close()
        abandoned = events(r, "call_abandoned")
        assert [a["policy_call_id"] for a in abandoned] == [call.call_id]
        assert abandoned[0]["request_ns"] == call.request_ns and abandoned[0]["waited_s"] >= 0
        with caplog.at_level(logging.WARNING, logger="rplat.station.executor"):
            release.set()  # the reply lands after the file sealed
            ex._worker.join(1)
        assert not ex._worker.is_alive() and not thread_errors
        assert "abandoned" in caplog.text and call.call_id in caplog.text
        assert call.call_id not in topics(r)[0]
        assert not ex.in_flight
    finally:
        release.set()
        r.writer.close()


def test_reset_gives_up_on_a_hung_call_explicitly(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class Hung(Futures):
        def infer(self, x):
            entered.set()
            assert release.wait(3)
            return super().infer(x)

    p = Hung()
    r = rig(tmp_path, p)
    ex = install_worker(r, p)
    call = request(r, ex)
    assert entered.wait(1)
    try:
        with pytest.raises(PolicyError, match="did not finish"):
            r.loop.run_episode(ic())
        assert not r.s0.armed
        release.set()  # the abandoned call returns: dropped, never recorded
        assert ex.wait(1)
        r.loop.close()
        r.writer.close()
        assert [a["policy_call_id"] for a in events(r, "call_abandoned")] == [call.call_id]
        assert call.call_id not in topics(r)[0]
    finally:
        release.set()
        r.writer.close()


# ---------------------------------------------------------------- 3. no worker failure strands a call


@pytest.mark.parametrize("failure", ["latency", "response_clock"])
def test_completed_inference_survives_a_bookkeeping_failure(failure):
    p, clock = Counting(), Clock()
    ex = executor(p, clock)
    if failure == "latency":
        def bad_latency(index):
            raise RuntimeError("bookkeeping failed")

        ex._sim_latency = bad_latency
    else:
        def bad_clock():
            if p.calls:
                raise RuntimeError("bookkeeping failed")
            return clock()

        ex._clock = bad_clock
    try:
        call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        assert not ex.in_flight and ex.arrived() == [call] and call.chunk is not None
        probs = ex.problems()
        assert len(probs) == 1 and probs[0]["policy_call_id"] == call.call_id
        assert "bookkeeping failed" in probs[0]["error"]
    finally:
        ex.close()


def test_a_threaded_latency_exception_keeps_the_reply_and_the_worker(monkeypatch):
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", lambda a: thread_errors.append(a.exc_value))
    p, clock = Counting(), Clock()

    def bad_latency(index):
        raise RuntimeError("latency source unavailable")

    ex = executor(p, clock, threaded=True, sim_latency_s=bad_latency, reset_timeout_s=1)
    try:
        call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        assert ex.wait(1)
        assert ex.arrived() == [call] and call.chunk is not None
        assert ex._worker.is_alive() and not thread_errors
        ex.check()  # the worker is alive: no error
        second = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())  # and still serves calls
        assert ex.wait(1) and second.chunk is not None
    finally:
        ex.close()


class Fatal(BaseException):
    pass


def test_a_base_exception_in_the_policy_clears_the_call_and_keeps_the_worker(monkeypatch):
    thread_errors = []
    monkeypatch.setattr(threading, "excepthook", lambda a: thread_errors.append(a.exc_value))

    class Dies(Counting):
        def infer(self, x):
            raise Fatal("interpreter-level failure")

    p, clock = Dies(), Clock()
    ex = executor(p, clock, threaded=True, reset_timeout_s=1)
    try:
        call = ex.request(inp(p), obs_ns=0, anchor=np.zeros(6), consumed=())
        assert ex.wait(1) and not ex.in_flight
        assert call.error and "Fatal" in call.error
        assert ex._worker.is_alive() and not thread_errors
        assert [x["what"] for x in ex.problems()] == ["worker"]
    finally:
        ex.close()


def test_the_loop_records_bookkeeping_problems_as_events(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.5)  # several calls
    real = r.loop.executor._sim_latency
    n = {"calls": 0}

    def flaky(index):
        n["calls"] += 1
        if n["calls"] == 2:
            raise RuntimeError("latency source unavailable")
        return real(index) if callable(real) else real

    r.loop.executor._sim_latency = flaky
    assert r.loop.run_episode(ic()).end_reason == "finished"
    r.loop.close()
    r.writer.close()
    assert n["calls"] >= 2
    probs = events(r, "policy_call_problem")
    assert len(probs) == 1 and probs[0]["what"] == "latency" and "unavailable" in probs[0]["error"]


def test_a_dead_worker_stops_the_episode_at_the_next_tick(tmp_path):
    p = Counting()
    r = rig(tmp_path, p, episode_s=0.2)
    ex = install_worker(r, p, timeout=1)
    r.loop.settings = dataclasses.replace(r.loop.settings, first_call_timeout_s=1)
    ex._jobs.put(None)  # the worker ends, the executor is still open
    ex._worker.join(1)
    try:
        with pytest.raises(PolicyError, match="worker stopped"):
            r.loop.run_episode(ic())
        assert not r.s0.armed and r.s0.latched  # held
    finally:
        r.loop.close()
        r.writer.close()


# ---------------------------------------------------------------- the reviewer's other round 4 probes


@pytest.mark.parametrize("fault", ["sleep", "read", "push", "path", "begin", "pick", "command", "finish"])
def test_each_exception_after_start_stops_motion_and_restores_the_interval(tmp_path, fault):
    r = rig(tmp_path, Counting(), episode_s=0.04)
    before = sys.getswitchinterval()
    target, name = {
        "sleep": (r.clock, "sleep_until"), "read": (r.loop, "_read"), "push": (r.loop.observer, "push"),
        "path": (r.loop.start_pose, "path"), "begin": (r.writer, "begin_episode"),
        "pick": (r.loop.executor, "pick"), "command": (r.s0, "command"), "finish": (r.loop, "_finish"),
    }[fault]
    original = getattr(target, name)

    def fail(*a, **kw):
        if fault == "finish" or r.s0.armed:
            raise RuntimeError("injected " + fault)
        return original(*a, **kw)

    if fault == "path":
        class Pose:  # StartPose is frozen: a proxy that fails on one method
            def __getattr__(self, n):
                return fail if n == name else getattr(target, n)

        r.loop.start_pose = Pose()
    else:
        setattr(target, name, fail)
    try:
        with pytest.raises(RuntimeError, match="injected " + fault):
            r.loop.run_episode(ic())
        assert not r.s0.armed and not r.s0._watchdog.alive
        assert sys.getswitchinterval() == before
    finally:
        if fault != "path":
            setattr(target, name, original)
        r.s0.stop()
        r.loop.close()
        r.writer.close()


@pytest.mark.parametrize("fault", ["infer", "read", "reset"])
def test_a_warm_up_failure_after_a_reply_arrived_still_records_it(tmp_path, fault):
    entered, release = threading.Event(), threading.Event()

    class P(Counting):
        CAPABILITIES = Counting.CAPABILITIES | {"predicted_futures"}

        def infer(self, x):
            if not entered.is_set():
                entered.set()
                assert release.wait(3)
                ch = super().infer(x)
                return ch.model_copy(update={"predicted_states": PredictedStates(
                    names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data)})
            if fault == "infer":
                raise RuntimeError("warmup infer")
            return super().infer(x)

        def reset(self):
            if fault == "reset":
                raise RuntimeError("warmup reset")
            super().reset()

    p = P()
    r = rig(tmp_path, p)
    ex = install_worker(r, p, timeout=1)
    r.loop.settings = dataclasses.replace(r.loop.settings, warm_up=True)
    call = request(r, ex)
    assert entered.wait(1)
    original_wait = ex.wait
    waits = []

    def ordered_wait(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            assert ex.in_flight
            return False
        release.set()
        return original_wait(timeout)

    ex.wait = ordered_wait
    original_read = r.loop._read

    def read(record=True):
        if fault == "read":
            raise RuntimeError("warmup read")
        return original_read(record)

    r.loop._read = read
    try:
        with pytest.raises(RuntimeError, match="warmup"):
            r.loop.run_episode()
        release.set()
        r.loop.close()
        r.writer.close()
        assert call.call_id in topics(r)[0]
        assert not r.s0.armed
    finally:
        release.set()
        r.loop._read = original_read
        r.loop.close()
        r.writer.close()
