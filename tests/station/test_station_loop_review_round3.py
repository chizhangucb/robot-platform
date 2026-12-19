"""PR 26 review round 3 (Codex), loop side: motion stops whatever fails right after start; every reply that
finishes before close or reset returns is recorded, chunk and futures."""

import dataclasses
import inspect
import sys
import threading

import numpy as np
import pytest
from loop_kit import ROLE, Counting, rig

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations
from rplat.schema import InitialCondition, PredictedStates
from rplat.slots import PolicyInput
from rplat.station.executor import ChunkExecutor


@pytest.fixture(autouse=True)
def clean():
    reset_stations()
    switch = sys.getswitchinterval()
    yield
    sys.setswitchinterval(switch)
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


def test_started_motion_stops_when_the_clock_read_after_start_fails(tmp_path):
    r = rig(tmp_path, Counting(), episode_s=0.04)
    original = r.clock.mono_ns
    before = sys.getswitchinterval()

    def clock():
        if r.s0.armed and inspect.currentframe().f_back.f_code.co_name == "_episode":
            raise RuntimeError("clock failed immediately after start")
        return original()

    r.clock.mono_ns = clock
    try:
        with pytest.raises(RuntimeError, match="clock failed immediately after start"):
            r.loop.run_episode(ic())
        assert not r.s0.armed, "System 0 remains armed after the control loop exits"
        assert sys.getswitchinterval() == before
    finally:
        r.clock.mono_ns = original
        r.s0.stop()
        r.loop.close()
        r.writer.close()


def test_nothing_runs_between_start_and_the_try_that_stops_motion():
    from rplat.station import loop

    src = inspect.getsource(loop.ControlLoop._episode).splitlines()
    i = next(n for n, line in enumerate(src) if "self.s0.start(" in line)
    # round 5: start runs inside the try itself, so not even a stop landing as start returns escapes the finally
    assert src[i - 1].strip().startswith("try:")


@pytest.mark.parametrize("path", ["close", "reset"])
def test_a_reply_finishing_after_the_flush_timeout_is_recorded(tmp_path, path):
    entered, release = threading.Event(), threading.Event()

    class Slow(Counting):
        CAPABILITIES = Counting.CAPABILITIES | {"predicted_futures"}

        def infer(self, inp):
            if not entered.is_set():
                entered.set()
                assert release.wait(5)
            ch = super().infer(inp)
            return ch.model_copy(
                update={"predicted_states": PredictedStates(names=ch.names, horizon=ch.horizon, dt=ch.dt, data=ch.data)}
            )

    p = Slow()
    r = rig(tmp_path, p, episode_s=0.04)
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
        futures=True,
    )
    r.loop.executor = ex
    r.loop.settings = dataclasses.replace(r.loop.settings, warm_up=False)
    call = ex.request(
        PolicyInput(observations={f"{ROLE}/joint_states": np.zeros(6)}),
        obs_ns=r.loop._now(),
        anchor=np.zeros(6),
        consumed=(),
    )
    assert entered.wait(1)
    wait_for = ex._done.wait_for
    waits = []

    def ordered_wait(predicate, timeout=None):
        waits.append("flush" if not waits else path)
        if len(waits) == 1 and path == "reset":
            assert not predicate()
            return False  # the episode's flush wait runs out first, every time
        release.set()  # the reply completes during the reset's wait, or close's one wait (round 6)
        return wait_for(predicate, timeout)

    ex._done.wait_for = ordered_wait
    try:
        if path == "close":
            r.loop.close()
        else:
            r.loop.run_episode(ic())
            r.loop.close()
        r.writer.close()
        messages = list(r.read().messages())
        chunks = {m.data["policy_call_id"] for m in messages if m.topic == "/policy/chunk"}
        futures = {m.data["policy_call_id"] for m in messages if m.topic == "/policy/predicted_states"}
        unused = {e["data"]["policy_call_id"] for e in r.read().events() if e["type"] == "chunk_unused"}
        assert call.chunk is not None
        assert call.call_id in chunks and call.call_id in futures, "completed reply dropped after flush timeout"
        assert call.call_id in unused  # never executed: it belonged to no episode
    finally:
        release.set()
        ex._done.wait_for = wait_for
        r.loop.close()
        r.writer.close()
