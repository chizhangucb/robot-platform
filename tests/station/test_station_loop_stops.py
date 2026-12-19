"""Stops during an episode: a stop latch ends it and is recorded; a failing policy holds System 0."""

import pytest
from loop_kit import ROLE, Counting, rig

from rplat.adapters.robot.sim6 import HOME
from rplat.safety import reset_stations
from rplat.schema import InitialCondition
from rplat.station.executor import PolicyError
from rplat.station.loop import Stopped


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


def test_a_stop_latch_mid_episode_records_a_safety_override_frame_and_ends_the_episode(tmp_path):
    box = {}

    class Pressed(Counting):
        def infer(self, inp):
            if self.calls == 3:
                box["s0"].hold("stop button")
            return super().infer(inp)

    r = rig(tmp_path, Pressed(), episode_s=1.0)
    box["s0"] = r.s0
    with pytest.raises(Stopped, match="stop button"):
        r.loop.run_episode(ic())
    r.writer.close()
    rd = r.read()
    frames = list(rd.frames())
    last = frames[-1]
    assert last.control_source == "safety_override" and "stop_latch" in last.flags and last.applied is None
    assert all(f.control_source != "safety_override" for f in frames[:-1])
    ev = rd.events()
    assert [e["data"]["reason"] for e in ev if e["type"] == "episode_end"] == ["stop_latch"]
    assert any(e["type"] == "stop_latch" for e in ev)
    # a later episode does not start while the latch is set
    with pytest.raises(Exception, match="latch"):
        r.loop.run_episode(ic())


def test_a_failing_policy_holds_system0_and_aborts_the_episode(tmp_path):
    class Breaks(Counting):
        def infer(self, inp):
            if self.calls == 2:
                raise RuntimeError("model server went away")
            return super().infer(inp)

    r = rig(tmp_path, Breaks(), episode_s=1.0)
    with pytest.raises(PolicyError, match="went away"):
        r.loop.run_episode(ic())
    r.writer.close()
    assert r.s0.latch.is_set and "went away" in r.s0.latch.reason
    ends = [e for e in r.read().events() if e["type"] == "episode_end"]
    assert [e["data"]["reason"] for e in ends] == ["aborted"]


def test_a_first_call_that_fails_says_why(tmp_path):
    class Never(Counting):
        total = 0

        def infer(self, inp):
            self.total += 1
            if self.total > 1:  # the warm-up call passes, the episode's first call fails
                raise RuntimeError("bad weights")
            return super().infer(inp)

    r = rig(tmp_path, Never(), episode_s=0.5)
    with pytest.raises(PolicyError, match="bad weights"):
        r.loop.run_episode(ic())
    r.writer.close()
    assert not [e for e in r.read().events() if e["type"] == "episode_start"]
