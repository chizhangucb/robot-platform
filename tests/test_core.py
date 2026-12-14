import numpy as np
from rplat.platform import Platform
from rplat.schema import ALL_RECORDS, Event, Station, new_id
from rplat.schema.examples import one_of_each
from rplat.safety import SafeRobot, SafetyLimits, EStopped
from rplat.slots import Robot, Observation
from rplat.data.episode import EpisodeBuilder, EpisodeArrays
import pytest


class FakeRobot(Robot):
    joint_names = ["a", "b"]
    def __init__(self): self.q = np.zeros(2); self.sent = []
    def connect(self): pass
    def disconnect(self): pass
    def observe(self): return Observation(t=0.0, joints=self.q.copy())
    def act(self, a): self.sent.append(np.array(a)); self.q = np.array(a)
    def devices(self): return []


def test_store_roundtrip(tmp_path):
    p = Platform.ephemeral(tmp_path)
    s = p.meta.put(Station(workspace_id=new_id("ws"), name="bench"))
    assert p.meta.get(Station, s.id).name == "bench"
    p.meta.update(Station, s.id, status="operating")
    assert p.meta.find(Station, status="operating")[0].id == s.id
    p.blob.put("a/b.bin", b"x"); assert p.blob.get("a/b.bin") == b"x"


def test_store_roundtrips_every_record(tmp_path):
    p = Platform.ephemeral(tmp_path)
    recs = one_of_each()
    assert {type(r) for r in recs} == set(ALL_RECORDS)
    for r in recs:
        p.meta.put(r)
    for r in recs:
        assert p.meta.get(type(r), r.id) == r


def test_platform_event_carries_its_workspace(tmp_path):
    p = Platform.ephemeral(tmp_path)
    ws = new_id("ws")
    e = p.event("health_failed", workspace_id=ws, severity="warn", camera="cam_top")
    got = p.meta.get(Event, e.id)
    assert got.workspace_id == ws and got.data == {"camera": "cam_top"}


def test_safety_clamps_and_estop():
    t = [0.0]
    r = SafeRobot(FakeRobot(), SafetyLimits([-1, -1], [1, 1], max_step=0.1, max_vel=100), clock=lambda: t[0])
    cmd = r.act(np.array([5.0, -0.05]))
    assert np.allclose(cmd, [0.1, -0.05])
    r.estop("test")
    with pytest.raises(EStopped):
        r.act(np.zeros(2))


def test_watchdog_holds():
    t = [0.0]
    fr = FakeRobot()
    r = SafeRobot(fr, SafetyLimits([-1, -1], [1, 1], watchdog_s=0.5), clock=lambda: t[0])
    r.act(np.array([0.05, 0.0])); t[0] = 1.0
    assert r.check_watchdog() and r.report.watchdog_trips == 1


def test_episode_roundtrip():
    b = EpisodeBuilder(2, 3)
    for i in range(5):
        b.add(i / 30, [0, i], [0, i], [0, i], "human" if i > 2 else "auto", extra=[1, 2, 3])
    ep = b.build()
    ep2 = EpisodeArrays.from_bytes(ep.to_bytes())
    assert ep2.num_frames == 5 and ep2.intervention.sum() == 2
