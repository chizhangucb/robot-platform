"""Lesson (takeover): a flag disables leader drive. Off, nothing is written to the leader and the person matches it
by hand; on, System 0 must hold the leader, or the loop does not start."""

import pytest
from takeover_kit import ScriptedOperator, rig

from rplat.safety import System0
from rplat.station.executor import LoadRefused


def test_with_leader_drive_off_nothing_is_written_to_the_leader(tmp_path, monkeypatch):
    writes = []
    monkeypatch.setattr(System0, "sync_leader", lambda self, v: writes.append(("sync", v)))
    monkeypatch.setattr(System0, "leader_torque", lambda self, on: writes.append(("torque", on)))
    r = rig(tmp_path, leader_drive=False, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    real = r.device.read

    def read():  # a person holds the sim leader by hand near the follower until release (not a motor write)
        if r.machine.state in ("sync", "cued"):
            r.device.begin(tuple(float(x) + 0.01 for x in r.machine._held[r.machine._idx]))
        return real()

    r.device.read = read
    res = r.run()[0]
    assert res.end_reason == "finished"
    assert writes == []
    assert r.device.torque is False
    assert [e["to"] for e in r.machine.log][:3] == ["sync", "cued", "blend_in"]
    assert r.machine.log[0]["leader_drive"] is False


def test_with_leader_drive_on_system_0_must_hold_the_leader(tmp_path):
    with pytest.raises(LoadRefused, match="System 0 does not hold this leader device with leader_sync"):
        rig(tmp_path, leader_drive=True, s0_teleop=False)


def test_with_leader_drive_on_the_leader_is_written_only_through_system_0(tmp_path, monkeypatch):
    writes = []
    real_sync, real_torque = System0.sync_leader, System0.leader_torque
    monkeypatch.setattr(System0, "sync_leader", lambda self, v: (writes.append("sync"), real_sync(self, v))[1])
    monkeypatch.setattr(System0, "leader_torque", lambda self, on: (writes.append(on), real_torque(self, on))[1])
    r = rig(tmp_path, leader_drive=True, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    assert r.run()[0].end_reason == "finished"
    assert writes[0] is True and writes[-1] is True and "sync" in writes
    assert [w for w in writes if w != "sync"] == [True, False, True]  # on at the takeover, off at the release, on at
    # the handback
