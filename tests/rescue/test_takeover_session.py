"""A whole takeover session on sim6 (sim time): checked station, scripted baseline, the sim leader taking the arm
mid-episode and handing it back. The file is sealed, indexed and passes the integrity gate; the handover read back
from the file alone stays under System 0's step limit and the takeover frames train."""

from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.rescue.takeover import ScriptedOperator, TakeoverSettings, run_takeover_session
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import FILE_INDEXED

WP0 = (*SCRIPTED_WAYPOINTS[0][:5], 0.02)


def test_a_scripted_takeover_mid_episode_hands_back_with_no_jump(tmp_path):
    home = tmp_path / "home"
    r = run_takeover_session(
        Platform.ephemeral(home),
        SimWiring(control_hz=50.0),
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        operator=ScriptedOperator(takeover_at_s=1.0, correct_s=1.0),
        settings=TakeoverSettings(leader_drive=True),
        leader_waypoints=[WP0],
        episode_s=8.0,
        sim_time=True,
        threaded=False,
        allow_fakes=True,
    )
    s = r.session
    assert s.stopped is None, s.stopped
    assert s.file_state == FILE_INDEXED
    assert [e.end_reason for e in s.episodes] == ["finished"]
    assert [t["to"] for t in r.transitions][-1] == "autonomous"
    arm = r.report["arms"]["follower"]
    assert [(c["from"], c["to"]) for c in arm["changes"]] == [
        ("autonomous", "sync"),
        ("sync", "pause"),
        ("pause", "blend"),
        ("blend", "takeover_start"),
        ("takeover_start", "correcting"),
        ("correcting", "handback"),
        ("handback", "pause"),
        ("pause", "blend"),
        ("blend", "autonomous"),
    ]
    assert max(arm["max_step_fraction"].values()) < 1.0, arm
    assert arm["max_step_fraction"]["commanded"] <= 0.3 + 1e-9
    ph = arm["phases"]
    for p in ("sync", "pause", "blend"):
        assert ph[p]["train"] == 0 and ph[p]["frames"] > 0
        assert "clamped" not in ph[p]["flags"]
    for p in ("takeover_start", "correcting", "handback"):
        assert ph[p]["train"] == ph[p]["frames"] > 0
    assert gate_session(s.path).passed
    (ep,) = Index(home / "index").episodes(s.session_id)
    assert ep.end_reason == "finished"
