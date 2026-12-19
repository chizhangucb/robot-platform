"""Lesson (takeover): a matched cue, then the leader is released 1 s later."""
from takeover_kit import RATE, ScriptedOperator, events, rig


def test_the_match_is_cued_and_the_leader_released_one_second_after(tmp_path):
    cues = []
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0,
            on_cue=lambda: cues.append(r.device.torque))
    r.run()
    assert cues == [True]  # cued once, with the leader still held
    log = {e["to"]: e for e in r.machine.log}
    assert log["blend_in"]["leader_torque"] == "off"  # released
    assert r.device.torque is True  # on again at the handback
    gap_s = (log["blend_in"]["t_ns"] - log["cued"]["t_ns"]) / 1e9
    assert 1.0 <= gap_s < 1.0 + 1.5 / RATE, gap_s
    moves = [(e["data"]["from"], e["data"]["to"], e["data"]["why"]) for e in events(r.read(), "takeover_transition")]
    assert ("sync", "cued", "matched") in moves and ("cued", "blend_in", "released") in moves


def test_a_failing_cue_ends_the_episode_held(tmp_path):
    def broken():
        raise RuntimeError("speaker unplugged")

    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0, on_cue=broken)
    try:
        r.run()
        raise AssertionError("the episode went on with no cue")
    except RuntimeError as e:
        assert "speaker unplugged" in str(e)
    assert r.s0.latched  # held: nobody knows the leader matched, so the person never gets the arm
    assert r.machine.state == "cued"
