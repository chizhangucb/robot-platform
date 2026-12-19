"""Lesson (takeover): the follower holds while the leader is driven to the follower's pose."""
import numpy as np
from takeover_kit import ROLE, ScriptedOperator, events, rig, runs, ticks

from rplat.adapters.robot.sim6 import HOME


def test_the_follower_holds_and_the_leader_is_driven_through_system_0_to_its_pose(tmp_path):
    seen = {}
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0,
            on_cue=lambda: seen.update(torque=r.device.torque, leader=r.device.read().values,
                                       held=r.machine._held.copy()))
    rest = (*HOME[:5], 0.02)
    res = r.run()[0]
    assert res.end_reason == "finished"
    rows = ticks(r.read())
    held = [x for x in rows if x["phase"] in ("sync", "pause")][:20]  # the sync and the cue, before any blend
    assert held and runs([x["phase"] for x in held])[0] == "sync"
    first = np.asarray(held[0]["commanded"])
    for x in held:  # the follower is commanded to stay where it was when the person asked, and it does
        assert np.array_equal(x["commanded"], first) and np.array_equal(x["applied"], first), x
        assert x["source"] == "scripted_skill" and x["call"] == ""
    # the leader started away from the follower and was brought to it, with torque on, before the cue
    assert np.abs(np.asarray(rest) - seen["held"]).max() > 0.3
    assert seen["torque"] is True
    assert np.abs(np.asarray(seen["leader"]) - seen["held"]).max() <= r.machine.settings.match_tol
    assert events(r.read(), "takeover_start")[0]["data"] == {"arm": ROLE}
