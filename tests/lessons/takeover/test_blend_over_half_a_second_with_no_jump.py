"""Lesson (takeover): the follower blends into the person's control and back into the policy over 0.5 s, and no
step at any handover is larger than System 0 allows (nothing is clamped)."""

import numpy as np
import pytest
from takeover_kit import FOLLOWER_WP0, RATE, Hand, Holds, ScriptedOperator, rig, runs, ticks, worst_step

from rplat.station.blend import step_cap


def blends(rows):
    out, cur = [], []
    for x in rows:
        if x["phase"] == "blend":
            cur.append(x)
        elif cur:
            out.append(cur)
            cur = []
    return out + ([cur] if cur else [])


def person_on(r):
    """A hand that brings the leader near the follower while the takeover syncs, then to the pre-position."""
    real = r.device.read

    def read():
        if r.machine.state in ("sync", "cued") and r.machine._held is not None:
            r.device.goal = r.machine._held[r.machine._idx] + 0.01  # near it, never exactly on it
        elif r.machine.state in ("blend_in", "takeover_start", "correcting"):
            r.device.goal = np.asarray(FOLLOWER_WP0)
        return real()

    r.device.read = read


@pytest.mark.parametrize(
    "device,drive,policy", [("sim_leader", True, "scripted"), ("hand", False, "scripted"), ("sim_leader", True, "far")]
)
def test_blends_last_half_a_second_and_no_step_is_over_the_limit(tmp_path, device, drive, policy):
    r = rig(
        tmp_path,
        device=device,
        leader_drive=drive,
        operator=ScriptedOperator(1.0, 1.0),
        episode_s=6.0,
        policy=Holds() if policy == "far" else None,
        leader_waypoints=(FOLLOWER_WP0,),
    )
    if isinstance(r.device, Hand):
        person_on(r)
    res = r.run()[0]
    assert res.end_reason == "finished", res
    rows = ticks(r.read())
    assert runs([x["phase"] for x in rows])[-5:] == ["correcting", "handback", "pause", "blend", "autonomous"]
    b = blends(rows)
    assert len(b) == 2, [len(x) for x in b]
    assert all(len(x) >= round(0.5 * RATE) for x in b), [len(x) for x in b]  # each runs at least its 0.5 s
    cap = step_cap(r.limits.max_step, r.limits.max_speed, 1 / RATE, r.machine.settings.step_margin)
    frac = float((cap / np.asarray(r.limits.max_step)).max())
    assert frac < 1.0
    assert worst_step(rows, r.limits.max_step, "commanded") <= frac + 1e-9
    assert worst_step(rows, r.limits.max_step, "applied") <= frac + 1e-9
    assert not [x for x in rows if x["phase"] != "autonomous" and "clamped" in x["flags"]]
    if policy == "far":  # the policy's rows were far from the arm: the cap held the blend back, it never jumped
        assert len(b[1]) > round(0.5 * RATE) + 5
