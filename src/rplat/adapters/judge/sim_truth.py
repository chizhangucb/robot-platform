"""Ground-truth judge for the sim6 ball into tray cell: reads where the physics put the ball."""
from __future__ import annotations

import math

from rplat.adapters.robot.sim6 import BALL_RADIUS, REST_SPEED, SETTLE_S, ball_in_tray
from rplat.slots import Evidence, Judge, Verdict, register


def _xyz(v, n=3):
    try:
        out = tuple(float(x) for x in v)
    except (TypeError, ValueError):
        return None
    return out if len(out) >= n and all(math.isfinite(x) for x in out) else None


@register("judge", "sim_truth")
class SimTruthJudge(Judge):
    """Success when the ball rests inside the tray, from the simulator's own positions. Sim only, no guess."""

    CAPABILITIES = frozenset({"confidence"})
    KIND = "ground_truth"

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        ok = {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": [0.141, 0.162, 0.0], "ball_radius": BALL_RADIUS,
              "ball_speed": 0.0, "settled_s": 0.5}
        no = {"ball_pos": [0.20, -0.08, 0.02], "tray_pos": [0.141, 0.162, 0.0], "ball_radius": BALL_RADIUS,
              "ball_speed": 0.0, "settled_s": 0.0}
        return [(Evidence("ep_0000000000000000", "ball_into_tray", ok), "success"),
                (Evidence("ep_0000000000000001", "ball_into_tray", no), "failure")]

    def judge(self, evidence: Evidence) -> Verdict:
        f = evidence.facts
        ball, tray = _xyz(f.get("ball_pos")), _xyz(f.get("tray_pos"), 2)
        flag = f.get("in_tray")
        if ball is None or tray is None:
            if isinstance(flag, bool):  # the robot's own call, with no positions to check it against
                return Verdict("success" if flag else "failure", f"simulator says in_tray is {flag}", 0.9)
            return Verdict("unknown", "no ball and tray positions in the evidence", 0.0)
        radius = f.get("ball_radius", BALL_RADIUS)
        radius = float(radius) if isinstance(radius, (int, float)) else BALL_RADIUS
        where = f"ball at ({ball[0]:.3f}, {ball[1]:.3f}, {ball[2]:.3f}), tray at ({tray[0]:.3f}, {tray[1]:.3f})"
        settled, speed = f.get("settled_s"), f.get("ball_speed")
        if ball[2] < -0.01:
            out, why = "failure", "the ball fell off the table"
        elif not ball_in_tray(ball, tray, radius):
            out, why = "failure", "not in the tray"
        elif isinstance(settled, (int, float)) and not isinstance(settled, bool):
            ok = settled >= SETTLE_S - 1e-9
            out, why = ("success", "rests in the tray") if ok else ("failure", f"in the tray but not at rest for {SETTLE_S} s")
        elif isinstance(speed, (int, float)) and not isinstance(speed, bool):
            ok = speed < REST_SPEED
            out, why = ("success", "rests in the tray") if ok else ("failure", "in the tray but still moving")
        else:
            return Verdict("unknown", f"{where}: in the tray, but nothing says whether it is at rest", 0.0)
        if isinstance(flag, bool) and flag != (out == "success"):
            return Verdict("unknown", f"in_tray {flag} disagrees with the positions ({out})", 0.0)
        return Verdict(out, f"{where}: {why}", 1.0)
