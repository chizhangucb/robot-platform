"""Ground-truth judge for the sim6 ball into tray cell: reads where the physics put the ball."""
from __future__ import annotations

import math

from rplat.adapters.robot.sim6 import BALL_RADIUS, ball_in_tray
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
        ok = {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": [0.141, 0.162, 0.0], "ball_radius": BALL_RADIUS}
        no = {"ball_pos": [0.20, -0.08, 0.02], "tray_pos": [0.141, 0.162, 0.0], "ball_radius": BALL_RADIUS}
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
        inside = ball_in_tray(ball, tray, float(radius) if isinstance(radius, (int, float)) else BALL_RADIUS)
        if isinstance(flag, bool) and flag != inside:
            return Verdict("unknown", f"in_tray {flag} disagrees with the positions ({inside})", 0.0)
        where = f"ball at ({ball[0]:.3f}, {ball[1]:.3f}, {ball[2]:.3f}), tray at ({tray[0]:.3f}, {tray[1]:.3f})"
        return Verdict("success" if inside else "failure",
                       f"{where}: " + ("rests in the tray" if inside else "not in the tray"), 1.0)
