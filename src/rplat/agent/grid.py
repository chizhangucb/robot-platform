"""The plain grid search an Experimenter is measured against: the same search space, the same budget, the same
fence, the same rounds and the same independent re-run of its claim. Nothing adaptive.

The grid is every point of the space (the product of each knob's values, knobs in the space's order). With a budget
of at least that many points it runs them all, in order. With a smaller budget it runs ``budget`` points spread
evenly over that order (``plan``): the first, the last and evenly between, so the run is deterministic and the
same for every run of the same space and budget. When its points are done (or its budget is used) it claims the
round with the best selection score, the earliest on a tie, if that score is above the baseline's; otherwise it
stops without a claim. It replies with the same tool calls an agent would, so the fence checks its calls the same way.
"""
from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any

from rplat.agent.fence import check_space, config_key, space_data


def points(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every point of the space, in product order."""
    sp = space_data(check_space(space))
    knobs = list(sp)
    return [dict(zip(knobs, combo)) for combo in itertools.product(*(sp[k] for k in knobs))]


def plan(space: Mapping[str, Sequence[Any]], budget: int) -> list[dict[str, Any]]:
    """The points the grid runs with ``budget`` rounds: all of them if they fit, else ``budget`` spread evenly."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError(f"the budget must be a whole number of rounds >= 1, got {budget!r}")
    pts = points(space)
    g = len(pts)
    if budget >= g:
        return pts
    if budget == 1:
        return [pts[(g - 1) // 2]]
    return [pts[round(i * (g - 1) / (budget - 1))] for i in range(budget)]


class GridArm:
    """The grid as an arm of a run: each turn, its next planned point not yet run, then its claim or a stop."""

    proposer = "grid"

    def __init__(self, space: Mapping[str, Sequence[Any]], budget: int):
        self.planned = plan(space, budget)

    def turn(self, status: Mapping[str, Any]) -> str:
        rounds = list(status["rounds"])
        tried = {config_key(r["config"]) for r in rounds}
        if status["budget"]["left"] > 0:
            for i, p in enumerate(self.planned):
                if config_key(p) not in tried:
                    return json.dumps({"tool": "run_round_v1", "args": {
                        "config": p, "hypothesis": f"grid point {i + 1} of {len(self.planned)}"}})
        done = [r for r in rounds if r.get("status") == "done" and r.get("selection")
            and r["selection"].get("rate") is not None]
        best = max(done, key=lambda r: (r["selection"]["rate"], -r["index"]), default=None)
        base = status["baseline"]["rate"]
        if best is not None and base is not None and best["selection"]["rate"] > base:
            return json.dumps({"tool": "claim_gain_v1", "args": {
                "round": best["index"], "hypothesis": f"the grid's best selection score, round {best['index']}"}})
        return json.dumps({"tool": "stop_v1", "args": {"reason": "no grid point beat the baseline on the selection "
                                                                 "set"}})
