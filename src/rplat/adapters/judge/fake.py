"""In-memory judge: a rule on one fact, ``in_tray``."""
from __future__ import annotations

from typing import Any

from rplat.slots import Evidence, Judge, Verdict, register


@register("judge", "fake")
class FakeJudge(Judge):
    """Success when the fact ``in_tray`` is true. Tests only."""

    CAPABILITIES = frozenset({"confidence"})
    FAKE = True
    KIND = "rule"

    def normalized_config(self) -> dict[str, Any]:
        """Its full parameter set, defaults filled in (``judge_validation.judge_digest``): it takes none."""
        return {}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        return [(Evidence("ep_0000000000000000", "ball_into_tray", {"in_tray": True}), "success"),
                (Evidence("ep_0000000000000001", "ball_into_tray", {"in_tray": False}), "failure")]

    def judge(self, evidence: Evidence) -> Verdict:
        v = evidence.facts.get("in_tray")
        if not isinstance(v, bool):
            return Verdict("unknown", "no in_tray fact", 0.0)
        return Verdict("success" if v else "failure", f"in_tray is {v}", 1.0)
