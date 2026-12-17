"""Human label judge: the outcome a person gave the episode. The reference other judges are validated against."""
from __future__ import annotations

from typing import Any

from rplat.slots import Evidence, Judge, Verdict, register

#: the facts a person's label arrives in. ``rplat.eval.judge_validation`` keeps them from any judge it validates
HUMAN_FACTS = ("human_label", "labeler")


@register("judge", "human")
class HumanJudge(Judge):
    """Success or failure exactly as a named person labelled the episode. No label, or no labeller, is unknown.

    Facts: ``human_label`` (``success`` or ``failure``) and ``labeler`` (who gave it: a member id). Anything else,
    a blank labeller or a label outside those two words, is unknown, never read as either."""

    KIND = "person"
    #: the facts that are its own truth: validation shows it only these
    TRUTH_FACTS = HUMAN_FACTS

    def normalized_config(self) -> dict[str, Any]:
        """Its full parameter set, defaults filled in (``judge_validation.judge_digest``): it takes none."""
        return {}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        ep = "ep_000000000000000{}"
        return [(Evidence(ep.format(0), "ball_into_tray", {"human_label": "success", "labeler": "mem_0000000000000001"}),
                 "success"),
                (Evidence(ep.format(1), "ball_into_tray", {"human_label": "failure", "labeler": "mem_0000000000000001"}),
                 "failure"),
                (Evidence(ep.format(2), "ball_into_tray", {"human_label": "success"}), "unknown"),
                (Evidence(ep.format(3), "ball_into_tray", {"human_label": "maybe", "labeler": "mem_0000000000000001"}),
                 "unknown")]

    def judge(self, evidence: Evidence) -> Verdict:
        f = evidence.facts
        label, who = f.get("human_label"), f.get("labeler")
        if label is None:
            return Verdict("unknown", "no person labelled this episode")
        if label not in ("success", "failure"):
            return Verdict("unknown", f"the person's label is {label!r}, not success or failure")
        if not isinstance(who, str) or not who.strip():
            return Verdict("unknown", f"a {label} label with no named labeller does not count")
        return Verdict(label, f"labelled {label} by {who.strip()}")
