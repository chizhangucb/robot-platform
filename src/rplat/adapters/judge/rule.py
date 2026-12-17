"""Rule judge: the trivial detector that runs beside any learned judge. Plain rules on a few facts, no model."""
from __future__ import annotations

from typing import Any

from rplat.slots import Evidence, Judge, Verdict, register

END_REASONS = ("finished", "aborted", "stop_latch")


@register("judge", "rule")
class RuleJudge(Judge):
    """Success only when the episode finished and the task's success signal says done; the reason names the cause.

    Facts: ``end_reason`` (how the episode ended), ``in_tray`` (the success signal, a bool), ``alerts`` (the monitors
    that fired in the episode). A missing or unclear fact is unknown, never a guess."""

    CAPABILITIES = frozenset({"confidence"})
    KIND = "rule"

    def normalized_config(self) -> dict[str, Any]:
        """Its full parameter set, defaults filled in (``judge_validation.judge_digest``): it takes none."""
        return {}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        ep = "ep_000000000000000{}"
        return [(Evidence(ep.format(0), "ball_into_tray", {"end_reason": "finished", "in_tray": True, "alerts": []}),
                 "success"),
                (Evidence(ep.format(1), "ball_into_tray", {"end_reason": "finished", "in_tray": False,
                                                           "alerts": ["stuck"]}), "failure"),
                (Evidence(ep.format(2), "ball_into_tray", {"end_reason": "stop_latch", "alerts": []}), "failure"),
                (Evidence(ep.format(3), "ball_into_tray", {"end_reason": "finished", "alerts": []}), "unknown")]

    def judge(self, evidence: Evidence) -> Verdict:
        f = evidence.facts
        end = f.get("end_reason")
        if end not in END_REASONS:
            return Verdict("unknown", f"no clear end reason (got {end!r})", 0.0)
        if "alerts" not in f:
            return Verdict("unknown", "the monitors' alerts were not reported (an empty list says none fired)", 0.0)
        alerts = f["alerts"]
        if not isinstance(alerts, (list, tuple)) or not all(isinstance(a, str) for a in alerts):
            return Verdict("unknown", f"alerts is not a list of monitor names: {alerts!r}", 0.0)
        seen = f" ({', '.join(sorted(set(alerts)))} fired)" if alerts else ""
        if end == "stop_latch":
            return Verdict("failure", f"System 0's stop latch ended the episode{seen}", 1.0)
        if end == "aborted":
            return Verdict("failure", f"the episode was aborted before its end{seen}", 1.0)
        done = f.get("in_tray")
        if not isinstance(done, bool):
            return Verdict("unknown", f"the episode finished but its success signal is {done!r}{seen}", 0.0)
        if done:
            return Verdict("success", f"finished with the ball in the tray{seen}", 1.0)
        return Verdict("failure", f"finished without the ball in the tray{seen}", 1.0)
