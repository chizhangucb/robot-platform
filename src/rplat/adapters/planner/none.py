"""The ``none`` tier: no planner. Runs a fixed skill sequence whatever the instruction says.

The baseline every planner is compared against (a scripted baseline first on every task, PLAN.md section 6). With
``sequence`` it plans exactly those skills, in that order, with their args; without it, every listed tool once, in
the order given. A sequence that names a skill the tools do not list is refused, never skipped.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import Planner, PlanStep, register


@register("planner", "none")
class NoPlanner(Planner):
    """A fixed skill sequence from config; reads no instruction. The planner baseline."""

    tier = "none"

    def __init__(self, sequence: Sequence[Any] | None = None):
        steps = []
        for i, s in enumerate(sequence or ()):
            if isinstance(s, str):
                s = {"skill": s}
            if not isinstance(s, Mapping) or not isinstance(s.get("skill"), str) or set(s) - {"skill", "args"}:
                raise ValueError(f"sequence step {i} must be a skill name or {{skill, args}}, got {s!r}")
            args = s.get("args", {})
            if not isinstance(args, Mapping):
                raise ValueError(f"sequence step {i}: args must be a mapping")
            steps.append((s["skill"], dict(args)))
        self.sequence: tuple[tuple[str, dict[str, Any]], ...] = tuple(steps)

    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]:
        from rplat.adapters.planner._plan import check_steps, tool_names

        names = tool_names(tools)
        if not names:
            return []
        if not self.sequence:
            return [PlanStep(skill=n, args={}, note="no planner: every skill in order") for n in names]
        checked = check_steps([{"skill": s, "args": a} for s, a in self.sequence], tools)
        return [PlanStep(skill=s["skill"], args=s["args"], note="no planner: the configured sequence")
                for s in checked]

    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        from rplat.adapters.planner._plan import evidence_check

        return evidence_check(context)
