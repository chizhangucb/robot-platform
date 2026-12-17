"""The ``rule`` tier: skills picked by the words of the instruction, in the order the instruction names them.

Each rule is ``{"skill": name, "when": [words], "args": {...}}``. A rule fires when any of its words (or phrases)
appears in the instruction as a whole word, case ignored; underscores in a word match a space too. Without rules,
every tool has the implicit rule "its own name". The plan is the fired rules ordered by where their first word
appears; a skill fires at most once. Nothing fires: no steps (the caller refuses an empty plan; this tier never
guesses a skill). A rule that fires for a skill the tools do not list refuses the whole plan.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import Planner, PlanStep, register


@register("planner", "rule")
class RulePlanner(Planner):
    """Keyword rules from config map the instruction to skills, in the order it names them. No model."""

    tier = "rule"

    def __init__(self, rules: Sequence[Mapping[str, Any]] | None = None):
        out = []
        for i, r in enumerate(rules or ()):
            if not isinstance(r, Mapping) or set(r) - {"skill", "when", "args"} or not isinstance(r.get("skill"), str):
                raise ValueError(f"rule {i} must be {{skill, when, args}} with a skill name, got {r!r}")
            when = r.get("when", [r["skill"]])
            when = [when] if isinstance(when, str) else when
            if not isinstance(when, (list, tuple)) or not when or not all(isinstance(w, str) and w.strip()
                                                                          for w in when):
                raise ValueError(f"rule {i}: when must be one or more words")
            args = r.get("args", {})
            if not isinstance(args, Mapping):
                raise ValueError(f"rule {i}: args must be a mapping")
            out.append((r["skill"], tuple(when), dict(args)))
        self.rules: tuple[tuple[str, tuple[str, ...], dict[str, Any]], ...] = tuple(out)

    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]:
        from rplat.adapters.planner._plan import check_steps, mentions, tool_names

        names = tool_names(tools)
        if not names or not isinstance(instruction, str):
            return []
        rules = self.rules or tuple((n, (n,), {}) for n in names)
        fired: dict[str, tuple[int, int, dict[str, Any], str]] = {}
        for order, (skill, words, args) in enumerate(rules):
            at = mentions(instruction, words)
            if at is None:
                continue
            if skill not in fired or (at, order) < fired[skill][:2]:
                fired[skill] = (at, order, args, next(w for w in words if mentions(instruction, [w]) == at))
        ranked = sorted(fired.items(), key=lambda kv: kv[1][:2])
        checked = check_steps([{"skill": s, "args": v[2]} for s, v in ranked], tools)
        return [PlanStep(skill=c["skill"], args=c["args"], note=f"rule: the instruction says {v[3]!r}")
                for c, (_, v) in zip(checked, ranked)]

    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        from rplat.adapters.planner._plan import evidence_check

        return evidence_check(context)
