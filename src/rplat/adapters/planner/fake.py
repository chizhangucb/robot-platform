"""In-memory planner: picks the tools whose names appear in the instruction."""
from __future__ import annotations

from typing import Any

from rplat.slots import Planner, PlanStep, register


@register("planner", "fake")
class FakePlanner(Planner):
    """Keyword planner over the given tools. Tests only."""

    CAPABILITIES = frozenset({"freeform"})
    FAKE = True
    tier = "rule"

    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]:
        names = [t["name"] for t in tools]
        picked = [n for n in names if n in instruction] or names[:1]
        return [PlanStep(skill=n, args={}, note=f"named in: {instruction}") for n in picked]

    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        ok = context.get("success") is True
        return ok, "context says success" if ok else "no success in context"

    def complete(self, prompt: str, system: str = "") -> str:
        return f"fake completion of {len(prompt)} characters"
