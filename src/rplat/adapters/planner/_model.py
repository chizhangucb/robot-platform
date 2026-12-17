"""The base of the model planner tiers (``fake_llm``, ``local_vlm``, ``frontier``): one prompt, one reply format,
one parser. Each tier only says how to get a completion (``complete``). Not registered (``_`` module)."""
from __future__ import annotations

from typing import Any

from rplat.slots import Planner, PlanStep


class ModelPlanner(Planner):
    """Asks a model for a plan as JSON and checks it against the tools. The reply is refused whole if it does not
    parse or names anything not listed (``rplat.adapters.planner._plan.parse``)."""

    CAPABILITIES = frozenset({"freeform"})

    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]:
        from rplat.adapters.planner._plan import SYSTEM, parse, prompt, tool_names

        if not tool_names(tools):
            return []
        steps = parse(self.complete(prompt(instruction, context, tools), system=SYSTEM), tools)
        return [PlanStep(skill=s["skill"], args=s["args"], note=s["note"]) for s in steps]

    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        """On stated evidence only, as every tier: a model is never asked whether a motion worked."""
        from rplat.adapters.planner._plan import evidence_check

        return evidence_check(context)
