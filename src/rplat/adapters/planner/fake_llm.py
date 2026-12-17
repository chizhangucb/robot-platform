"""The ``fake_llm`` tier: a stand-in for a model planner that runs the model tiers' whole path (prompt, reply, parse,
check) with no model and no network.

Its completion is deterministic: for a planning prompt it names the listed skills in the order the instruction
mentions them, as the reply format asks. ``replies`` scripts the exact completions instead, one per call, so a test
can hand the parser a malformed or hostile reply; once they run out, the call is refused. Tests only.
"""
from __future__ import annotations

import json
from collections.abc import Sequence

from rplat.adapters.planner._model import ModelPlanner
from rplat.slots import register

PREFIX = "Plan this task.\n"


@register("planner", "fake_llm")
class FakeLLMPlanner(ModelPlanner):
    """A deterministic fake model behind the model planner path. Tests only."""

    FAKE = True
    tier = "rule"  # what it really is: words matched, no model

    def __init__(self, replies: Sequence[str] | None = None):
        if replies is not None and (isinstance(replies, str) or not all(isinstance(r, str) for r in replies)):
            raise ValueError("replies must be a list of strings")
        self._replies = None if replies is None else list(replies)
        self.prompts: list[tuple[str, str]] = []  # (system, prompt) of every call, for tests

    def complete(self, prompt: str, system: str = "") -> str:
        from rplat.adapters.planner._plan import mentions

        self.prompts.append((system, prompt))
        if self._replies is not None:
            if not self._replies:
                raise RuntimeError("fake_llm: no scripted reply left")
            return self._replies.pop(0)
        if not prompt.startswith(PREFIX):
            return f"fake completion of {len(prompt)} characters"
        body = json.loads(prompt[len(PREFIX):])
        hits = []
        for i, s in enumerate(body["skills"]):
            at = mentions(body["instruction"], [s["name"]])
            if at is not None:
                hits.append((at, i, s["name"]))
        steps = [{"skill": n, "args": {}, "note": "named in the instruction"} for _, _, n in sorted(hits)]
        return json.dumps({"steps": steps})
