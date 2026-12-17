"""The ``frontier`` tier: a hosted frontier model plans the task. Claude through the Anthropic API today.

Needs ``ANTHROPIC_API_KEY``; without it the adapter is unavailable and its conformance test skips naming that
variable. Every call costs money, so nothing in CI or the sim build runs it (Chi approves the live run, build plan
"Gates that wait on Chi"). ``model`` defaults to ``claude-opus-5-5``. The server-side refusal fallback is on
(``fallbacks="default"``); a reply that still ends in a refusal, or has no text, is refused here, never read as an
empty plan. ``provider`` other than ``anthropic`` is refused by name: GPT and Gemini are not built.
"""
from __future__ import annotations

from rplat.adapters.planner._model import ModelPlanner
from rplat.slots import register

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


@register("planner", "frontier")
class FrontierPlanner(ModelPlanner):
    """A hosted frontier model (Claude) plans from the instruction and the skill list."""

    CAPABILITIES = frozenset({"freeform", "vision"})
    REQUIRES = ("env:ANTHROPIC_API_KEY", "pkg:anthropic")
    BLOCKS = "the frontier planner tier"
    tier = "frontier"

    def __init__(self, provider: str = "anthropic", model: str = DEFAULT_MODEL, effort: str = "low",
                 max_tokens: int = 4096, client=None):
        if provider != "anthropic":
            raise ValueError(f"frontier: provider {provider!r} is not built; only anthropic is")
        if effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"frontier: effort {effort!r} is not low, medium, high, xhigh or max")
        self.provider, self.model, self.effort, self.max_tokens = provider, model, effort, int(max_tokens)
        self._client = client  # tests may hand in a stand-in; otherwise built on first use

    def _sdk(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def complete(self, prompt: str, system: str = "") -> str:
        kw = {"system": system} if system else {}
        r = self._sdk().beta.messages.create(
            model=self.model, max_tokens=self.max_tokens, betas=[FALLBACK_BETA], fallbacks="default",
            output_config={"effort": self.effort}, messages=[{"role": "user", "content": prompt}], **kw)
        if getattr(r, "stop_reason", None) == "refusal":
            details = getattr(r, "stop_details", None)
            raise RuntimeError(f"frontier: the model declined ({getattr(details, 'category', None) or 'no category'})")
        if getattr(r, "stop_reason", None) == "max_tokens":
            raise RuntimeError(f"frontier: the reply was cut at max_tokens ({self.max_tokens})")
        text = "".join(b.text for b in getattr(r, "content", ()) if getattr(b, "type", None) == "text")
        if not text:
            raise RuntimeError("frontier: the reply has no text")
        return text
