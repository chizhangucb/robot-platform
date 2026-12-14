"""Pipeline step: mix sources with weights."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register

DEFAULTS = {"weights": {}}


@register("pipeline_step", "mix")
class Mix(PipelineStep):
    """Set how much each episode source counts. ``weights`` maps a source (real, sim, generated) to a weight; the
    revision stores them (a weight of 0 too, and every source of the input that was given one) and the training
    view hands each frame its episode's source weight. A source with weight 0 or none is dropped, so a mix of real
    and sim names both. Episodes flagged invalid are dropped."""

    OPERATION = "mix"
    VERSION = 2

    def example_params(self) -> Mapping[str, Any]:
        return {"weights": {"real": 1.0, "sim": 0.5}}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import take

        w = {str(k): float(v) for k, v in take(params, DEFAULTS, injected=("sessions", "roots"))["weights"].items()}
        if any(v < 0 or v != v for v in w.values()):
            raise ValueError("a mix weight is a number from 0 up")
        kept, dropped = [], {}
        for ep in episodes:
            if "invalid" in ep.validity_flags:
                dropped[ep.id] = "flagged invalid"
            elif w.get(ep.source, 0.0) <= 0:
                dropped[ep.id] = f"source {ep.source} has no weight in the mix"
            else:
                kept.append(ep.id)
        present = {s: w[s] for s in dict.fromkeys(e.source for e in episodes) if s in w}
        return StepOutput(kept=tuple(kept), dropped=dropped, artifacts={"mix": present, "kept": len(kept)})
