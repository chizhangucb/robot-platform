"""Pipeline step: normalization stats over the training episodes."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register


@register("pipeline_step", "stats")
class Stats(PipelineStep):
    """Compute per-column count, mean, std, min and max over every frame that may train.

    Params: ``sessions`` maps a session id to its raw file; ``train`` (optional) names the episodes to compute over,
    the rest pass through unused. An episode whose raw data cannot be read is dropped with the reason. Artifacts:
    ``stats``, the numbers (the runner stores them as a ``NormStats`` against the final revision)."""

    OPERATION = "stats"
    VERSION = 1

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import take
        from rplat.data.loader import FrameSource
        from rplat.data.stats import compute

        take(params, {}, injected=("sessions", "roots", "train"))
        files = params.get("sessions", {})
        use = set(params["train"]) if "train" in params else None
        src = FrameSource(files)
        kept, dropped, over = [], {}, []
        for ep in episodes:
            if "invalid" in ep.validity_flags:
                dropped[ep.id] = "flagged invalid"
                continue
            if use is not None and ep.id not in use:
                kept.append(ep.id)
                continue
            try:
                src.arrays(ep)
            except (KeyError, OSError, ValueError) as e:
                dropped[ep.id] = f"cannot read its raw data: {e}"
                continue
            kept.append(ep.id)
            over.append(ep)
        stats = compute(src, over) if over else {}
        return StepOutput(kept=tuple(kept), dropped=dropped, artifacts={"stats": stats, "episodes": len(over)})
