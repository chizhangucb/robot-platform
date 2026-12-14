"""Pipeline step: curate, keep the episodes worth training on."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register

DEFAULTS = {"outcomes": (), "sources": (), "min_frames": 1, "max_frames": 0, "exclude_flags": ("invalid", "incomplete")}


@register("pipeline_step", "curate")
class Curate(PipelineStep):
    """Keep episodes by outcome, source and length; drop the rest with the rule that dropped them.

    Params: ``outcomes`` and ``sources`` (empty: any), ``min_frames``, ``max_frames`` (0: no limit) and
    ``exclude_flags`` (default invalid and incomplete). An episode flagged invalid is always dropped."""

    OPERATION = "curate"
    VERSION = 1

    def example_params(self) -> Mapping[str, Any]:
        return {"min_frames": 3}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.derive import take

        p = take(params, DEFAULTS, injected=("sessions", "roots"))
        flags = {*p["exclude_flags"], "invalid"}
        kept, dropped = [], {}
        for ep in episodes:
            bad = sorted(flags & set(ep.validity_flags))
            if bad:
                dropped[ep.id] = f"flagged {', '.join(bad)}"
            elif p["outcomes"] and ep.outcome not in p["outcomes"]:
                dropped[ep.id] = f"outcome {ep.outcome}, wanted {', '.join(p['outcomes'])}"
            elif p["sources"] and ep.source not in p["sources"]:
                dropped[ep.id] = f"source {ep.source}, wanted {', '.join(p['sources'])}"
            elif ep.num_frames < p["min_frames"]:
                dropped[ep.id] = f"{ep.num_frames} frames, fewer than {p['min_frames']}"
            elif p["max_frames"] and ep.num_frames > p["max_frames"]:
                dropped[ep.id] = f"{ep.num_frames} frames, more than {p['max_frames']}"
            else:
                kept.append(ep.id)
        return StepOutput(kept=tuple(kept), dropped=dropped, artifacts={"kept": len(kept), "dropped": len(dropped)})
