"""In-memory pipeline step: drops invalid and short episodes, emits trimmed derived copies of the rest."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register


@register("pipeline_step", "fake")
class FakeTrim(PipelineStep):
    """Drop invalid and short episodes; trim one frame off each end of the rest. Tests only."""

    CAPABILITIES = frozenset({"derives"})
    FAKE = True
    OPERATION = "fake_trim"
    VERSION = 1

    def example_params(self) -> Mapping[str, Any]:
        return {"min_frames": 3}

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.schema import derived_id

        min_frames = int(params.get("min_frames", 3))
        kept, dropped, derived = [], {}, []
        for ep in episodes:
            if "invalid" in ep.validity_flags:
                dropped[ep.id] = "flagged invalid"
            elif ep.num_frames < min_frames:
                dropped[ep.id] = f"{ep.num_frames} frames, fewer than {min_frames}"
            else:
                kept.append(ep.id)
                body = ep.model_dump() | {
                    "id": derived_id("ep", ep.id, self.OPERATION, str(self.VERSION)),
                    "derived_from": ep.id, "num_frames": ep.num_frames - 2}
                derived.append(type(ep).model_validate(body))
        return StepOutput(kept=tuple(kept), dropped=dropped, derived=tuple(derived),
                          artifacts={"kept": len(kept), "dropped": len(dropped)})
