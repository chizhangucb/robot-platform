"""Pipeline step: the integrity gate at the point of use. Episodes of a session that failed the gate never go on."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PipelineStep, StepOutput, register


@register("pipeline_step", "integrity")
class IntegrityGate(PipelineStep):
    """Keep episodes whose session passed the integrity gate; drop the rest, naming the failed check.

    Params: ``sessions`` maps a session id to its raw file; ``exceptions`` is an optional list of recorded
    ``CheckException`` records. A session with no file is dropped (there is nothing to check it against); an
    episode flagged ``invalid`` is dropped; an episode whose session has only excepted checks is kept, and listed
    under the ``excepted`` artifact so a clean comparison can leave it out."""

    CAPABILITIES = frozenset()
    OPERATION = "integrity_gate"
    VERSION = 1

    def run(self, episodes: Sequence[Any], params: Mapping[str, Any]) -> StepOutput:
        from rplat.data.gate import GateConfig, gate_session

        files = params.get("sessions", {})
        excs = list(params.get("exceptions", ()))
        cfg = GateConfig(**params.get("config", {}))
        reports: dict[str, Any] = {}
        kept, dropped, excepted = [], {}, {}
        for ep in episodes:
            if "invalid" in ep.validity_flags:
                dropped[ep.id] = "flagged invalid"
                continue
            path = files.get(ep.session_id)
            if path is None:
                dropped[ep.id] = f"no raw file given for session {ep.session_id}, so no gate result"
                continue
            if ep.session_id not in reports:
                reports[ep.session_id] = gate_session(path, cfg, exceptions=excs)
            report = reports[ep.session_id]
            bad = report.failed_for(ep.id)
            if bad:
                dropped[ep.id] = "failed the integrity gate: " + "; ".join(
                    f"{c.name} ({(c.findings[0].stream or 'session')}: {c.findings[0].message})" for c in bad)
                continue
            kept.append(ep.id)
            ids = [f.excepted_by for c in report.excepted for f in c.findings if f.excepted_by]
            if ids:
                excepted[ep.id] = tuple(dict.fromkeys(ids))
        return StepOutput(kept=tuple(kept), dropped=dropped,
                          artifacts={"kept": len(kept), "dropped": len(dropped), "excepted": excepted})
