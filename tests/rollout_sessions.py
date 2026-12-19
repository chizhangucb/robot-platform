"""Test sessions built from scripted System 0 rollouts on sim6, with the generator's own writer loop
(``rplat.twin.generate.write_rollouts``). They stood in production code until CHI-1005; tests are their only users.

``record_reference`` states its episodes as ``real``: the caller is who says these rows are the real demos, nothing
infers it from a path. ``record_failure`` records one episode as ``sim`` for a later failure replay.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from rplat.adapters.data_source.sim_generator import GEN_STEPS, HZ, iter_rollouts
from rplat.data.session import SessionMeta
from rplat.schema import new_id
from rplat.twin.generate import write_rollouts


class ReproduceError(ValueError):
    """record_failure could not roll the episode."""


def record_reference(
    path: Path,
    *,
    workspace_id: str,
    station_id: str,
    snapshot_id: str,
    snapshot_digest: str,
    task_id: str,
    seeds: Sequence[int],
    steps: int = GEN_STEPS,
    hz: float = HZ,
) -> tuple[str, list[str]]:
    """A sealed session of scripted episodes stated as source ``real``, for the distribution comparison. The
    rollout is the same System 0 path the generator uses, with no shift."""
    rolled = list(iter_rollouts(list(seeds), steps=steps, hz=hz))
    if len(rolled) != len(seeds):
        raise ValueError(f"reference rollout returned {len(rolled)} episodes, not {len(seeds)}")
    session_id = new_id("ses")
    ids = [new_id("ep") for _ in rolled]
    meta = SessionMeta(
        session_id=session_id,
        workspace_id=workspace_id,
        station_id=station_id,
        snapshot_id=snapshot_id,
        snapshot_digest=snapshot_digest,
        mode="teleop",
        started_at_ns=rolled[0].frames[0].time_ns,
    )
    write_rollouts(
        path,
        meta,
        rolled,
        ids,
        hz=hz,
        episode=lambda r: {
            "source": "real",
            "task_id": task_id,
            "task_version": 1,
            "initial_condition": {"seed": r.seed},
        },
    )
    return session_id, ids


def record_failure(
    path: Path,
    *,
    workspace_id: str,
    station_id: str,
    snapshot_id: str,
    snapshot_digest: str,
    task_id: str,
    seed: int,
    steps: int,
    hz: float = HZ,
    record_start: bool = True,
) -> tuple[str, str, tuple[float, float, float], bool]:
    """One scripted episode recorded as source ``sim``, for a later failure replay. Returns session id, episode
    id, ball position and whether the task succeeded. The initial condition is the start read back after the reset;
    with ``record_start`` False only the seed is recorded, as an episode of an older writer is."""
    rolled = list(iter_rollouts([seed], steps=steps, hz=hz))
    if len(rolled) != 1:
        raise ReproduceError("the failure rollout did not return one episode")
    ep = rolled[0]
    session_id, eid = new_id("ses"), new_id("ep")
    meta = SessionMeta(
        session_id=session_id,
        workspace_id=workspace_id,
        station_id=station_id,
        snapshot_id=snapshot_id,
        snapshot_digest=snapshot_digest,
        mode="sim",
        started_at_ns=ep.frames[0].time_ns,
    )
    write_rollouts(
        path,
        meta,
        rolled,
        [eid],
        hz=hz,
        episode=lambda r: {
            "source": "sim",
            "task_id": task_id,
            "task_version": 1,
            "initial_condition": r.start if record_start else {"seed": seed},
        },
    )
    return session_id, eid, ep.ball, ep.success
