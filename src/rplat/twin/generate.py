"""Generate sim episodes for co-training, and refuse a set whose actions do not match the real demos.

``cotraining_data`` needs a twin at L3 (``rplat twin decide``). A lower twin is refused by that name. Real demos
are the train episodes of a revision whose source is ``real``, read through ``TrainingView``. No real demo is a
refusal, not a pass. Each generated episode is a sim session with source ``generated`` and a provenance that
names the twin, the scene digest and the generator settings. The session is ingested only after the comparison
passes, and only while the demo files still have the bytes that were read.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.adapters.data_source.sim_generator import (
    GEN_STEPS,
    HZ,
    JOINTS,
    MEAN_TOL_RAD,
    ROLE,
    STD_TOL_RAD,
    SimGenError,
    SimGenerator,
    provenance,
)
from rplat.twin.reproduce import require_decision

DECISION = "cotraining_data"
LICENSE = "internal"
OWNER = "rplat"
CONSENT = "sim-generated"


class GenerateRefused(ValueError):
    """The set was not written. The reason names the joint and the statistic, or what was missing."""


@dataclass(frozen=True)
class GeneratorSettings:
    """What a generated set was made with. The digest is part of every episode's provenance."""

    seed: int
    count: int
    steps: int = GEN_STEPS
    hz: float = HZ
    shift_joint: str | None = None
    shift_rad: float = 0.0
    mean_tol_rad: float = MEAN_TOL_RAD
    std_tol_rad: float = STD_TOL_RAD
    policy: str = "scripted"

    def __post_init__(self) -> None:
        from rplat.adapters.data_source.sim_generator import SimGenError, _hz, _shift, _whole

        try:
            _whole(self.seed, "seed", 0)
            _whole(self.count, "count", 1)
            _whole(self.steps, "steps", 1)
            _hz(self.hz)
            _shift(self.shift_joint, self.shift_rad)
        except SimGenError as e:
            raise GenerateRefused(str(e)) from None
        for what, v in (("mean_tol_rad", self.mean_tol_rad), ("std_tol_rad", self.std_tol_rad)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v >= 0):
                raise GenerateRefused(f"{what} must be a finite number >= 0, got {v!r}")
        if self.policy != "scripted":
            raise GenerateRefused(f"unknown policy {self.policy!r}; the generator runs the scripted policy")

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "count": self.count, "steps": self.steps, "hz": self.hz,
                "shift_joint": self.shift_joint, "shift_rad": self.shift_rad,
                "mean_tol_rad": self.mean_tol_rad, "std_tol_rad": self.std_tol_rad, "policy": self.policy}

    def digest(self) -> str:
        body = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(body.encode()).hexdigest()


def real_demo_actions(view: Any) -> dict[str, Any]:
    """Commanded actions of the view's real episodes, one column per ``role/joint``. Sim and generated
    episodes in the same view are not demos."""
    import numpy as np

    columns: dict[str, list] = {}
    sources: set[str] = set()
    real = 0
    for ep in view.episodes:
        sources.add(ep.source)
        if ep.source != "real":
            continue
        real += 1
        try:
            arrays = view.source.arrays(ep)
        except (KeyError, OSError, ValueError) as e:
            raise GenerateRefused(f"episode {ep.id} cannot be read: {e}") from None
        for role, (arm, lo, hi, ok) in arrays.items():
            if not arm.action_names:
                raise GenerateRefused(f"episode {ep.id}: arm {role} has no action names")
            idx = np.nonzero(ok)[0]
            if len(idx) == 0:
                continue
            block = np.asarray(arm.action[lo:hi][idx], dtype=float)
            if not np.isfinite(block).all():
                raise GenerateRefused(f"episode {ep.id}: a non-finite commanded action on {role}")
            for j, name in enumerate(arm.action_names):
                key = name if "/" in name else f"{role}/{name}"
                columns.setdefault(key, []).append(block[:, j])
    if real == 0:
        listed = ", ".join(sorted(sources)) or "none"
        raise GenerateRefused(f"no real demos in the training view (sources present: {listed})")
    if not columns:
        raise GenerateRefused("real demos have no trainable commanded actions to compare")
    return {k: np.concatenate(v) for k, v in columns.items()}


def generated_actions(episodes: Sequence[Any]) -> dict[str, Any]:
    """Commanded actions of generated episodes, keyed like the real demos (``role/joint``)."""
    import numpy as np

    if not episodes:
        raise GenerateRefused("the generator produced no episodes")
    names = episodes[0].action_names
    if not names:
        raise GenerateRefused("generated episodes have no action names")
    columns: dict[str, list] = {n: [] for n in names}
    for ep in episodes:
        if ep.source != "generated":
            raise GenerateRefused(f"a generated episode has source {ep.source!r}, not 'generated'")
        if ep.action_names != names:
            raise GenerateRefused("generated episodes do not share their action names")
        for frame in ep.frames:
            if frame.action is None or len(frame.action) != len(names):
                raise GenerateRefused("a generated frame has no action, or the wrong width")
            if not all(math.isfinite(x) for x in frame.action):
                raise GenerateRefused("a generated action is not finite")
            applied = frame.observations.get(f"{ROLE}/applied")
            if applied is None:
                raise GenerateRefused("a generated frame has no applied action from System 0")
            applied_t = tuple(float(x) for x in applied)
            if len(applied_t) != len(names) or not all(math.isfinite(x) for x in applied_t):
                raise GenerateRefused("a generated applied action is missing or not finite")
            for n, x in zip(names, frame.action):
                columns[n].append(float(x))
    return {k: np.asarray(v, dtype=float) for k, v in columns.items()}


def compare_actions(generated: Mapping[str, Any], real: Mapping[str, Any], *, mean_tol: float, std_tol: float) -> None:
    """Refuse when any joint's mean or standard deviation differs by more than the tolerance. Names each
    joint and statistic. An empty real set is refused here too."""
    import numpy as np

    if mean_tol < 0 or std_tol < 0 or not math.isfinite(mean_tol) or not math.isfinite(std_tol):
        raise GenerateRefused(f"tolerances must be finite and >= 0, got mean {mean_tol!r}, std {std_tol!r}")
    if not real:
        raise GenerateRefused("no real demos: the action distribution has nothing to compare against")
    if not generated:
        raise GenerateRefused("no generated actions to compare")
    names = sorted(set(generated) | set(real))
    missing_g = [n for n in names if n not in generated]
    missing_r = [n for n in names if n not in real]
    if missing_g or missing_r:
        raise GenerateRefused(f"joint sets differ: generated missing {missing_g or 'none'}, "
                              f"real demos missing {missing_r or 'none'}")
    problems = []
    for name in names:
        g = np.asarray(generated[name], dtype=float).reshape(-1)
        r = np.asarray(real[name], dtype=float).reshape(-1)
        if g.size < 2 or r.size < 2:
            problems.append(f"{name}: fewer than 2 samples (generated {g.size}, real {r.size})")
            continue
        if not np.isfinite(g).all() or not np.isfinite(r).all():
            problems.append(f"{name}: a non-finite action")
            continue
        g_mean, r_mean = float(g.mean()), float(r.mean())
        g_std, r_std = float(g.std(ddof=0)), float(r.std(ddof=0))
        if abs(g_mean - r_mean) > mean_tol:
            problems.append(f"{name} mean: generated {g_mean:.6f} vs real {r_mean:.6f} (limit {mean_tol})")
        if abs(g_std - r_std) > std_tol:
            problems.append(f"{name} std: generated {g_std:.6f} vs real {r_std:.6f} (limit {std_tol})")
    if problems:
        raise GenerateRefused("action distribution differs from the real demos: " + "; ".join(problems))


class _Clock:
    def __init__(self, t: int) -> None:
        self.t = t

    def __call__(self) -> int:
        return self.t


def _check_times(episodes: Sequence[Any], period_ns: int) -> None:
    last = -1
    for ep in episodes:
        if not ep.frames:
            raise GenerateRefused("a generated episode has no frames")
        times = [f.time_ns for f in ep.frames]
        if any(not isinstance(t, int) or isinstance(t, bool) or t <= last for t in times):
            raise GenerateRefused("generated frame times do not strictly increase")
        if any(times[i + 1] - times[i] != period_ns for i in range(len(times) - 1)):
            raise GenerateRefused(f"generated frames are not {period_ns} ns apart")
        last = times[-1]


def _demo_token(ds: Any, session_ids: Sequence[str]) -> dict[str, str]:
    token = {}
    for sid in session_ids:
        want = ds.expected_sha256(sid)
        if not want:
            raise GenerateRefused(f"real demo session {sid} has no recorded file hash")
        got = ds.raw_bytes(sid)[2]
        if got != want:
            raise GenerateRefused(f"real demo session {sid} on disk is not the file the index recorded")
        token[sid] = want
    return token


def _guard_demos(ds: Any, revision: Any, episode_ids: Sequence[str], token: Mapping[str, str]) -> None:
    """Refuse when a real demo changed, or may no longer be trained on, since it was read."""
    from rplat.data.revision import use_problem

    _same_demos(ds, token)
    for eid in episode_ids:
        why = use_problem(ds, revision, eid)
        if why:
            raise GenerateRefused(why)


def _same_demos(ds: Any, token: Mapping[str, str]) -> None:
    for sid, want in token.items():
        got = ds.raw_bytes(sid)[2]
        if got != want:
            raise GenerateRefused(f"real demo session {sid} changed after it was read (sha256 {got[:12]}, was "
                                  f"{want[:12]}): the generated set was not written")


@dataclass(frozen=True)
class Generated:
    session_id: str
    episode_ids: tuple[str, ...]
    provenance: str
    settings_digest: str
    scene_digest: str
    twin_id: str
    elapsed_s: float
    episodes_per_min: float
    path: str
    derivation_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "episode_ids": list(self.episode_ids), "provenance": self.provenance,
                "settings_digest": self.settings_digest, "scene_digest": self.scene_digest, "twin_id": self.twin_id,
                "elapsed_s": self.elapsed_s, "episodes_per_min": self.episodes_per_min, "path": self.path,
                "derivation_id": self.derivation_id, "decision": DECISION, "count": len(self.episode_ids)}


def _on_sigterm(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def _staging_dir(out_dir: Path) -> Path:
    """Next to the publish directory, never inside it. ``rebuild`` scans the publish directory."""
    return Path(out_dir).parent / "twin-generate-staging"


def _index_names(index: Any, path: Path) -> bool:
    """True when a session row names this file. A path that cannot be resolved is treated as named, so cleanup
    does not delete it."""
    try:
        key = str(path.resolve())
    except OSError:
        return True
    try:
        sessions = index.sessions()
    except Exception:
        return True
    for session in sessions:
        for name in (session.raw_log_key, getattr(session, "recovered_log_key", None)):
            if name and name == key:
                return True
    return False


def _drop_own_derivation(meta: Any, derivation_id: str) -> None:
    """Remove the derivation this run just stored, because the publish is being rolled back.

    Write-once rows are not edited. This is the rollback of a row that never became a finished generate.
    A missing row is left missing.
    """
    store = meta
    while hasattr(store, "store"):
        store = store.store
    kind = "derivation"
    db = getattr(store, "_db", None)
    if db is not None and hasattr(db, "rows"):
        with db.lock:
            db.rows.pop((kind, derivation_id), None)
            db.versions.pop((kind, derivation_id), None)
            for srcs in db.links.values():
                srcs.pop(derivation_id, None)
            for srcs in getattr(db, "fences", {}).values():
                srcs.pop(derivation_id, None)
        return
    sql = db if db is not None and hasattr(db, "Session") else store
    if not hasattr(sql, "Session"):
        raise GenerateRefused(f"cannot roll back derivation {derivation_id}: the meta store has no row table")
    from sqlalchemy import delete

    from rplat.adapters.meta._sql import Fence, Link, Row

    with sql._lock, sql.Session.begin() as s:
        s.execute(delete(Link).where(Link.src_id == derivation_id))
        s.execute(delete(Fence).where(Fence.src_id == derivation_id))
        s.execute(delete(Row).where(Row.kind == kind, Row.id == derivation_id))


def _cleanup_failed_generate(ds: Any, session_id: str | None, paths: Sequence[Path],
                             derivation_id: str | None = None) -> None:
    """Drop this run's index rows and its derivation, then delete only files the index does not name."""
    if derivation_id is not None:
        _drop_own_derivation(ds.meta, derivation_id)
    if session_id is not None:
        try:
            ds.index.drop_session(session_id)
        except Exception:
            if any(_index_names(ds.index, p) for p in paths):
                raise
        ds.paths.pop(session_id, None)
        ds._captured = None
    for path in paths:
        if path.is_file() and not _index_names(ds.index, path):
            path.unlink()


def _demo_stations(ds: Any, view: Any, station_id: str) -> None:
    """Real demos must have been recorded on the twin's station. The station is the session's, not a guess from
    the file name."""
    if not isinstance(station_id, str) or not station_id.strip():
        raise GenerateRefused(f"the twin has no station, got {station_id!r}")
    station_id = station_id.strip()
    bad = []
    for ep in view.episodes:
        if ep.source != "real":
            continue
        try:
            recorded = ds.index.session(ep.session_id).station_id
        except (KeyError, AttributeError) as e:
            raise GenerateRefused(f"episode {ep.id} has no session, so its station is unknown") from e
        if recorded != station_id:
            bad.append(f"{ep.id} on {recorded}")
    if bad:
        raise GenerateRefused(f"real demos were recorded on another station, not the twin's station {station_id}: "
                              + ", ".join(bad))


def generate(ds: Any, revision: Any, scene: Any, state: Any, settings: GeneratorSettings, *, twin_id: str,
             out_dir: Path, station_id: str, snapshot_id: str, snapshot_digest: str,
             before_commit: Callable[[], None] | None = None) -> Generated:
    """Roll ``settings.count`` episodes, compare them to the revision's real demos, and ingest the session.

    The session is written in a staging directory first, then published with ``Index.ingest`` (the same commit
    ``rplat import`` and revise use). The derivation is written only after that publish. A failure, including
    Ctrl-C and SIGTERM, removes only what this run staged.

    ``before_commit`` runs after the comparison and before the file is written, so a test can change the demos
    and see the write refused. A refusal leaves no file.
    """
    import time

    from rplat.data.loader import training_view
    from rplat.data.revision import make_derivation

    from rplat.data.index import STAGING_MCAP_PREFIX

    previous_term = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _on_sigterm)
    draft: Path | None = None
    final: Path | None = None
    session_id: str | None = None
    own_draft = False
    own_final = False
    own_derivation: str | None = None
    try:
        try:
            assessment = require_decision(scene, state, DECISION)
            if not isinstance(twin_id, str) or not twin_id.strip():
                raise GenerateRefused(f"the twin has no id, got {twin_id!r}")
            if revision.task_id is None:
                raise GenerateRefused(f"revision {revision.id} has no task")
            if assessment.scene_digest != scene.digest():
                raise GenerateRefused("the assessed scene digest does not match the scene")
            view = training_view(ds, revision)  # checks on: a refused revision never becomes a demo set
            _demo_stations(ds, view, station_id)
            real = real_demo_actions(view)
            demo_episodes = tuple(ep.id for ep in view.episodes if ep.source == "real")
            demo_sessions = sorted({ep.session_id for ep in view.episodes if ep.source == "real"})
            if not demo_sessions:
                raise GenerateRefused("no real demos in the training view")
            token = _demo_token(ds, demo_sessions)
            digest = settings.digest()
            started = time.perf_counter()
            gen = SimGenerator(count=settings.count, steps=settings.steps, seed=settings.seed, hz=settings.hz,
                               shift_joint=settings.shift_joint, shift_rad=settings.shift_rad, twin_id=twin_id.strip(),
                               scene_digest=assessment.scene_digest, settings_digest=digest, task=revision.task_id,
                               scene=scene)
            try:
                episodes = list(gen.episodes(settings.count))
            except SimGenError as e:
                raise GenerateRefused(str(e)) from None
            elapsed = time.perf_counter() - started
            if len(episodes) != settings.count:
                raise GenerateRefused(f"the generator returned {len(episodes)} episodes, not {settings.count}")
            seeds = [settings.seed + i for i in range(len(episodes))]
            compare_actions(generated_actions(episodes), real, mean_tol=settings.mean_tol_rad,
                            std_tol=settings.std_tol_rad)
            if before_commit is not None:
                before_commit()
            _guard_demos(ds, revision, demo_episodes, token)
            prov = provenance(twin_id.strip(), assessment.scene_digest, digest)
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            staging = _staging_dir(out_dir)
            staging.mkdir(parents=True, exist_ok=True)
            draft = staging / f"{STAGING_MCAP_PREFIX}{os.getpid()}-{uuid.uuid4().hex}.mcap"
            if draft.exists():
                raise GenerateRefused(f"{draft} already exists")
            own_draft = True  # from here the path is ours, including a signal raised as the write returns
            session_id, ids = _write_with_seeds(
                draft, episodes, seeds, workspace_id=revision.workspace_id, station_id=station_id,
                snapshot_id=snapshot_id, snapshot_digest=snapshot_digest, task_id=revision.task_id,
                task_version=revision.task_version, twin_id=twin_id.strip(), scene_digest=assessment.scene_digest,
                settings_digest=digest, hz=settings.hz, provenance_text=prov)
            final = out_dir / f"{session_id}.mcap"
            if final.exists():
                raise GenerateRefused(f"{final} already exists")
            # the demos can change while the session is being written; check again before anything is recorded
            _guard_demos(ds, revision, demo_episodes, token)
            # publish from staging. the index names the final path; the file moves there only after the rows commit
            built = ds.index.ingest(draft, raw_log_key=str(final.resolve()), meta=ds.meta)
            if built.session.id != session_id:
                raise GenerateRefused(f"indexed session {built.session.id} is not the file's {session_id}")
            ds.refresh()
            indexed_ids = tuple(e.id for e in ds.index.episodes(session_id))
            if indexed_ids != tuple(ids):
                raise GenerateRefused(f"indexed episodes {indexed_ids} are not the ones written")
            for e in ds.index.episodes(session_id):
                if e.source != "generated":
                    raise GenerateRefused(f"episode {e.id} was indexed as {e.source!r}, not generated")
                if e.rights.provenance != prov:
                    raise GenerateRefused(f"episode {e.id} provenance is {e.rights.provenance!r}, not the generator's")
            own_final = True
            os.replace(draft, final)
            own_draft = False
            ds.paths[session_id] = final
            drv = make_derivation(workspace_id=revision.workspace_id, operation="twin_generate", params={
                "decision": DECISION, "settings": settings.to_dict(), "settings_digest": digest,
                "twin_id": twin_id.strip(), "scene_digest": assessment.scene_digest, "provenance": prov,
                "episode_ids": list(ids), "demo_revision": revision.id}, source_ids=tuple(demo_sessions),
                source_digests=dict(token), output_id=session_id)
            own_derivation = drv.id  # set before put, so a signal as put returns still rolls this row back
            ds.meta.put(drv)
        except BaseException:
            paths = [p for p, owned in ((draft, own_draft), (final, own_final)) if owned and p is not None]
            if paths or session_id is not None or own_derivation is not None:
                _cleanup_failed_generate(ds, session_id, paths, own_derivation)
            raise
    finally:
        signal.signal(signal.SIGTERM, previous_term)
    rate = (len(ids) / elapsed * 60.0) if elapsed > 0 else float("inf")
    return Generated(session_id, ids, prov, digest, assessment.scene_digest, twin_id.strip(), elapsed, rate,
                     str(final), drv.id)


def _write_with_seeds(path: Path, episodes: Sequence[Any], seeds: Sequence[int], *, provenance_text: str,
                      **kw: Any) -> tuple[str, tuple[str, ...]]:
    """Write one sealed session. Each episode's seed is in its initial condition.

    ``SourceEpisode`` is frozen, so the seed travels beside the episode instead of on it.
    """
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id

    if len(seeds) != len(episodes):
        raise GenerateRefused(f"{len(seeds)} seeds for {len(episodes)} episodes")
    hz = kw["hz"]
    period = round(1e9 / hz)
    _check_times(episodes, period)
    first = episodes[0].frames[0].time_ns
    clock = _Clock(first)
    session_id = new_id("ses")
    meta = SessionMeta(session_id=session_id, workspace_id=kw["workspace_id"], station_id=kw["station_id"],
                       snapshot_id=kw["snapshot_id"], snapshot_digest=kw["snapshot_digest"], mode="sim",
                       started_at_ns=first)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise GenerateRefused(f"{path} already exists")
    w = SessionWriter(path, meta, clock_ns=clock)
    ids: list[str] = []
    try:
        w.add_arm(ROLE, JOINTS, hz)
        for ep, seed in zip(episodes, seeds):
            start = ep.frames[0].time_ns
            end = ep.frames[-1].time_ns
            ic = {"seed": seed, "tags": [f"twin:{kw['twin_id']}", f"scene:{kw['scene_digest']}",
                                        f"generator:{kw['settings_digest']}"]}
            clock.t = start
            eid = new_id("ep")
            ids.append(eid)
            w.begin_episode(eid, source="generated", t_ns=start, task_id=kw["task_id"],
                            task_version=kw["task_version"], initial_condition=ic, provenance=provenance_text,
                            license=LICENSE, owner=OWNER, consent=CONSENT)
            state = [0.0] * len(JOINTS)
            for i, frame in enumerate(ep.frames):
                clock.t = frame.time_ns
                state = [float(x) for x in frame.observations[f"{ROLE}/joint_states"]]
                applied = [float(x) for x in frame.observations[f"{ROLE}/applied"]]
                w.joint_states(ROLE, frame.time_ns, state, [0.0] * len(JOINTS))
                w.action_commanded(ROLE, frame.time_ns, list(frame.action))
                w.action_applied(ROLE, frame.time_ns, applied)
                w.control_step(ROLE, frame.time_ns, i, control_source="scripted_skill",
                               takeover_phase="autonomous", applied_time_ns=frame.time_ns)
            clock.t = end
            w.end_episode(t_ns=end)
            after = end + period
            clock.t = after
            w.joint_states(ROLE, after, state, [0.0] * len(JOINTS))
            w.poll()
        w.close()
    except BaseException:
        w.abandon()
        path.unlink(missing_ok=True)
        raise
    return session_id, tuple(ids)


def record_reference(path: Path, *, workspace_id: str, station_id: str, snapshot_id: str, snapshot_digest: str,
                     task_id: str, seeds: Sequence[int], steps: int = GEN_STEPS, hz: float = HZ) -> tuple[str, list[str]]:
    """A sealed session of scripted episodes stated as source ``real``, for the distribution comparison.

    The rollout is the same System 0 path the generator uses, with no shift. The caller is who states that
    these rows are the real demos. This function does not infer that from the path.
    """
    from rplat.adapters.data_source.sim_generator import iter_rollouts
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id

    rolled = list(iter_rollouts(list(seeds), steps=steps, hz=hz))
    if len(rolled) != len(seeds):
        raise GenerateRefused(f"reference rollout returned {len(rolled)} episodes, not {len(seeds)}")
    period = round(1e9 / hz)
    first = rolled[0].frames[0].time_ns
    clock = _Clock(first)
    session_id = new_id("ses")
    meta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station_id,
                       snapshot_id=snapshot_id, snapshot_digest=snapshot_digest, mode="teleop",
                       started_at_ns=first)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = SessionWriter(path, meta, clock_ns=clock)
    ids = []
    try:
        w.add_arm(ROLE, JOINTS, hz)
        for ep in rolled:
            start, end = ep.frames[0].time_ns, ep.frames[-1].time_ns
            eid = new_id("ep")
            ids.append(eid)
            clock.t = start
            w.begin_episode(eid, source="real", t_ns=start, task_id=task_id, task_version=1,
                            initial_condition={"seed": ep.seed})
            state = [0.0] * len(JOINTS)
            for i, frame in enumerate(ep.frames):
                clock.t = frame.time_ns
                state = list(frame.state)
                w.joint_states(ROLE, frame.time_ns, state, [0.0] * len(JOINTS))
                w.action_commanded(ROLE, frame.time_ns, list(frame.commanded))
                w.action_applied(ROLE, frame.time_ns, list(frame.applied))
                w.control_step(ROLE, frame.time_ns, i, control_source="scripted_skill",
                               takeover_phase="autonomous", applied_time_ns=frame.time_ns)
            clock.t = end
            w.end_episode(t_ns=end)
            after = end + period
            clock.t = after
            w.joint_states(ROLE, after, state, [0.0] * len(JOINTS))
            w.poll()
        w.close()
    except BaseException:
        w.abandon()
        path.unlink(missing_ok=True)
        raise
    return session_id, ids


def record_failure(path: Path, *, workspace_id: str, station_id: str, snapshot_id: str, snapshot_digest: str,
                   task_id: str, seed: int, steps: int, hz: float = HZ) -> tuple[str, str, tuple[float, float, float], bool]:
    """One scripted episode recorded as source ``sim``, for a later failure replay. Returns session id, episode
    id, ball position and whether the task succeeded."""
    from rplat.adapters.data_source.sim_generator import iter_rollouts
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id

    rolled = list(iter_rollouts([seed], steps=steps, hz=hz))
    if len(rolled) != 1:
        raise ReproduceError("the failure rollout did not return one episode")
    ep = rolled[0]
    period = round(1e9 / hz)
    first = ep.frames[0].time_ns
    clock = _Clock(first)
    session_id, eid = new_id("ses"), new_id("ep")
    meta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station_id,
                       snapshot_id=snapshot_id, snapshot_digest=snapshot_digest, mode="sim", started_at_ns=first)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = SessionWriter(path, meta, clock_ns=clock)
    try:
        w.add_arm(ROLE, JOINTS, hz)
        clock.t = first
        w.begin_episode(eid, source="sim", t_ns=first, task_id=task_id, task_version=1,
                        initial_condition={"seed": seed})
        state = list(ep.frames[0].state)
        for i, frame in enumerate(ep.frames):
            clock.t = frame.time_ns
            state = list(frame.state)
            w.joint_states(ROLE, frame.time_ns, state, [0.0] * len(JOINTS))
            w.action_commanded(ROLE, frame.time_ns, list(frame.commanded))
            w.action_applied(ROLE, frame.time_ns, list(frame.applied))
            w.control_step(ROLE, frame.time_ns, i, control_source="scripted_skill", takeover_phase="autonomous",
                           applied_time_ns=frame.time_ns)
        end = ep.frames[-1].time_ns
        clock.t = end
        w.end_episode(t_ns=end)
        after = end + period
        clock.t = after
        w.joint_states(ROLE, after, state, [0.0] * len(JOINTS))
        w.poll()
        w.close()
    except BaseException:
        w.abandon()
        path.unlink(missing_ok=True)
        raise
    return session_id, eid, ep.ball, ep.success


class ReproduceError(ValueError):
    """record_failure could not roll the episode."""
