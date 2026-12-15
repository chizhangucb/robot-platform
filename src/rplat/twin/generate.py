"""Generate sim episodes for co-training, and refuse a set whose actions do not match the real demos.

``cotraining_data`` needs a twin at L3 (``rplat twin decide``). A lower twin is refused by that name. Real demos
are the train episodes of a revision whose source is ``real``, read through ``TrainingView``. No real demo is a
refusal, not a pass. Each generated episode is a sim session with source ``generated`` and a provenance that
names the twin, the scene that ran (read back from the model) and the generator settings. The session is published
only after the comparison passes, and only while the demo files still have the bytes that were read. Every episode
records its own start (seed, ball, tray, arm), so a reproduction starts where it started.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import signal
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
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


@contextmanager
def _signals_deferred() -> Iterator[None]:
    """SIGINT and SIGTERM, from any thread of the process, wait until the block is done, then are delivered.

    Python runs signal handlers in the main thread only, whichever thread the OS gave the signal to, so swapping
    the handlers there holds them for the whole process (a per-thread mask does not). Off the main thread there is
    nothing to swap: a handler never runs in this thread. This only shortens the cleanup's exposure; what makes it
    safe is that every step is in the run journal and is finished again by the next open (``generate_journal``).
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    held: list[int] = []
    state = {"open": True}
    previous: dict[int, Any] = {}

    def hold(signum: int, frame: Any) -> None:
        if state["open"]:
            held.append(signum)
            return
        # the block is over but this handler is not swapped back yet (a signal stopped the swap): put the old one
        # back and act as it
        prev = previous.get(signum, signal.SIG_DFL)
        signal.signal(signum, prev if prev is not None else signal.SIG_DFL)
        if callable(prev):
            prev(signum, frame)
        elif prev == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            signal.raise_signal(signum)

    try:  # swapped inside the try, each one recorded before it is swapped: a stop part way still swaps back
        for s in (signal.SIGINT, signal.SIGTERM):
            previous[s] = signal.getsignal(s)
            signal.signal(s, hold)
        yield
    finally:
        state["open"] = False
        for s, h in previous.items():
            signal.signal(s, h)
        if held:
            signal.raise_signal(held[0])


def _raw_folder(ds: Any, out_dir: Any) -> Path:
    """``out_dir`` must be the raw session folder a rebuild of this home reads (``ds.raw_dir``, else
    ``<home>/sessions``). A generated session written anywhere else would be dropped by that rebuild while its
    derivation stayed, so any other folder is refused by name, before anything runs."""
    raw = getattr(ds, "raw_dir", None) or (Path(ds.home) / "sessions" if getattr(ds, "home", None) else None)
    if raw is None:
        raise GenerateRefused("the datasets name no raw session folder, so a rebuild could not find the generated "
                              "session: refusing to generate")
    if out_dir is None or Path(out_dir).resolve() != Path(raw).resolve():
        raise GenerateRefused(f"generated sessions go to the raw session folder {raw}, the one a rebuild reads; "
                              f"{out_dir} is another folder, where a rebuild would lose the session while its "
                              "derivation stayed")
    return Path(raw)


def _staging_dir(out_dir: Path) -> Path:
    """Next to the publish directory, never inside it. ``rebuild`` scans the publish directory."""
    from rplat.data.index import STAGING_DIR_NAME

    return Path(out_dir).parent / STAGING_DIR_NAME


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


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stop_run(ds: Any, run: Any, lock: Any) -> None:
    """Finish this run after anything stopped it (``generate_journal.finish``): committed when its switch landed,
    else rolled back, its journal last. Signals wait until it is done. Whatever stops it here anyway (kill -9, an
    error) leaves the journal, and the next open finishes the same way."""
    from rplat.data import generate_journal as gj

    done = False
    try:
        with _signals_deferred():
            with ds.index._locked():
                try:
                    on_disk = gj.read_run(ds.index.root, run.run_id)
                except gj.RunJournalError:
                    on_disk = None
                done = gj.finish(ds.index, ds.meta, on_disk or run)
            ds.refresh()
    finally:
        lock.release(remove=done)


def generate(ds: Any, revision: Any, scene: Any, state: Any, settings: GeneratorSettings, *, twin_id: str,
             out_dir: Path, station_id: str, snapshot_id: str, snapshot_digest: str,
             before_commit: Callable[[], None] | None = None) -> Generated:
    """Roll ``settings.count`` episodes, compare them to the revision's real demos, and publish the session.

    All or nothing, with one commit point: the index switch (``Index.publish``). Before it, a run journal is
    written, the draft is written in the staging folder, moved into ``out_dir`` and its derivation recorded; the
    switch then lists the rows. A failure, Ctrl-C or SIGTERM (from any thread) before the switch removes all of it;
    one after it leaves the committed set, as ``rplat import`` does. A run stopped where nothing can clean up
    (kill -9) is finished by the next open or rebuild (``rplat.data.generate_journal``).

    ``before_commit`` runs after the comparison and before the file is written, so a test can change the demos
    and see the write refused. A refusal leaves no file.
    """
    in_main = threading.current_thread() is threading.main_thread()
    previous_term = signal.getsignal(signal.SIGTERM) if in_main else None
    if in_main:
        signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return _generate(ds, revision, scene, state, settings, twin_id=twin_id, out_dir=out_dir,
                         station_id=station_id, snapshot_id=snapshot_id, snapshot_digest=snapshot_digest,
                         before_commit=before_commit)
    finally:
        if in_main:
            signal.signal(signal.SIGTERM, previous_term)


def _generate(ds: Any, revision: Any, scene: Any, state: Any, settings: GeneratorSettings, *, twin_id: str,
              out_dir: Path, station_id: str, snapshot_id: str, snapshot_digest: str,
              before_commit: Callable[[], None] | None) -> Generated:
    import time

    from rplat.data import generate_journal as gj
    from rplat.data.loader import training_view
    from rplat.data.revision import make_derivation
    from rplat.schema import new_id

    assessment = require_decision(scene, state, DECISION)
    if not isinstance(twin_id, str) or not twin_id.strip():
        raise GenerateRefused(f"the twin has no id, got {twin_id!r}")
    twin_id = twin_id.strip()
    if revision.task_id is None:
        raise GenerateRefused(f"revision {revision.id} has no task")
    if assessment.scene_digest != scene.digest():
        raise GenerateRefused("the assessed scene digest does not match the scene")
    ds.index.finish_generates(ds.meta)  # a run that stopped earlier is finished before this one reads anything
    view = training_view(ds, revision)  # checks on: a refused revision never becomes a demo set
    _demo_stations(ds, view, station_id)
    real = real_demo_actions(view)
    demo_episodes = tuple(ep.id for ep in view.episodes if ep.source == "real")
    demo_sessions = sorted({ep.session_id for ep in view.episodes if ep.source == "real"})
    if not demo_sessions:
        raise GenerateRefused("no real demos in the training view")
    token = _demo_token(ds, demo_sessions)
    out_dir = _raw_folder(ds, out_dir)
    digest = settings.digest()
    started = time.perf_counter()
    gen = SimGenerator(count=settings.count, steps=settings.steps, seed=settings.seed, hz=settings.hz,
                       shift_joint=settings.shift_joint, shift_rad=settings.shift_rad, twin_id=twin_id,
                       scene_digest=assessment.scene_digest, settings_digest=digest, task=revision.task_id,
                       scene=scene)
    try:
        pairs = list(gen.rollouts(settings.count))
    except SimGenError as e:
        raise GenerateRefused(str(e)) from None
    elapsed = time.perf_counter() - started
    if len(pairs) != settings.count:
        raise GenerateRefused(f"the generator returned {len(pairs)} episodes, not {settings.count}")
    episodes = [ep for ep, _ in pairs]
    rolls = [r for _, r in pairs]
    ran = {r.scene_digest for r in rolls}
    if ran != {assessment.scene_digest}:
        raise GenerateRefused(f"the scene that ran ({', '.join(sorted(d[:12] for d in ran))}) is not the assessed "
                              f"twin scene {assessment.scene_digest[:12]}")
    compare_actions(generated_actions(episodes), real, mean_tol=settings.mean_tol_rad,
                    std_tol=settings.std_tol_rad)
    if before_commit is not None:
        before_commit()
    _guard_demos(ds, revision, demo_episodes, token)
    prov = provenance(twin_id, rolls[0].scene_digest, digest)  # the scene read back from the model that ran
    if any(dict(ep.rights).get("origin") != prov for ep in episodes):
        raise GenerateRefused("a generated episode's provenance is not the scene that ran")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    staging = _staging_dir(out_dir)
    staging.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex
    session_id = new_id("ses")
    ids = tuple(new_id("ep") for _ in episodes)
    final = (out_dir / f"{session_id}.mcap").resolve()
    draft = (staging / f"{run_id}.mcap").resolve()
    for p in (final, draft):
        if p.exists():
            raise GenerateRefused(f"{p} already exists")
    drv = make_derivation(workspace_id=revision.workspace_id, operation="twin_generate", params={
        "decision": DECISION, "settings": settings.to_dict(), "settings_digest": digest,
        "twin_id": twin_id, "scene_digest": rolls[0].scene_digest, "provenance": prov,
        "episode_ids": list(ids), "demo_revision": revision.id}, source_ids=tuple(demo_sessions),
        source_digests=dict(token), output_id=session_id)
    run = gj.Run(run_id, gj.STAGED, session_id, str(draft), str(final), drv.id)
    lock = gj.begin(ds.index.root, run)  # from here every step is in the journal
    try:
        run = _publish(ds, revision, run, lock, episodes, rolls, ids, drv, prov, demo_episodes, token,
                       station_id=station_id, snapshot_id=snapshot_id, snapshot_digest=snapshot_digest,
                       twin_id=twin_id, digest=digest, hz=settings.hz)
    finally:
        lock.release()  # a no-op after _stop_run; else the journal stays and the next open finishes the run
    ds.paths[session_id] = final
    rate = (len(ids) / elapsed * 60.0) if elapsed > 0 else float("inf")
    return Generated(session_id, ids, prov, digest, rolls[0].scene_digest, twin_id, elapsed, rate, str(final),
                     drv.id)


def _publish(ds: Any, revision: Any, run: Any, lock: Any, episodes: Sequence[Any], rolls: Sequence[Any],
             ids: Sequence[str], drv: Any, prov: str, demo_episodes: Sequence[str], token: Mapping[str, str], *,
             station_id: str, snapshot_id: str, snapshot_digest: str, twin_id: str, digest: str, hz: float) -> Any:
    """Write, move, record and switch, each step after the journal says it may happen; then close the run."""
    from rplat.data import generate_journal as gj

    session_id, run_id = run.session_id, run.run_id
    draft, final = Path(run.draft), Path(run.final)
    try:
        _write_generated(draft, episodes, rolls, ids, session_id=session_id, run_id=run_id,
                         workspace_id=revision.workspace_id, station_id=station_id, snapshot_id=snapshot_id,
                         snapshot_digest=snapshot_digest, task_id=revision.task_id,
                         task_version=revision.task_version, twin_id=twin_id, settings_digest=digest,
                         hz=hz, provenance_text=prov)
        # the demos can change while the session is being written; check again before anything is recorded
        _guard_demos(ds, revision, demo_episodes, token)
        built = ds.index._prepare(draft, str(final))  # read back from the bytes that will be published
        _check_built(built, session_id, ids, prov, run_id)
        run = gj.mark_publishing(ds.index.root, run)
        os.replace(draft, final)
        _fsync_dir(final.parent)
        ds.meta.put(drv)
        # the commit point: one index switch lists the rows; the demos are checked again under its lock
        ds.index.publish([built], check=lambda: _guard_demos(ds, revision, demo_episodes, token), own_run=run_id)
    except BaseException:
        _stop_run(ds, run, lock)
        raise
    _stop_run(ds, run, lock)  # committed: closes the journal
    return run


def _check_built(built: Any, session_id: str, ids: Sequence[str], prov: str, run_id: str) -> None:
    """The rows the switch will publish are the session that was written, every episode generated with this
    provenance, and the file names this run."""
    if built.session.id != session_id:
        raise GenerateRefused(f"the file holds session {built.session.id}, not {session_id}")
    if tuple(e.id for e in built.episodes) != tuple(ids):
        raise GenerateRefused(f"the file holds episodes {[e.id for e in built.episodes]}, not the ones written")
    if built.generate_run != run_id:
        raise GenerateRefused(f"the file's generate marker names run {built.generate_run!r}, not {run_id}")
    for e in built.episodes:
        if e.source != "generated":
            raise GenerateRefused(f"episode {e.id} reads back as {e.source!r}, not generated")
        if e.rights.provenance != prov:
            raise GenerateRefused(f"episode {e.id} provenance is {e.rights.provenance!r}, not the generator's")


def _write_generated(path: Path, episodes: Sequence[Any], rolls: Sequence[Any], ids: Sequence[str], *,
                     session_id: str, run_id: str, provenance_text: str, **kw: Any) -> None:
    """Write one sealed session of generated episodes. Each episode's initial condition is its own start, read
    back from the model after the reset (seed, ball pose, tray position, arm), tagged with the twin, the scene that
    ran and the generator. The file records the run that wrote it (``generate_journal.MARKER``).

    ``SourceEpisode`` is frozen, so the start travels beside the episode in its rollout.
    """
    from rplat.data.generate_journal import MARKER
    from rplat.data.session import SessionMeta, SessionWriter

    if not (len(rolls) == len(episodes) == len(ids)):
        raise GenerateRefused(f"{len(rolls)} rollouts and {len(ids)} ids for {len(episodes)} episodes")
    hz = kw["hz"]
    period = round(1e9 / hz)
    _check_times(episodes, period)
    first = episodes[0].frames[0].time_ns
    clock = _Clock(first)
    meta = SessionMeta(session_id=session_id, workspace_id=kw["workspace_id"], station_id=kw["station_id"],
                       snapshot_id=kw["snapshot_id"], snapshot_digest=kw["snapshot_digest"], mode="sim",
                       started_at_ns=first)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise GenerateRefused(f"{path} already exists")
    w = SessionWriter(path, meta, clock_ns=clock, markers={MARKER: {"run_id": run_id, "session_id": session_id}})
    try:
        w.add_arm(ROLE, JOINTS, hz)
        for ep, rolled, eid in zip(episodes, rolls, ids):
            start = ep.frames[0].time_ns
            end = ep.frames[-1].time_ns
            if not rolled.start or rolled.start.get("seed") != rolled.seed:
                raise GenerateRefused(f"rollout of seed {rolled.seed} has no start read back from the model")
            ic = {**rolled.start, "tags": [f"twin:{kw['twin_id']}", f"scene:{rolled.scene_digest}",
                                           f"generator:{kw['settings_digest']}"]}
            clock.t = start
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
                   task_id: str, seed: int, steps: int, hz: float = HZ,
                   record_start: bool = True) -> tuple[str, str, tuple[float, float, float], bool]:
    """One scripted episode recorded as source ``sim``, for a later failure replay. Returns session id, episode
    id, ball position and whether the task succeeded. The initial condition is the start read back after the reset;
    with ``record_start`` False only the seed is recorded, as an episode of an older writer is."""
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
                        initial_condition=ep.start if record_start else {"seed": seed})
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
