"""Derivations: a recipe of pipeline steps turned into a chain of write-once revisions.

A recipe is config (``rplat data revise --recipe x.yaml``)::

    name: pick-v1
    task: task_xxxxxxxxxxxxxxxx
    sessions: [runs/a.mcap, runs/b.mcap]      # raw files, or session ids already in the index
    held_out: {fraction: 0.2, seed: 0}        # or {id: ho_...} or {episodes: [ep_...]}; omit to use what is locked
    steps:
      - step: integrity                       # any pipeline_step adapter, by name
      - step: trim_idle
        params: {pad_frames: 5}
      - step: curate
      - step: split
        params: {eval_fraction: 0.2}
      - step: stats                           # runs last, over the train split of the final revision

Each step but ``stats`` makes one revision from the one before it, with a ``Derivation`` that records the step, its
parameters, what it dropped and why, and the digest of what it read. The first revision is made from the raw
sessions (operation ``select``, with each raw file's hash). Held-out episodes are set aside before the steps run:
they never pass through a step, and a ``split`` step puts them in the revision's ``eval`` split. Every revision is
checked (``check_revision``) before it is stored; a refusal is logged and raises ``RevisionRefused``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rplat import yamlfile
from rplat.data.revision import (
    REFUSED_FLAGS,
    Datasets,
    RevisionRefused,
    canonical,
    check_revision,
    generated_reason,
    held_out_ids,
    held_out_sets,
    held_out_sessions,
    lock_held_out,
    log_refusal,
    make_derivation,
    new_revision,
    record_revision,
    store_dependent,
)
from rplat.schema import DatasetRevision, Episode, HeldOutSet, NormStats, Split, new_id

#: what a recipe's ``task`` is, and where an importer finds one (CHI-1006)
TASK_HELP = ("the id of the task the revision is for (task_ and 16 letters or digits). An episode with a task is "
             "picked only by a recipe for it; one with none, such as a LeRobot import's, by a recipe for any task. "
             "`rplat import lerobot` records a task for each dataset it imports and prints its id")
#: parameters the runner supplies to steps; a recipe cannot set them
INJECTED = frozenset({"sessions", "exceptions", "roots", "held_out", "held_sessions", "generated_sessions", "train"})
RECIPE_KEYS = frozenset({"name", "task", "task_version", "sessions", "held_out", "steps"})


def take(params: Mapping[str, Any], defaults: Mapping[str, Any], *, injected: Sequence[str] = tuple(sorted(INJECTED))) -> dict[str, Any]:
    """The step's own parameters with defaults filled in. An unknown name is refused: a typo in a recipe must not
    silently run the default."""
    allowed = set(defaults) | set(injected)
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"unknown parameter(s) {unknown}; this step takes {sorted(allowed)}")
    return {k: params.get(k, v) for k, v in defaults.items()}


def derived_episode(src: Episode, operation: str, version: int, params: Mapping[str, Any], **changes: Any) -> Episode:
    """A new episode made from ``src`` by one step, with an id fixed by the source, the step and its parameters
    (so running it again makes the same episode) and every validity flag of the source kept."""
    from rplat.schema import derived_id

    body = src.model_dump() | {"id": derived_id("ep", src.id, operation, str(version), canonical(dict(params))),
                               "derived_from": src.id} | changes
    return Episode.model_validate(body)


# ---------------------------------------------------------------- recipe


@dataclass(frozen=True)
class RecipeStep:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RevisionRecipe:
    name: str
    task: str
    steps: tuple[RecipeStep, ...]
    sessions: tuple[str, ...]
    held_out: Mapping[str, Any] = field(default_factory=dict)
    task_version: int | None = None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RevisionRecipe":
        if not isinstance(d, Mapping):
            raise ValueError("a recipe is a mapping")
        unknown = sorted({yamlfile.key_text(k) for k in d} - RECIPE_KEYS)
        if unknown:
            raise ValueError(f"unknown recipe key(s) {unknown}; expected {sorted(RECIPE_KEYS)}")
        for k in ("name", "task", "sessions"):
            if not d.get(k):
                raise ValueError(f"the recipe needs {k!r}" + (f": {TASK_HELP}" if k == "task" else ""))
        from rplat.schema.ids import is_id

        if not is_id(d["task"], "task"):
            raise ValueError(f"the recipe's task {d['task']!r} is not a task id: {TASK_HELP}")
        steps = []
        for i, s in enumerate(d.get("steps") or ()):
            if not isinstance(s, Mapping) or "step" not in s or set(s) - {"step", "params"}:
                raise ValueError(f"steps[{i}] is {{step: <name>, params: {{...}}}}")
            params = dict(s.get("params") or {})
            bad = sorted(set(params) & INJECTED)
            if bad:
                raise ValueError(f"steps[{i}] sets {bad}, which the runner supplies")
            steps.append(RecipeStep(str(s["step"]), params))
        if sum(s.name == "stats" for s in steps) > 1:
            raise ValueError("a recipe has at most one stats step")
        return cls(name=str(d["name"]), task=str(d["task"]), steps=tuple(steps),
                   sessions=tuple(str(x) for x in d["sessions"]), held_out=dict(d.get("held_out") or {}),
                   task_version=d.get("task_version"))

    @classmethod
    def load(cls, path: str | Path) -> "RevisionRecipe":
        try:
            d = yamlfile.load(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as e:
            # never str() of a decode error: it quotes a byte of the file; a YAML error names no value (yamlfile)
            why = (f"not UTF-8 at byte {e.start}" if isinstance(e, UnicodeDecodeError)
                   else e.strerror or type(e).__name__ if isinstance(e, OSError) else str(e))
            raise ValueError(f"{path}: cannot read the revision recipe: {' '.join(why.split())}") from None
        try:
            return cls.from_dict(d)
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from None


@dataclass
class Revised:
    revision: DatasetRevision
    revisions: list[DatasetRevision]
    stats: NormStats | None
    dropped: dict[str, str]
    held_out_set_id: str | None
    sessions: list[str]

    def to_dict(self) -> dict[str, Any]:
        r = self.revision
        return {"revision_id": r.id, "name": r.name, "digest": r.digest, "episodes": len(r.episode_ids),
                "train": len(r.episodes_in("train")) if r.splits else len(r.episode_ids),
                "eval": len(r.episodes_in("eval")), "held_out_set_id": self.held_out_set_id,
                "revisions": [x.id for x in self.revisions], "stats_id": self.stats.id if self.stats else None,
                "sessions": self.sessions, "dropped": self.dropped}

    def render(self) -> str:
        d = self.to_dict()
        lines = [f"revision {d['revision_id']} {d['name']}: {d['episodes']} episodes "
                 f"({d['train']} train, {d['eval']} eval), {len(self.dropped)} dropped",
                 f"  {len(self.revisions)} revision(s) in the chain, digest {d['digest'][:12]}"]
        if d["held_out_set_id"]:
            lines.append(f"  held-out set {d['held_out_set_id']}")
        if d["stats_id"]:
            lines.append(f"  norm stats {d['stats_id']}")
        return "\n".join(lines)


# ---------------------------------------------------------------- the runner


def _exceptions(ds: Datasets, workspace_id: str, sessions: Sequence[str], stations: Sequence[str]) -> list[Any]:
    from rplat.schema import CheckException

    out = []
    for key, vals in (("session_id", sessions), ("station_id", stations)):
        for v in vals:
            out.extend(e for e in ds.meta.find(CheckException, **{key: v}) if e.workspace_id == workspace_id)
    return out


def _bind_keys(ds: Datasets, built: Any, key: str) -> None:
    """Set the keys ``built``'s session is indexed under so each names its own bytes (CHI-981, F2). ``key`` is where
    the file was read. A raw key a store already holds for the session (the index's copy, then the meta store's) is
    kept only when the blob store's bytes under it hash to the ``raw_sha256`` of the file just read (retention goes
    on seeing that key as this session's); any other stored key names other bytes or none, so ``key`` replaces it,
    as before. A recovered copy's key is kept only when it names the copy (the copy sits at that key under home, or
    the blob store's bytes there hash to the copy's recorded hash); else it is the copy's own path, where
    ``recover_unsealed`` wrote it."""
    from rplat.data.revision import blob_sha256
    from rplat.schema import Session

    ses = built.session
    stored: list[str] = []
    if ds.index is not None:
        try:
            stored.append(ds.index.session(ses.id).raw_log_key or "")
        except KeyError:
            pass
    got = ds.meta.try_get(Session, ses.id)
    if got is not None:
        stored.append(got.raw_log_key or "")
    raw = next((k for k in dict.fromkeys(stored) if k and k != key and ses.raw_sha256
                and blob_sha256(ds, k) == ses.raw_sha256), key)
    rec = ses.recovered_log_key
    if built.recovery is not None and rec:
        copy = Path(built.recovery.path).resolve()
        want = built.recovery.derivation.params.get("recovered_sha256")
        at_home = ds.home is not None and (Path(ds.home) / rec).resolve() == copy
        if not at_home and not (want and blob_sha256(ds, rec) == want):
            rec = str(copy)
    if (raw, rec) != (ses.raw_log_key, ses.recovered_log_key):
        built.session = ses.model_copy(update={"raw_log_key": raw, "recovered_log_key": rec})


def _resolve_sources(ds: Datasets, sources: Sequence[str]) -> list[Episode]:
    """Index the raw files named (a path is ingested; an id must already be in the index) and return their
    captured episodes, in session then episode order. Each is the copy ``Datasets.captured`` reads, with only the
    allowed exports the export counts: every copy a step derives from it (``derived_episode`` keeps its source's
    allowed exports) and ``store_dependent`` writes is held to the same rule as the meta store's own copy (CHI-1135)."""
    from rplat.data.session import SessionReader

    ids: list[str] = []
    for s in sources:
        p = Path(s)
        if s.endswith(".mcap") or p.is_file():
            if ds.index is None:
                raise ValueError("raw files need an index to be read into: pass one")
            sid = SessionReader(p).meta.session_id
            home_sessions = (ds.home / "sessions").resolve() if ds.home else None
            # inside home/sessions: the key the index gives it; elsewhere: remember where it is
            key = f"sessions/{p.name}" if home_sessions == p.resolve().parent else str(p.resolve())
            # read once; the keys are bound to the digest of those bytes before anything is published (F2)
            built = ds.index._prepare(p, key)
            _bind_keys(ds, built, key)
            if built.recovery is not None:
                ds.meta.put(built.recovery.derivation)
            ds.index.publish([built])
            # a crashed file is read through its recovered copy, checked against the copy's own recorded hash
            ds.paths[sid] = built.recovery.path if built.recovery is not None else p
            ids.append(sid)
        else:
            ds.session(s)
            ids.append(s)
    ds.refresh()
    seen = list(dict.fromkeys(ids))
    by_session: dict[str, list[Episode]] = {}
    for e in ds.captured().values():  # one read of the index, the grants counted
        by_session.setdefault(e.session_id, []).append(e)
    return [e for sid in seen for e in sorted(by_session.get(sid, ()), key=lambda e: e.index)]


def revise(ds: Datasets, recipe: RevisionRecipe, *, member_id: str | None = None) -> Revised:
    """Run ``recipe``. Returns the final revision and the chain behind it; stores every record it made."""
    from rplat import slots
    from rplat.data.stats import store_stats

    known = slots.adapters("pipeline_step")
    for s in recipe.steps:
        if s.name not in known:
            raise ValueError(f"no pipeline step {s.name!r}; known: {sorted(known)}")
    episodes = _resolve_sources(ds, recipe.sessions)
    if not episodes:
        raise ValueError("the recipe's sessions hold no episodes")
    ws = episodes[0].workspace_id
    if {e.workspace_id for e in episodes} != {ws}:
        raise ValueError("the recipe's sessions are in different workspaces")
    sessions = list(dict.fromkeys(e.session_id for e in episodes))
    dropped: dict[str, str] = {}

    # held-out: locked first, so no step can see them
    ho = dict(recipe.held_out)
    if "id" in ho:
        chosen = ds.meta.get(HeldOutSet, ho["id"])
        if chosen.task_id != recipe.task or chosen.workspace_id != ws:
            raise ValueError(f"held-out set {chosen.id} is not for this task and workspace")
    elif ho:
        if member_id is None:
            raise ValueError("locking a held-out set needs a member: pass --member")
        eligible = [e.id for e in episodes if not set(REFUSED_FLAGS) & set(e.validity_flags)]
        lock_held_out(ds, workspace_id=ws, task_id=recipe.task, member_id=member_id,
                      episode_ids=ho.get("episodes", ()), fraction=float(ho.get("fraction", 0.0)),
                      seed=int(ho.get("seed", 0)), candidates=eligible)
    mine = held_out_sets(ds, ws, recipe.task)
    pinned = mine[-1] if mine else None
    held_ids = held_out_ids(ds, ws)  # under any task of the workspace
    held_sess = held_out_sessions(ds, ws)  # the whole session of a held-out episode is held out

    pool, held = [], []
    seen_generated: dict[str, str | None] = {}
    generated_ids = {e.id for e in episodes if generated_reason(ds, e.id, seen_generated)}
    generated = {e.session_id for e in episodes if e.id in generated_ids}
    for e in episodes:
        bad = [f for f in REFUSED_FLAGS if f in e.validity_flags]
        why = ds.gate_problem(e)
        if bad:
            dropped[e.id] = f"flagged {bad[0]}: never trains or scores"
        elif why:
            dropped[e.id] = f"failed the integrity gate: {why}"
        elif e.task_id is not None and e.task_id != recipe.task:
            dropped[e.id] = f"for task {e.task_id}, the recipe is for {recipe.task}"  # held out or not: never here
        elif e.session_id in held_sess and e.session_id in generated:
            dropped[e.id] = "generated, in a held-out session: generated data never scores, and held out never trains"
        elif e.session_id in held_sess:
            held.append(e)  # scored only: goes to the eval split
        else:
            pool.append(e)
    fraction = float(ho.get("fraction", 0.0)) if "id" not in ho else 0.0
    if fraction > 0.0 and pool and not held and {e.session_id for e in pool} <= generated:
        raise RevisionRefused([f"held_out fraction {fraction:g} was asked, but every session this recipe could hold "
                               "out is generated data, which never scores: nothing would be held out, so the "
                               "revision would have no held-out episode to score. Add captured sessions"])
    if not pool:
        raise RevisionRefused(["no episode left to build a revision from"
                               + ("; " + "; ".join(f"{k}: {v}" for k, v in list(dropped.items())[:3]) if dropped else "")])
    ds.mirror([*pool, *held])

    steps = [s for s in recipe.steps if s.name != "stats"]
    stats_step = next((s for s in recipe.steps if s.name == "stats"), None)
    sess_paths = {sid: str(ds.session_path(sid)) for sid in sessions}
    base_name = recipe.name if not steps else f"{recipe.name}~0:select"

    def store(rev: DatasetRevision, drv: Any) -> DatasetRevision:
        try:
            check_revision(ds, rev, drv)
        except RevisionRefused as e:
            log_refusal(ds, ws, str(e), revision=rev.name, operation=drv.operation, recipe=recipe.name)
            raise
        return record_revision(ds, rev, drv)

    # the first revision: the captured episodes, straight from the raw sessions
    rid, did = new_id("ds"), new_id("drv")
    held_pinned = pinned.id if pinned else None
    digests = {sid: ds.session(sid).raw_sha256 or "" for sid in sessions}
    drv = make_derivation(workspace_id=ws, operation="select", params={
        "recipe": recipe.name, "sessions": sessions, "dropped": dict(dropped),
        "held_out_episodes": sorted(e.id for e in held)}, source_ids=sessions, source_digests=digests,
        output_id=rid, derivation_id=did)
    base = new_revision(ds, revision_id=rid, workspace_id=ws, name=base_name, task_id=recipe.task,
                        task_version=recipe.task_version, episode_ids=[e.id for e in pool], derivation=drv,
                        held_out_set_id=held_pinned)
    cur_rev = store(base, drv)
    revisions = [cur_rev]
    # the steps see the source every reader uses (``episode_source``): generated when any stored marker says so, so
    # a curate or mix by source, and a step that derives episodes, treat generated data as generated
    cur = [e.model_copy(update={"source": "generated"}) if e.id in generated_ids else e for e in pool]
    splits: list[tuple[str, str, list[str]]] = []
    mix: dict[str, float] = {}
    stations = sorted({e.station_id for e in episodes})

    for i, step in enumerate(steps, start=1):
        impl = slots.create("pipeline_step", step.name)
        roots = {e.id: (e.derived_from or e.id) for e in cur}
        ctx: dict[str, Any] = {"sessions": sess_paths, "roots": roots}
        if step.name == "integrity":
            ctx["exceptions"] = _exceptions(ds, ws, sessions, stations)
        if step.name == "split":
            ctx["held_out"] = sorted(held_ids)
            ctx["held_sessions"] = sorted({e.session_id for e in held})  # this recipe's, which go to eval
            ctx["generated_sessions"] = sorted(generated)  # ``generated_reason``: these train whole, never score
        out = impl.run(cur, {**step.params, **ctx})
        by_id = {e.id: e for e in cur}
        unknown = [k for k in out.kept if k not in by_id]
        if unknown or set(out.kept) | set(out.dropped) != set(by_id):
            raise ValueError(f"step {step.name} did not account for every input episode")
        made = {d.derived_from: d for d in out.derived}
        mapping: dict[str, str | None] = {old: None for old in by_id}
        nxt = []
        for k in out.kept:
            e = made.get(k, by_id[k])
            mapping[k] = e.id
            nxt.append(e)
        if made:
            for e in made.values():
                store_dependent(ds, e, f"derived episode {e.id}")
        step_dropped = {k: v for k, v in out.dropped.items()}
        dropped.update(step_dropped)
        splits = [(n, r, [mapping[x] for x in ids if mapping.get(x)]) for n, r, ids in splits]
        if "splits" in out.artifacts:
            splits = [(s["name"], s["role"], list(s["episode_ids"])) for s in out.artifacts["splits"]]
        if "mix" in out.artifacts:
            mix = {k: float(v) for k, v in out.artifacts["mix"].items()}
        cur = nxt
        if not cur:
            raise RevisionRefused([f"step {step.name} left no episode: " + "; ".join(
                f"{k}: {v}" for k, v in list(step_dropped.items())[:3])])
        final = i == len(steps)
        ep_ids = [e.id for e in cur]
        split_objs = [Split(name=n, role=r, episode_ids=tuple(ids)) for n, r, ids in splits if ids]
        if split_objs and held:
            ev = next((s for s in split_objs if s.name == "eval"), None)
            held_eval = tuple(e.id for e in held)
            if ev is None:
                split_objs.append(Split(name="eval", role="eval", episode_ids=held_eval))
            else:
                split_objs = [s if s is not ev else Split(name="eval", role="eval", episode_ids=(*ev.episode_ids, *held_eval))
                              for s in split_objs]
            ep_ids = [*ep_ids, *(e.id for e in held)]
        rid, did = new_id("ds"), new_id("drv")
        drv = make_derivation(workspace_id=ws, operation=step.name, params={
            "params": dict(step.params), "version": impl.VERSION, "dropped": step_dropped, "derived": len(made),
            "artifacts": _small(out.artifacts)}, source_ids=[cur_rev.id],
            source_digests={cur_rev.id: cur_rev.digest}, output_id=rid, derivation_id=did)
        cand = new_revision(ds, revision_id=rid, workspace_id=ws,
                            name=recipe.name if final else f"{recipe.name}~{i}:{step.name}",
                            task_id=recipe.task, task_version=recipe.task_version, episode_ids=ep_ids,
                            splits=split_objs, mix=mix, parent_id=cur_rev.id, derivation=drv,
                            held_out_set_id=held_pinned)
        cur_rev = store(cand, drv)
        revisions.append(cur_rev)

    stats = None
    if stats_step is not None:
        impl = slots.create("pipeline_step", "stats")
        from rplat.data.revision import train_episode_ids

        train = set(train_episode_ids(cur_rev))
        eps = [ds.episode(e) for e in cur_rev.episode_ids if e in train]
        read_at = {sid: ds.raw_bytes(sid)[1:] for sid in sorted({e.session_id for e in eps})}  # checked by store()
        out = impl.run(eps, {**stats_step.params, "sessions": sess_paths, "train": sorted(train)})
        if out.dropped:
            raise RevisionRefused([f"stats could not read episode {k}: {v}" for k, v in out.dropped.items()])
        stats = store_stats(ds, cur_rev, out.artifacts["stats"], read_at=read_at)
    return Revised(cur_rev, revisions, stats, dropped, held_pinned, sessions)


def _small(artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Artifacts worth keeping in a derivation record: scalars and small maps, not episode lists."""
    out: dict[str, Any] = {}
    for k, v in artifacts.items():
        if k in ("splits", "stats"):
            continue
        out[k] = v
    return out
