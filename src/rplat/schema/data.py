"""Work and data: task, session, episode, frame, stream, event, takeover, policy call, datasets.

These model the index and the records. The raw MCAP file (ADR 0007) holds only facts known at capture; outcomes,
labels, validity flags, rights and allowed exports live here, because people set or correct them later.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Annotated, Any, ClassVar

from pydantic import ConfigDict, Field, model_validator

from rplat.schema.actions import ActionSpec
from rplat.schema.base import (
    AnyId,
    DeviceRole,
    FrozenMap,
    Key,
    Model,
    Name,
    Record,
    Ref,
    Scoped,
    Sha256,
    TimeNs,
    Version,
    WriteOnce,
    now,
)
from rplat.schema.ids import event_id, new_id, stream_id
from rplat.schema.vocab import (
    NON_TRAINING_PHASES,
    ControlSource,
    EndReason,
    EpisodeSource,
    FrameFlags,
    Outcome,
    SessionMode,
    Severity,
    SplitRole,
    TakeoverPhase,
    ValidityFlags,
)

Pose = tuple[float, ...]


class InitialCondition(Model):
    """The starting arrangement of the scene for one attempt. Poses are meters plus quat_wxyz."""

    objects: FrozenMap(Pose) = {}  # name -> [x, y, z] or [x, y, z, qw, qx, qy, qz]
    sku: str | None = None
    lighting: str | None = None
    arm_start: FrozenMap(Pose) = {}  # arm role -> joint positions
    seed: int | None = None  # sim seed
    tags: tuple[str, ...] = ()


class Task(WriteOnce):
    """One version of a task: a named job with its success rule.

    Every version is its own write-once record with its own id. ``key`` is stable across versions, so
    ``(workspace_id, key, version)`` names one, and ``previous_id`` points at the version it replaced.
    """

    KIND = "task"
    key: Key
    version: Version = 1
    previous_id: Ref("task") | None = None
    name: Name
    instruction: str = ""
    success_criteria: Name
    judge_id: Ref("jdg") | None = None
    variations: tuple[str, ...] = ()
    takt_s: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def _chain(self) -> "Task":
        if (self.version > 1) != (self.previous_id is not None):
            raise ValueError("a task version after 1 names its previous_id, version 1 has none")
        if self.previous_id == self.id:
            raise ValueError("a task version cannot replace itself: previous_id is its own id")
        return self


# ---------------------------------------------------------------- sessions


class PolicyLoad(Model):
    """Index summary of one ``policy_load`` event. A session can load several checkpoints."""

    checkpoint_id: Ref("ck")
    norm_stats_id: Ref("ns") | None  # always stated; None only for a policy that reads raw values (scripted)
    inference_config: FrozenMap() = {}
    action_spec: ActionSpec
    action_spec_sha256: Sha256
    log_time_ns: TimeNs

    @model_validator(mode="after")
    def _hash(self) -> "PolicyLoad":
        if self.action_spec.sha256() != self.action_spec_sha256:
            raise ValueError("action_spec_sha256 does not match the action spec")
        return self


class Session(Record):
    """One continuous run on one station under one snapshot. One immutable MCAP file (ADR 0007)."""

    KIND = "session"
    # lineage: fixed when the session is made, never repointed
    station_id: Annotated[Ref("sta"), Field(frozen=True)]
    snapshot_id: Annotated[Ref("snap"), Field(frozen=True)]
    snapshot_digest: Annotated[Sha256, Field(frozen=True)]
    mode: SessionMode
    operator_id: Ref("mem") | None = None
    # tool versions
    format_version: Name
    rplat_version: Name
    planner_adapter: str = ""
    planner_version: str = ""
    tool_server_version: str = ""
    # from policy_load events
    policy_loads: tuple[PolicyLoad, ...] = ()  # mutable: one more at every policy_load event
    # raw file, index only
    started_at_ns: TimeNs | None = None
    ended_at_ns: TimeNs | None = None  # mutable
    clock_correction_ns: int = 0  # from a later clock_sync event; raw times stay untouched
    raw_log_key: str | None = None
    raw_sha256: Sha256 | None = None
    sealed: bool | None = None  # False: crashed and unsealed, kept untouched
    recovered_log_key: str | None = None
    recovery_derivation_id: Ref("drv") | None = None


class Rights(Model):
    """Where data came from and who may use it."""

    provenance: Name = "station_capture"  # or an import source, such as hf:<repo>@<revision>
    owner: str | None = None
    license: str | None = None
    consent: str | None = None
    restrictions: tuple[str, ...] = ()


class Episode(Record):
    """One attempt at a task, from start pose to outcome."""

    KIND = "episode"
    # lineage, from the raw file: fixed when the episode is made, never repointed. Outcomes and labels change.
    session_id: Annotated[Ref("ses"), Field(frozen=True)]
    station_id: Annotated[Ref("sta"), Field(frozen=True)]
    index: Annotated[int, Field(ge=0, frozen=True)]
    # from the episode_start and episode_end events
    task_id: Annotated[Ref("task") | None, Field(frozen=True)] = None  # the task version's own id
    task_version: Annotated[Version | None, Field(frozen=True)] = None
    trial_plan_id: Annotated[Ref("tp") | None, Field(frozen=True)] = None
    trial_index: Annotated[int | None, Field(ge=0, frozen=True)] = None
    checkpoint_id: Annotated[Ref("ck") | None, Field(frozen=True)] = None
    planner_config_id: Annotated[Ref("plc") | None, Field(frozen=True)] = None  # when a planner ran the episode
    source: EpisodeSource = "real"
    initial_condition: InitialCondition = Field(default_factory=InitialCondition)
    start_time_ns: TimeNs | None = None
    end_time_ns: TimeNs | None = None
    end_reason: EndReason | None = None
    arms: tuple[DeviceRole, ...] = ()
    num_frames: Annotated[int, Field(ge=0)] = 0
    # index only: decided or corrected after capture
    outcome: Outcome = "unknown"
    judge_id: Ref("jdg") | None = None
    failure_label: str | None = None
    labels: tuple[str, ...] = ()
    validity_flags: ValidityFlags = ()
    rights: Rights = Field(default_factory=Rights)
    allowed_exports: tuple[Name, ...] = ()  # empty: no export allowed
    derived_from: Ref("ep") | None = None
    data_key: str | None = None  # derived training cache

    @model_validator(mode="after")
    def _consistent(self) -> "Episode":
        if self.task_version is not None and self.task_id is None:
            raise ValueError("task_version needs a task_id")
        if self.trial_index is not None and self.trial_plan_id is None:
            raise ValueError("trial_index needs a trial_plan_id")
        runs = (self.checkpoint_id is not None) + (self.planner_config_id is not None)
        if self.trial_plan_id is not None and runs != 1:
            raise ValueError("a trial episode runs exactly one of checkpoint_id and planner_config_id")
        if runs > 1:
            raise ValueError("an episode runs a checkpoint or a planner config, not both")
        if None not in (self.start_time_ns, self.end_time_ns) and self.end_time_ns < self.start_time_ns:
            raise ValueError("end_time_ns is before start_time_ns")
        if self.derived_from == self.id:
            raise ValueError("an episode cannot be derived from itself")
        return self

    def derive(self, **changes: Any) -> "Episode":
        """A new episode made from this one, in the same workspace, with a new id.

        It keeps every validity flag; a change can only add flags.
        """
        for fixed in ("id", "derived_from", "created_at"):
            if fixed in changes:
                raise ValueError(f"a derivation sets {fixed} itself")
        if changes.get("workspace_id", self.workspace_id) != self.workspace_id:
            raise ValueError("a derivation stays in its source's workspace")
        flags = changes.pop("validity_flags", None)
        if flags is not None:
            _no_dropped_flags(self, flags)
        merged = tuple(dict.fromkeys([*self.validity_flags, *(flags or ())]))
        body = self.model_dump(exclude={"id", "created_at"})
        body.update(changes, id=new_id("ep"), derived_from=self.id, validity_flags=merged, created_at=now())
        return Episode.model_validate(body)


def _no_dropped_flags(src: Episode, flags: Iterable[str]) -> None:
    kept = set(flags)
    missing = [f for f in src.validity_flags if f not in kept]
    if missing:
        raise ValueError(f"a derivation cannot drop validity flags {missing} of episode {src.id}")


def check_derivation(sources: Iterable[Episode], outputs: Iterable[Episode]) -> None:
    """Refuse a derivation whose output episodes lost a validity flag, left the workspace or reused an id."""
    by_id = {e.id: e for e in sources}
    for out in outputs:
        src = by_id.get(out.derived_from or "")
        if src is None:
            raise ValueError(f"episode {out.id} does not name a source episode of this derivation")
        if out.id in by_id:
            raise ValueError(f"derived episode reuses source id {out.id}")
        if out.workspace_id != src.workspace_id:
            raise ValueError(f"episode {out.id} left the workspace of its source {src.id}")
        _no_dropped_flags(src, out.validity_flags)


class Frame(Scoped):
    """One arm at one control step: ADR 0007 ``ControlStep`` with its commanded and applied action.

    Identified by session, arm and step (in the raw file: the control step topic plus ``sequence``), so frames
    carry no id of their own. Times are ns on the station clock: ``log_time_ns`` is capture (when the step was
    issued), ``publish_time_ns`` receive, ``write_time_ns`` from the chunk's ``WriteTimes`` record, and
    ``applied_time_ns`` when System 0 passed the applied action through the write boundary.
    """

    model_config = ConfigDict(frozen=True)
    KIND: ClassVar[str] = "frame"
    session_id: Ref("ses")
    episode_id: Ref("ep") | None = None
    arm: DeviceRole
    step: Annotated[int, Field(ge=0)]
    sequence: Annotated[int, Field(ge=0)] | None = None
    log_time_ns: TimeNs
    publish_time_ns: TimeNs
    write_time_ns: TimeNs | None = None
    applied_time_ns: TimeNs | None = None
    commanded: Annotated[tuple[float, ...], Field(min_length=1)]
    applied: tuple[float, ...] | None = None
    control_source: ControlSource
    takeover_phase: TakeoverPhase
    policy_call_id: Ref("pc") | None = None
    chunk_offset: Annotated[int, Field(ge=0)] | None = None
    flags: FrameFlags = ()

    @model_validator(mode="after")
    def _consistent(self) -> "Frame":
        if self.publish_time_ns < self.log_time_ns:
            raise ValueError("publish_time_ns (receive) is before log_time_ns (capture)")
        if self.write_time_ns is not None and self.write_time_ns < self.publish_time_ns:
            raise ValueError("write_time_ns is before publish_time_ns (receive)")
        if (self.applied is None) != (self.applied_time_ns is None):
            raise ValueError("applied and applied_time_ns come together")
        if self.applied_time_ns is not None and self.applied_time_ns < self.log_time_ns:
            raise ValueError("applied_time_ns is before the step was commanded (log_time_ns)")
        if self.applied is not None and len(self.applied) != len(self.commanded):
            raise ValueError(f"applied has {len(self.applied)} values, commanded has {len(self.commanded)}")
        if self.control_source == "policy" and self.policy_call_id is None:
            raise ValueError("a policy step needs a policy_call_id")
        if (self.policy_call_id is None) != (self.chunk_offset is None):
            raise ValueError("policy_call_id and chunk_offset come together")
        if "stop_latch" in self.flags and self.control_source != "safety_override":
            raise ValueError("stop_latch frames have control source safety_override")
        return self

    @property
    def trainable(self) -> bool:
        return self.takeover_phase not in NON_TRAINING_PHASES


class Stream(Record):
    """One topic of a session's raw file, as the index lists it.

    Its id is derived from session id and topic (ADR 0009), like an event's, so rebuilding the index from the raw
    file gives the same stream ids and a second rebuild is a no-op, not a duplicate.
    """

    KIND = "stream"
    session_id: Annotated[Ref("ses"), Field(frozen=True)]
    topic: Annotated[Name, Field(frozen=True)]
    schema_name: Name
    kind: Name  # joint_states, action_commanded, action_applied, control_step, camera, ... (open)
    role: DeviceRole | None = None
    names: tuple[Name, ...] = ()  # joint or component names, in message order
    nominal_hz: Annotated[float, Field(gt=0)] | None = None
    message_count: Annotated[int, Field(ge=0)] = 0
    first_log_time_ns: TimeNs | None = None
    last_log_time_ns: TimeNs | None = None

    @model_validator(mode="before")
    @classmethod
    def _fill_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("id") is None:
            ses, topic = data.get("session_id"), data.get("topic")
            if isinstance(ses, str) and isinstance(topic, str) and ses and topic and "\x00" not in ses + topic:
                return {**data, "id": stream_id(ses, topic)}
        return data

    @model_validator(mode="after")
    def _derived(self) -> "Stream":
        if self.id != stream_id(self.session_id, self.topic):
            raise ValueError("a stream has the id derived from its session id and topic")
        return self


class Event(Record):
    """Something that happened.

    Session events read from a raw file carry ``topic`` and ``sequence``, and their id is derived from session id,
    topic and sequence (ADR 0007), so a rebuild gives the same id. Platform alerts have neither and a random id.
    """

    KIND = "event"
    type: Name
    station_id: Ref("sta") | None = None
    session_id: Ref("ses") | None = None
    episode_id: Ref("ep") | None = None
    topic: Name | None = None
    sequence: Annotated[int, Field(ge=0)] | None = None
    severity: Severity = "info"
    log_time_ns: TimeNs | None = None
    data: FrozenMap() = {}

    @model_validator(mode="before")
    @classmethod
    def _fill_id(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("id") is None:
            ses, topic, seq = data.get("session_id"), data.get("topic"), data.get("sequence")
            if ses and topic and isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
                return {**data, "id": event_id(ses, topic, seq)}
            return {**data, "id": new_id("ev")}
        return data

    @model_validator(mode="after")
    def _derived(self) -> "Event":
        if (self.topic is None) != (self.sequence is None):
            raise ValueError("topic and sequence come together")
        if self.topic is not None:
            if self.session_id is None:
                raise ValueError("an event read from a raw file needs its session_id")
            if self.id != event_id(self.session_id, self.topic, self.sequence):
                raise ValueError("an event from a raw file has the id derived from session, topic and sequence")
        return self


class Takeover(Record):
    """A person taking control of one arm from the policy and handing it back."""

    KIND = "takeover"
    session_id: Ref("ses")
    episode_id: Ref("ep") | None = None
    arm: DeviceRole
    member_id: Ref("mem") | None = None
    start_time_ns: TimeNs
    end_time_ns: TimeNs | None = None
    timed_out: str | None = None  # which transition timed out, if one did

    @model_validator(mode="after")
    def _order(self) -> "Takeover":
        if self.end_time_ns is not None and self.end_time_ns < self.start_time_ns:
            raise ValueError("end_time_ns is before start_time_ns")
        return self


class ObservationRef(Model):
    """One message a policy consumed: topic plus MCAP ``sequence`` identifies it."""

    topic: Name
    log_time_ns: TimeNs
    sequence: Annotated[int, Field(ge=0)]


class PolicyCall(Record):
    """One request to a policy and the action chunk it returned. The chunk data stays in the raw file."""

    KIND = "policy_call"
    # lineage: fixed when the call is recorded, never repointed
    session_id: Annotated[Ref("ses"), Field(frozen=True)]
    episode_id: Annotated[Ref("ep") | None, Field(frozen=True)] = None
    checkpoint_id: Annotated[Ref("ck"), Field(frozen=True)]
    action_spec_sha256: Annotated[Sha256, Field(frozen=True)]
    horizon: Annotated[int, Field(ge=1)]
    dt: Annotated[float, Field(gt=0)]
    request_time_ns: TimeNs
    response_time_ns: TimeNs
    obs_capture_time_ns: TimeNs  # capture time of the newest observation consumed
    observations: tuple[ObservationRef, ...] = ()
    # raw file topics holding what the policy predicted with this chunk (ADR 0007), empty when it predicts nothing
    predicted_topics: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _order(self) -> "PolicyCall":
        if self.response_time_ns < self.request_time_ns:
            raise ValueError("response_time_ns is before request_time_ns")
        return self


# ---------------------------------------------------------------- datasets


class Split(Model):
    """A named part of a revision with a declared role. ``eval`` episodes are for scoring only."""

    name: Name
    role: SplitRole
    episode_ids: tuple[Ref("ep"), ...] = ()


class DatasetRevision(WriteOnce):
    """A write-once, named set of episodes. A change makes a new revision. An episode sits in one split at most."""

    KIND = "dataset_revision"
    name: Name
    task_id: Ref("task")
    task_version: Version | None = None
    parent_id: Ref("ds") | None = None
    derivation_id: Ref("drv") | None = None
    episode_ids: tuple[Ref("ep"), ...]
    splits: tuple[Split, ...] = ()
    mix: FrozenMap(float) = {}  # source -> weight
    held_out_set_id: Ref("ho") | None = None
    digest: str = ""

    @model_validator(mode="after")
    def _splits(self) -> "DatasetRevision":
        if len(set(self.episode_ids)) != len(self.episode_ids):
            raise ValueError("an episode is listed twice in the revision")
        names = [s.name for s in self.splits]
        if len(set(names)) != len(names):
            raise ValueError("split names repeat")
        known, seen = set(self.episode_ids), set()
        for s in self.splits:
            if not set(s.episode_ids) <= known:
                raise ValueError(f"split {s.name!r} names episodes not in the revision")
            both = seen & set(s.episode_ids)
            if both or len(set(s.episode_ids)) != len(s.episode_ids):
                raise ValueError(f"split {s.name!r}: an episode may appear in only one split, once")
            seen |= set(s.episode_ids)
        return self

    def episodes_in(self, role: str) -> tuple[str, ...]:
        return tuple(e for s in self.splits if s.role == role for e in s.episode_ids)


class Derivation(WriteOnce):
    """One recorded operation that made a revision (or a recovered raw file) from its sources."""

    KIND = "derivation"
    operation: Name  # trim_idle, split, mix, resample, recover_unsealed, ...
    params: FrozenMap() = {}
    source_ids: Annotated[tuple[AnyId, ...], Field(min_length=1)]
    source_digests: FrozenMap(str) = {}  # source id -> hash of the bytes read
    output_id: AnyId
    rplat_version: str = ""


class HeldOutSet(WriteOnce):
    """Episodes and initial conditions locked away from training, used only for scoring."""

    KIND = "held_out_set"
    name: Name
    task_id: Ref("task")
    episode_ids: tuple[Ref("ep"), ...] = ()
    initial_conditions: tuple[InitialCondition, ...] = ()
    locked_by: Ref("mem")


Lineage = Mapping[str, "str | None"]


def lineage_of(episodes: Iterable[Episode]) -> dict[str, str | None]:
    """Episode id -> the episode it was derived from (None for one captured as is), for ``assert_disjoint``."""
    return {e.id: e.derived_from for e in episodes}


def _source_of(lineage: Lineage, episode_id: str) -> str | None:
    # ``in``, not ``[]`` or ``.get``: a missing key is missing evidence, and a defaultdict must not invent one.
    if episode_id not in lineage:
        raise ValueError(f"no lineage for episode {episode_id}: cannot show it is not held out")
    src = lineage[episode_id]
    if src is not None and not isinstance(src, str):
        raise ValueError(f"lineage of episode {episode_id} must be an episode id or None, got {src!r}")
    return src


class _Roots:
    """Root of each episode's ``derived_from`` chain, one walk per chain. A cycle is broken data and refused."""

    def __init__(self, lineage: Lineage) -> None:
        self._lineage = lineage
        self._root: dict[str, str] = {}

    def __call__(self, episode_id: str) -> str:
        path: list[str] = []
        on_path: set[str] = set()
        cur = episode_id
        while cur not in self._root:
            if cur in on_path:
                raise ValueError(f"lineage has a cycle through episode {cur}")
            path.append(cur)
            on_path.add(cur)
            src = _source_of(self._lineage, cur)
            if src is None:
                self._root[cur] = cur
                break
            cur = src
        root = self._root[cur]
        for e in path:
            self._root[e] = root
        return root


def assert_disjoint(revision: DatasetRevision, held_out: HeldOutSet, lineage: Lineage) -> None:
    """Refuse a revision that could train on a held-out episode or on anything sharing its origin.

    Every episode traces back through ``derived_from`` to a root: the episode as captured. An episode outside the
    revision's ``eval`` splits is refused when its root is the root of any held-out episode, which covers the
    held-out episode itself, its ancestors, its descendants and its siblings (two trims of one capture).
    ``lineage`` is a mapping with every episode of the revision and of the held-out set (and their ancestors) as a
    key and its ``derived_from`` as the value, None for an episode as captured; ``lineage_of(episodes)`` builds it.
    A missing key is missing evidence and refused, never assumed clean, and so is a cycle. The dataset gate (A03)
    calls this before any training job.
    """
    if not isinstance(lineage, Mapping):
        raise TypeError("lineage must be a mapping of episode id to derived_from (see lineage_of)")
    if revision.workspace_id != held_out.workspace_id:
        raise ValueError("revision and held-out set are in different workspaces")
    if revision.held_out_set_id is not None and revision.held_out_set_id != held_out.id:
        raise ValueError(f"revision pins held-out set {revision.held_out_set_id}, not {held_out.id}")
    root = _Roots(lineage)
    held_roots = {root(e): e for e in held_out.episode_ids}
    scoring_only = set(revision.episodes_in("eval"))
    leaked = []
    for ep in revision.episode_ids:
        r = root(ep)
        if ep not in scoring_only and r in held_roots:
            held = held_roots[r]
            leaked.append(ep if ep == held else f"{ep} (shares origin {r} with held-out {held})")
    if leaked:
        raise ValueError(f"held-out episodes could train in revision {revision.id}: {sorted(leaked)}")
