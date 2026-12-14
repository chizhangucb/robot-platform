"""Work and data: task, session, episode, frame, stream, event, takeover, policy call, datasets.

These model the index and the records. The raw MCAP file (ADR 0007) holds only facts known at capture; outcomes,
labels, validity flags, rights and allowed exports live here, because people set or correct them later.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated, Any, ClassVar

from pydantic import Field, model_validator

from rplat.schema.actions import ActionSpec
from rplat.schema.base import AnyId, Model, Name, Record, Ref, Scoped, Sha256, TimeNs, WriteOnce, now
from rplat.schema.vocab import (
    NON_TRAINING_PHASES,
    ControlSource,
    EndReason,
    EpisodeSource,
    FrameFlags,
    Outcome,
    SessionMode,
    Severity,
    TakeoverPhase,
    ValidityFlags,
)

Version = Annotated[int, Field(ge=1)]


class InitialCondition(Model):
    """The starting arrangement of the scene for one attempt. Poses are meters plus quat_wxyz."""

    objects: dict[str, list[float]] = {}  # name -> [x, y, z] or [x, y, z, qw, qx, qy, qz]
    sku: str | None = None
    lighting: str | None = None
    arm_start: dict[str, list[float]] = {}  # arm role -> joint positions
    seed: int | None = None  # sim seed
    tags: list[str] = []


class Task(Record):
    """A named job with its success rule. Versioned: a change is a new version, ``(id, version)`` names one."""

    KIND = "task"
    name: Name
    version: Version = 1
    instruction: str = ""
    success_criteria: Name
    judge_id: Ref("jdg") | None = None
    station_ids: list[Ref("sta")] = []  # any number of stations
    variations: list[str] = []
    takt_s: Annotated[float, Field(gt=0)] | None = None


# ---------------------------------------------------------------- sessions


class PolicyLoad(Model):
    """Index summary of one ``policy_load`` event. A session can load several checkpoints."""

    checkpoint_id: Ref("ck")
    norm_stats_id: Ref("ns")
    inference_config: dict[str, Any] = {}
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
    station_id: Ref("sta")
    snapshot_id: Ref("snap")
    snapshot_digest: Sha256
    mode: SessionMode
    operator_id: Ref("mem") | None = None
    # tool versions
    format_version: Name
    rplat_version: Name
    planner_adapter: str = ""
    planner_version: str = ""
    tool_server_version: str = ""
    # from policy_load events
    policy_loads: list[PolicyLoad] = []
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
    restrictions: list[str] = []


class Episode(Record):
    """One attempt at a task, from start pose to outcome."""

    KIND = "episode"
    session_id: Ref("ses")
    station_id: Ref("sta")
    index: Annotated[int, Field(ge=0)]
    # from the episode_start and episode_end events
    task_id: Ref("task") | None = None
    task_version: Version | None = None
    trial_plan_id: Ref("tp") | None = None
    trial_index: Annotated[int, Field(ge=0)] | None = None
    checkpoint_id: Ref("ck") | None = None
    source: EpisodeSource = "real"
    initial_condition: InitialCondition = Field(default_factory=InitialCondition)
    start_time_ns: TimeNs | None = None
    end_time_ns: TimeNs | None = None
    end_reason: EndReason | None = None
    arms: list[Name] = []
    num_frames: Annotated[int, Field(ge=0)] = 0
    # index only: decided or corrected after capture
    outcome: Outcome = "unknown"
    judge_id: Ref("jdg") | None = None
    failure_label: str | None = None
    labels: list[str] = []
    validity_flags: ValidityFlags = []
    rights: Rights = Field(default_factory=Rights)
    allowed_exports: list[Name] = []  # empty: no export allowed
    derived_from: Ref("ep") | None = None
    data_key: str | None = None  # derived training cache

    @model_validator(mode="after")
    def _consistent(self) -> "Episode":
        if self.task_version is not None and self.task_id is None:
            raise ValueError("task_version needs a task_id")
        if self.trial_index is not None and self.trial_plan_id is None:
            raise ValueError("trial_index needs a trial_plan_id")
        if None not in (self.start_time_ns, self.end_time_ns) and self.end_time_ns < self.start_time_ns:
            raise ValueError("end_time_ns is before start_time_ns")
        return self

    def derive(self, **changes: Any) -> "Episode":
        """A new episode made from this one. It keeps every validity flag; a change can only add flags."""
        flags = changes.pop("validity_flags", None)
        if flags is not None:
            _no_dropped_flags(self, flags)
        merged = list(dict.fromkeys([*self.validity_flags, *(flags or [])]))
        body = self.model_dump(exclude={"id", "created_at"})
        body.update(changes, derived_from=self.id, validity_flags=merged, created_at=now())
        return Episode.model_validate(body)


def _no_dropped_flags(src: Episode, flags: Iterable[str]) -> None:
    missing = [f for f in src.validity_flags if f not in set(flags)]
    if missing:
        raise ValueError(f"a derivation cannot drop validity flags {missing} of episode {src.id}")


def check_derivation(sources: Iterable[Episode], outputs: Iterable[Episode]) -> None:
    """Refuse a derivation whose output episodes lost a validity flag of their source."""
    by_id = {e.id: e for e in sources}
    for out in outputs:
        src = by_id.get(out.derived_from or "")
        if src is None:
            raise ValueError(f"episode {out.id} does not name a source episode of this derivation")
        _no_dropped_flags(src, out.validity_flags)


class Frame(Scoped):
    """One arm at one control step: ADR 0007 ``ControlStep`` with its commanded and applied action.

    Identified by session, arm and step (in the raw file: the control step topic plus ``sequence``), so frames
    carry no id of their own. Times are ns on the station clock: ``log_time_ns`` is capture (when the step was
    issued), ``publish_time_ns`` receive, ``write_time_ns`` from the chunk's ``WriteTimes`` record.
    """

    KIND: ClassVar[str] = "frame"
    session_id: Ref("ses")
    episode_id: Ref("ep") | None = None
    arm: Name
    step: Annotated[int, Field(ge=0)]
    sequence: Annotated[int, Field(ge=0)] | None = None
    log_time_ns: TimeNs
    publish_time_ns: TimeNs
    write_time_ns: TimeNs | None = None
    applied_time_ns: TimeNs | None = None
    commanded: Annotated[list[float], Field(min_length=1)]
    applied: list[float] | None = None
    control_source: ControlSource
    takeover_phase: TakeoverPhase
    policy_call_id: Ref("pc") | None = None
    chunk_offset: Annotated[int, Field(ge=0)] | None = None
    flags: FrameFlags = []

    @model_validator(mode="after")
    def _consistent(self) -> "Frame":
        if (self.applied is None) != (self.applied_time_ns is None):
            raise ValueError("applied and applied_time_ns come together")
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
    """One topic of a session's raw file, as the index lists it."""

    KIND = "stream"
    session_id: Ref("ses")
    topic: Name
    schema_name: Name
    kind: Name  # joint_states, action_commanded, action_applied, control_step, camera, ... (open)
    role: str | None = None
    names: list[Name] = []  # joint or component names, in message order
    nominal_hz: Annotated[float, Field(gt=0)] | None = None
    message_count: Annotated[int, Field(ge=0)] = 0
    first_log_time_ns: TimeNs | None = None
    last_log_time_ns: TimeNs | None = None


class Event(Record):
    """Something that happened: session events from the raw file (derived ids) or platform alerts."""

    KIND = "event"
    type: Name
    station_id: Ref("sta") | None = None
    session_id: Ref("ses") | None = None
    episode_id: Ref("ep") | None = None
    severity: Severity = "info"
    log_time_ns: TimeNs | None = None
    data: dict[str, Any] = {}


class Takeover(Record):
    """A person taking control of one arm from the policy and handing it back."""

    KIND = "takeover"
    session_id: Ref("ses")
    episode_id: Ref("ep") | None = None
    arm: Name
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
    session_id: Ref("ses")
    episode_id: Ref("ep") | None = None
    checkpoint_id: Ref("ck")
    action_spec_sha256: Sha256
    horizon: Annotated[int, Field(ge=1)]
    dt: Annotated[float, Field(gt=0)]
    request_time_ns: TimeNs
    response_time_ns: TimeNs
    obs_capture_time_ns: TimeNs  # capture time of the newest observation consumed
    observations: list[ObservationRef] = []

    @model_validator(mode="after")
    def _order(self) -> "PolicyCall":
        if self.response_time_ns < self.request_time_ns:
            raise ValueError("response_time_ns is before request_time_ns")
        return self


# ---------------------------------------------------------------- datasets


class DatasetRevision(WriteOnce):
    """A write-once, named set of episodes. A change makes a new revision."""

    KIND = "dataset_revision"
    name: Name
    task_id: Ref("task")
    task_version: Version | None = None
    parent_id: Ref("ds") | None = None
    derivation_id: Ref("drv") | None = None
    episode_ids: list[Ref("ep")]
    split: dict[str, list[Ref("ep")]] = {}
    mix: dict[str, float] = {}  # source -> weight
    held_out_set_id: Ref("ho") | None = None
    digest: str = ""

    @model_validator(mode="after")
    def _split(self) -> "DatasetRevision":
        known = set(self.episode_ids)
        for name, ids in self.split.items():
            if not set(ids) <= known:
                raise ValueError(f"split {name!r} names episodes not in the revision")
        return self


class Derivation(WriteOnce):
    """One recorded operation that made a revision (or a recovered raw file) from its sources."""

    KIND = "derivation"
    operation: Name  # trim_idle, split, mix, resample, recover_unsealed, ...
    params: dict[str, Any] = {}
    source_ids: Annotated[list[AnyId], Field(min_length=1)]
    source_digests: dict[str, str] = {}  # source id -> hash of the bytes read
    output_id: AnyId
    rplat_version: str = ""


class HeldOutSet(WriteOnce):
    """Episodes and initial conditions locked away from training, used only for scoring."""

    KIND = "held_out_set"
    name: Name
    task_id: Ref("task")
    episode_ids: list[Ref("ep")] = []
    initial_conditions: list[InitialCondition] = []
    locked_by: Ref("mem")
