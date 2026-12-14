"""Canonical records, schema v1. Every other module reads and writes these.

- One typed model per glossary term that is a record (``GLOSSARY.md``).
- Every record carries its ``workspace_id`` and is refused without one.
- Ids per ADR 0009 (``rplat.schema.ids``). Frames follow ADR 0007 and actions ADR 0008.
- Fixed word lists are checked in Python (``rplat.schema.vocab``), never locked into storage or the JSON schema.
- Nothing changes in place: lists are tuples, mappings are read-only, NaN and infinity are refused.
- Fields marked mutable change only by validated assignment. ``WriteOnce`` records never change: a change is a
  new record with a new id (task and recipe versions included).
"""
from __future__ import annotations

from typing import Any

from rplat.schema.access import Member, Role, Workspace
from rplat.schema.actions import (
    ActionChunk,
    ActionPart,
    ActionSpec,
    ExecutionSettings,
    ObservationPart,
    PredictedFrame,
    PredictedStates,
)
from rplat.schema.base import FrozenDict, Model, Record, Ref, Scoped, WriteOnce, now
from rplat.schema.data import (
    DatasetRevision,
    Derivation,
    Episode,
    Event,
    Frame,
    HeldOutSet,
    InitialCondition,
    ObservationRef,
    PolicyCall,
    PolicyLoad,
    Rights,
    Session,
    Split,
    Stream,
    Takeover,
    Task,
    assert_disjoint,
    check_derivation,
    lineage_of,
)
from rplat.schema.ids import ID_ALPHABET, PREFIXES, derived_id, event_id, is_id, new_id, stream_id
from rplat.schema.measuring import Comparison, Judge, Trial, TrialPlan, TrialSpec
from rplat.schema.models import (
    Checkpoint,
    Experiment,
    NormStats,
    PlannerConfig,
    Promotion,
    Recipe,
    Rollout,
    Round,
    TrainingJob,
)
from rplat.schema.ops import CheckException, CostEntry, FeatureStatus, Proof, StartToken
from rplat.schema.stations import Calibration, DeviceBinding, Site, Station, StationSnapshot, Template, Twin
from rplat.schema.vocab import (
    CONTROL_SOURCES,
    NON_TRAINING_PHASES,
    SPLIT_ROLES,
    TAKEOVER_PHASES,
    VALIDITY_FLAGS,
)

#: frozen by ADR 0010: a change to any record, id prefix or word list needs a new ADR and a bump here
#: (``tests/rules/test_contract_freeze.py`` checks it)
SCHEMA_VERSION = 2

ALL_RECORDS: list[type[Record]] = [
    Workspace, Member, Role,
    Site, Station, StationSnapshot, Template, Twin,
    Task, Session, Episode, Stream, Event, Takeover, PolicyCall, DatasetRevision, Derivation, HeldOutSet,
    NormStats, Checkpoint, PlannerConfig, Recipe, TrainingJob, Round, Promotion, Rollout, Experiment,
    Judge, TrialPlan, Trial, Comparison,
    StartToken, CheckException, CostEntry, FeatureStatus,
]

# Stored in bulk, keyed by their place in a session rather than an id of their own.
FRAME_MODELS: list[type[Scoped]] = [Frame]


def json_schema(cls: type[Scoped]) -> dict[str, Any]:
    """The exported JSON schema for one record type: what a stored or sent record must look like."""
    return cls.model_json_schema(mode="validation")


def all_json_schemas() -> dict[str, dict[str, Any]]:
    """Every record and frame schema, keyed by record kind."""
    return {cls.record_kind(): json_schema(cls) for cls in [*ALL_RECORDS, *FRAME_MODELS]}


__all__ = [
    "ALL_RECORDS", "FRAME_MODELS", "ID_ALPHABET", "PREFIXES", "CONTROL_SOURCES", "NON_TRAINING_PHASES",
    "SPLIT_ROLES", "TAKEOVER_PHASES", "VALIDITY_FLAGS", "Model", "Record", "Ref", "Scoped", "WriteOnce",
    "ActionChunk", "ActionPart", "ActionSpec", "Calibration", "CheckException", "Checkpoint", "Comparison",
    "CostEntry", "DatasetRevision", "Derivation", "DeviceBinding", "Episode", "Event", "ExecutionSettings",
    "Experiment", "FeatureStatus", "Frame", "FrozenDict", "HeldOutSet", "InitialCondition", "Judge", "Member",
    "NormStats", "ObservationPart", "ObservationRef", "PolicyCall", "PolicyLoad", "Promotion", "Proof", "Recipe",
    "Rights", "Role", "Rollout", "Round", "Session", "Site", "Split", "StartToken", "Station", "StationSnapshot",
    "Stream", "Takeover", "Task", "Template", "TrainingJob", "Trial", "TrialPlan", "TrialSpec", "Twin", "Workspace",
    "all_json_schemas", "assert_disjoint", "check_derivation", "derived_id", "lineage_of", "event_id", "is_id",
    "json_schema", "new_id", "now", "stream_id", "SCHEMA_VERSION",
    "PlannerConfig", "PredictedFrame", "PredictedStates",
]
