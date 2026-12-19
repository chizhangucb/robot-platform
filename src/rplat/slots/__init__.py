"""Slot interfaces and the adapter registry.

A slot is an abstract interface. An adapter is a named implementation: a file in ``rplat.adapters.<slot>``
with an ``@register(slot, name)`` class, or a class in another package named by an entry point in group
``rplat.adapters`` (``<slot>.<name> = pkg.module:Class``). Code outside ``rplat.adapters`` gets adapters only
through ``create(slot, name, **config)``, never by importing a vendor SDK.

Every adapter states a capabilities manifest (``Adapter.manifest()``). Every slot has a conformance test in
``tests/conformance`` that each adapter passes; sections switch on by declared capability, and an adapter
whose ``REQUIRES`` are unmet is skipped with the unmet need as the reason. Every slot has an in-memory fake.

This package and every adapter module import only the standard library at the top, so discovery is fast.
"""
from __future__ import annotations

from typing import Iterable

from rplat.slots.base import (
    Adapter,
    AuthError,
    FakeDeviceRefused,
    LoginUnavailable,
    Manifest,
    Unsupported,
    fake_backend,
    is_fake,
    unmet,
)
from rplat.slots.data import DataSource, PipelineStep, SourceEpisode, SourceFrame, StepOutput
from rplat.slots.hardware import (
    ArmProfile,
    EquipmentProfile,
    JointSpec,
    ModalitySpec,
    Observation,
    Robot,
    SensorSample,
    Sensors,
    Teleop,
    TeleopReading,
)
from rplat.slots.improve import (
    JOB_STATES,
    TERMINAL_STATES,
    Compute,
    CostEstimate,
    Evidence,
    JobSpec,
    JobStatus,
    Judge,
    OverBudget,
    Trainer,
    TrainResult,
    Verdict,
)
from rplat.slots.models import (
    PlanStep,
    Planner,
    Policy,
    PolicyInput,
    SkillSpec,
    Skills,
    SkillStep,
    check_input,
)
from rplat.slots.ops import Identity, LineIO, Login, LoginSession, SignalSpec
from rplat.slots.registry import (
    ENTRY_POINT_GROUP,
    RegistryError,
    adapters,
    create,
    define_slot,
    discover,
    get,
    problems,
    register,
)
from rplat.slots.sim import Renderer, Simulator
from rplat.slots.storage import BlobStore, MetaStore, Metrics, check_key

#: frozen by ADR 0010: a change to any slot interface, manifest rule or value type needs a new ADR and a bump here
#: (``tests/rules/test_contract_freeze.py`` checks it)
SLOTS_VERSION = 3

# The 18 slots from the spec, in the order people read them.
INTERFACES: dict[str, type[Adapter]] = {
    "robot": Robot,
    "sensors": Sensors,
    "teleop": Teleop,
    "policy": Policy,
    "planner": Planner,
    "skills": Skills,
    "simulator": Simulator,
    "renderer": Renderer,
    "data_source": DataSource,
    "pipeline_step": PipelineStep,
    "trainer": Trainer,
    "compute": Compute,
    "judge": Judge,
    "blob": BlobStore,
    "meta": MetaStore,
    "metrics": Metrics,
    "line_io": LineIO,
    "login": Login,
}
SLOTS: list[str] = list(INTERFACES)
for _slot, _iface in INTERFACES.items():
    define_slot(_slot, _iface)


def describe() -> dict[str, list[str]]:
    return {s: sorted(adapters(s)) for s in SLOTS}


def iter_available(slot: str) -> Iterable[tuple[str, type, bool, str]]:
    for name, cls in sorted(adapters(slot).items()):
        ok, why = cls.available()
        yield name, cls, ok, why


__all__ = [
    "Adapter", "ArmProfile", "AuthError", "FakeDeviceRefused", "LoginUnavailable", "fake_backend", "is_fake", "BlobStore", "Compute", "CostEstimate", "DataSource", "ENTRY_POINT_GROUP",
    "EquipmentProfile", "Evidence", "INTERFACES", "Identity", "JOB_STATES", "JobSpec", "JobStatus", "JointSpec",
    "Judge", "LineIO", "Login", "LoginSession", "Manifest", "MetaStore", "Metrics", "ModalitySpec", "Observation",
    "OverBudget", "PipelineStep", "PlanStep", "Planner", "Policy", "PolicyInput", "RegistryError", "Renderer",
    "Robot", "SLOTS", "SensorSample", "Sensors", "SignalSpec", "SkillSpec", "SkillStep", "Skills", "Simulator",
    "SourceEpisode", "SourceFrame", "StepOutput", "TERMINAL_STATES", "Teleop", "TeleopReading", "TrainResult",
    "Trainer", "Unsupported", "Verdict", "adapters", "check_input", "check_key", "create", "define_slot",
    "describe", "discover", "get", "iter_available", "problems", "register", "unmet",
    "SLOTS_VERSION",
]
