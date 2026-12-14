"""Slot interfaces and the adapter registry.

A slot is an abstract interface. An adapter is a named implementation registered with
``@register(slot, name)``. Code outside ``rplat.adapters`` gets adapters only through
``create(slot, name, **config)``, never by importing a vendor SDK.

Every slot has a conformance test in ``tests/conformance`` that each registered
adapter must pass (adapters that need hardware or credentials declare
``REQUIRES`` and are skipped with a reason when unavailable).
"""
from __future__ import annotations

import abc
import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Iterable

import numpy as np

# ---------------------------------------------------------------- registry

_REGISTRY: dict[str, dict[str, type]] = {}
_ADAPTER_MODULES = [
    "rplat.adapters.robot", "rplat.adapters.policy", "rplat.adapters.trainer",
    "rplat.adapters.planner", "rplat.adapters.metrics", "rplat.adapters.line_io",
    "rplat.adapters.renderer", "rplat.adapters.simulator", "rplat.adapters.sim_expert", "rplat.store.blob",
    "rplat.store.meta",
]
_loaded = False


def register(slot: str, name: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        _REGISTRY.setdefault(slot, {})[name] = cls
        cls.ADAPTER_NAME = name
        cls.SLOT = slot
        return cls
    return deco


def _load_all() -> None:
    global _loaded
    if _loaded:
        return
    for m in _ADAPTER_MODULES:
        try:
            importlib.import_module(m)
        except ModuleNotFoundError as e:  # module not written yet during build
            if e.name != m:
                raise
    _loaded = True


def adapters(slot: str) -> dict[str, type]:
    _load_all()
    return dict(_REGISTRY.get(slot, {}))


def create(slot: str, name: str, **config: Any) -> Any:
    _load_all()
    try:
        cls = _REGISTRY[slot][name]
    except KeyError:
        known = sorted(_REGISTRY.get(slot, {}))
        raise KeyError(f"no adapter {name!r} for slot {slot!r}; known: {known}") from None
    return cls(**config)


class Adapter:
    ADAPTER_NAME: ClassVar[str] = ""
    SLOT: ClassVar[str] = ""
    #: what the adapter needs to run for real: e.g. ["hardware:so101", "env:ANTHROPIC_API_KEY",
    #: "pkg:lerobot"]. Conformance tests skip with the unmet requirement as the reason.
    REQUIRES: ClassVar[list[str]] = []

    @classmethod
    def available(cls) -> tuple[bool, str]:
        import os
        for req in cls.REQUIRES:
            kind, _, what = req.partition(":")
            if kind == "env" and not os.environ.get(what):
                return False, f"missing env {what}"
            if kind == "pkg":
                try:
                    importlib.import_module(what)
                except ImportError:
                    return False, f"missing package {what}"
            if kind == "hardware":
                return False, f"needs hardware {what}"
            if kind == "service":
                return False, f"needs running service {what}"
        return True, ""


# ---------------------------------------------------------------- robot

@dataclass
class Observation:
    """One control tick of sensor data. Joint units are radians (gripper 0..1)."""
    t: float
    joints: np.ndarray                       # follower joint positions
    images: dict[str, np.ndarray] = field(default_factory=dict)   # role -> HxWx3 uint8
    leader_joints: np.ndarray | None = None  # when a leader arm is attached
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. object poses in sim


class Robot(Adapter, abc.ABC):
    """A follower arm (and optional leader + cameras) at one station."""
    joint_names: list[str]

    @abc.abstractmethod
    def connect(self) -> None: ...
    @abc.abstractmethod
    def disconnect(self) -> None: ...
    @abc.abstractmethod
    def observe(self) -> Observation: ...
    @abc.abstractmethod
    def act(self, action: np.ndarray) -> None:
        """Send an absolute joint target. Only rplat.safety calls this."""
    @abc.abstractmethod
    def devices(self) -> list[dict[str, Any]]:
        """Discovered devices: [{role, kind, serial, ...}] bound by stable id."""
    def calibration(self) -> dict[str, Any]:
        return {}
    def reset(self, initial_condition: Any | None = None) -> None:
        """Bring the scene to an initial condition (sim/replay); real robots may no-op."""
    def torque_leader(self, on: bool) -> None:
        """Enable/disable leader torque (for leader auto-sync)."""
    def drive_leader(self, target: np.ndarray) -> None:
        """Move the leader arm toward a joint target (requires leader torque)."""
    def task_success(self) -> bool | None:
        """Ground-truth success when the adapter can know it (sim); else None."""
        return None


# ---------------------------------------------------------------- policy

class Policy(Adapter, abc.ABC):
    """System 1. Maps observations to joint targets."""
    @abc.abstractmethod
    def load(self, artifact_path: str | None) -> None: ...
    @abc.abstractmethod
    def reset(self) -> None: ...
    @abc.abstractmethod
    def act(self, obs: Observation, instruction: str = "") -> np.ndarray: ...
    def save(self, path: str) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------- planner (System 2)

@dataclass
class PlanStep:
    skill: str                    # name of a System 1 skill/checkpoint or a tool
    args: dict[str, Any] = field(default_factory=dict)
    note: str = ""


class Planner(Adapter, abc.ABC):
    """System 2 seat. tier: none | rule | local_vlm | frontier."""
    tier: ClassVar[str] = "none"
    @abc.abstractmethod
    def plan(self, instruction: str, context: dict[str, Any], tools: list[dict[str, Any]]) -> list[PlanStep]: ...
    @abc.abstractmethod
    def check(self, instruction: str, context: dict[str, Any]) -> tuple[bool, str]:
        """Did the last step succeed? Returns (ok, reason)."""
    def complete(self, prompt: str, system: str = "") -> str:
        """Free-form text completion, used by the experiment agent. Rule tier may refuse."""
        raise NotImplementedError


# ---------------------------------------------------------------- simulator

class Simulator(Adapter, abc.ABC):
    """Physics engine that builds a Robot from a scene description (rplat.twin.Scene)."""
    @abc.abstractmethod
    def build(self, scene: Any) -> Robot: ...
    @abc.abstractmethod
    def set_params(self, robot: Robot, params: dict[str, float]) -> None: ...
    @abc.abstractmethod
    def rollout_joints(self, scene: Any, params: dict[str, float], commands: np.ndarray,
                       q0: np.ndarray, dt: float) -> np.ndarray:
        """Open-loop replay of commands; returns joint trajectory (for system ID)."""


# ---------------------------------------------------------------- trainer

@dataclass
class TrainResult:
    artifact_path: str
    metrics: dict[str, float]
    cost_usd: float = 0.0
    log: str = ""


class Trainer(Adapter, abc.ABC):
    @abc.abstractmethod
    def estimate_cost(self, recipe: dict[str, Any], num_frames: int) -> float: ...
    @abc.abstractmethod
    def train(self, recipe: dict[str, Any], dataset_dir: str, out_dir: str,
              base_artifact: str | None = None) -> TrainResult: ...


# ---------------------------------------------------------------- blob + metadata store

class BlobStore(Adapter, abc.ABC):
    @abc.abstractmethod
    def put(self, key: str, data: bytes) -> None: ...
    @abc.abstractmethod
    def get(self, key: str) -> bytes: ...
    @abc.abstractmethod
    def exists(self, key: str) -> bool: ...
    @abc.abstractmethod
    def list(self, prefix: str = "") -> list[str]: ...
    @abc.abstractmethod
    def delete(self, key: str) -> None: ...
    def put_file(self, key: str, path: str) -> None:
        with open(path, "rb") as f:
            self.put(key, f.read())
    def get_file(self, key: str, path: str) -> str:
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(self.get(key))
        return path


class MetaStore(Adapter, abc.ABC):
    """Stores schema records. Mutable fields are updated with ``update``."""
    @abc.abstractmethod
    def put(self, record: Any) -> Any: ...
    @abc.abstractmethod
    def get(self, cls: type, id: str) -> Any: ...
    @abc.abstractmethod
    def find(self, cls: type, **where: Any) -> list[Any]: ...
    @abc.abstractmethod
    def update(self, cls: type, id: str, **fields: Any) -> Any: ...
    @abc.abstractmethod
    def all(self, cls: type) -> list[Any]: ...


# ---------------------------------------------------------------- metrics

class Metrics(Adapter, abc.ABC):
    @abc.abstractmethod
    def write(self, name: str, value: float, tags: dict[str, str], t: float | None = None) -> None: ...
    @abc.abstractmethod
    def query(self, name: str, tags: dict[str, str] | None = None, since: float | None = None) -> list[tuple[float, float, dict[str, str]]]: ...


# ---------------------------------------------------------------- line integration

class LineIO(Adapter, abc.ABC):
    """PLC/MES signals: part present, cycle start, done, fault."""
    @abc.abstractmethod
    def connect(self) -> None: ...
    @abc.abstractmethod
    def read(self, signal: str) -> Any: ...
    @abc.abstractmethod
    def write(self, signal: str, value: Any) -> None: ...
    @abc.abstractmethod
    def signals(self) -> list[str]: ...


# ---------------------------------------------------------------- renderer

class Renderer(Adapter, abc.ABC):
    """Draws camera images from sim state (L1/L2: engine renderer, L3: photoreal)."""
    @abc.abstractmethod
    def render(self, robot: Robot, camera: str, width: int, height: int) -> np.ndarray: ...


SLOTS = ["robot", "policy", "planner", "simulator", "trainer", "blob", "meta", "metrics", "line_io", "renderer"]


def describe() -> dict[str, list[str]]:
    return {s: sorted(adapters(s)) for s in SLOTS}


def iter_available(slot: str) -> Iterable[tuple[str, type, bool, str]]:
    for name, cls in sorted(adapters(slot).items()):
        ok, why = cls.available()
        yield name, cls, ok, why
