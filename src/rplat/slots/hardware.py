"""Hardware slots: robot (with its equipment profile), sensors, teleop device."""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from rplat.slots.base import Adapter, motor_write

if TYPE_CHECKING:
    import numpy as np

    from rplat.schema import ActionSpec


def _bare(name: str, what: str) -> None:
    if not name or "/" in name or any(c.isspace() for c in name):
        raise ValueError(f"{what} {name!r} must be a non-empty bare name (no '/', no spaces)")


# ---------------------------------------------------------------- robot

@dataclass(frozen=True)
class JointSpec:
    name: str
    lo: float
    hi: float
    max_velocity: float | None = None  # units per second, None when the hardware states none
    units: str = "rad"

    def __post_init__(self) -> None:
        _bare(self.name, "joint name")
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)) or self.lo >= self.hi:
            raise ValueError(f"joint {self.name!r}: limits must be finite with lo < hi, got [{self.lo}, {self.hi}]")
        if self.max_velocity is not None and not (math.isfinite(self.max_velocity) and self.max_velocity > 0):
            raise ValueError(f"joint {self.name!r}: max_velocity must be finite and > 0")


@dataclass(frozen=True)
class ArmProfile:
    role: str  # device role in the station snapshot, such as follower_left
    joints: tuple[JointSpec, ...]
    command_spaces: tuple[str, ...]  # the command forms it accepts: joint_position, joint_velocity
    rate_hz: float  # the fastest control rate it takes
    serial: str  # unique hardware id, never an OS index
    model: str = ""

    def __post_init__(self) -> None:
        from rplat.schema.vocab import COMMAND_SPACES

        _bare(self.role, "arm role")
        if not self.joints:
            raise ValueError(f"arm {self.role!r} has no joints")
        names = [j.name for j in self.joints]
        if len(set(names)) != len(names):
            raise ValueError(f"arm {self.role!r} repeats a joint name")
        if not self.command_spaces or not set(self.command_spaces) <= COMMAND_SPACES:
            raise ValueError(f"arm {self.role!r}: command_spaces must be a non-empty subset of {sorted(COMMAND_SPACES)}")
        if not (math.isfinite(self.rate_hz) and self.rate_hz > 0):
            raise ValueError(f"arm {self.role!r}: rate_hz must be finite and > 0")
        if not self.serial.strip():
            raise ValueError(f"arm {self.role!r} needs a serial (bind by unique id, never OS index)")


@dataclass(frozen=True)
class EquipmentProfile:
    """What a robot adapter drives: its arms, joints, limits, command forms, rates and serials."""

    arms: tuple[ArmProfile, ...]
    model: str = ""

    def __post_init__(self) -> None:
        if not self.arms:
            raise ValueError("an equipment profile needs at least one arm")
        roles = [a.role for a in self.arms]
        if len(set(roles)) != len(roles):
            raise ValueError("duplicate arm role in equipment profile")

    @property
    def joint_order(self) -> list[str]:
        """``<role>/<joint>`` for every joint, in the order ``Observation.joints`` and ``Robot.act`` use."""
        return [f"{a.role}/{j.name}" for a in self.arms for j in a.joints]

    @property
    def lo(self) -> list[float]:
        return [j.lo for a in self.arms for j in a.joints]

    @property
    def hi(self) -> list[float]:
        return [j.hi for a in self.arms for j in a.joints]

    @property
    def dof(self) -> int:
        return sum(len(a.joints) for a in self.arms)


@dataclass
class Observation:
    """One control tick of sensor data. ``joints`` follows ``EquipmentProfile.joint_order``."""
    t: float  # when it was read: seconds on the station monotonic clock (time.monotonic)
    joints: "np.ndarray"
    images: dict[str, "np.ndarray"] = field(default_factory=dict)  # role -> HxWx3 uint8
    leader_joints: "np.ndarray | None" = None  # when a leader arm is attached
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. object poses in sim


class Robot(Adapter, abc.ABC):
    """The follower arm or arms at one station. ``act`` is a motor write: only System 0 calls it.

    A registered robot is a fake or names its hardware in ``REQUIRES`` (``hardware:...``), so conformance never
    moves a real arm: real motion needs a person at the bench (ADR 0005). Leader arms are teleop devices.
    Motor writes go only through the methods marked ``@motor_write``; no other method may move or power a motor.
    """

    KNOWN_CAPABILITIES = frozenset({"reset_scene", "success_signal", "ee_pose", "torque_control"})
    CAPABILITY_METHODS = {
        "reset_scene": ("reset_scene",),
        "success_signal": ("task_success",),
        "ee_pose": ("solve_ik",),
        "torque_control": ("set_torque",),
    }
    joint_names: list[str]

    @abc.abstractmethod
    def equipment(self) -> EquipmentProfile:
        """Arms, joints, limits, command forms, rates and serials. Every robot adapter states it."""

    @abc.abstractmethod
    def connect(self) -> None: ...
    @abc.abstractmethod
    def disconnect(self) -> None:
        """Close the connection. Never moves the arm and never turns torque off: an arm left by a crash or a
        disconnect keeps holding its pose (torque goes off only through System 0, at a verified safe pose)."""
    @abc.abstractmethod
    def observe(self) -> Observation:
        """The arm's joints now. ``Observation.t`` is when they were read, on the station monotonic clock."""
    @abc.abstractmethod
    @motor_write
    def act(self, action: "np.ndarray") -> None:
        """Send an absolute target in each arm's command form, in ``joint_order``. Only rplat.safety calls this.

        A target of the wrong length or with NaN or infinity is refused with ValueError, never sent."""
    @abc.abstractmethod
    def devices(self) -> list[dict[str, Any]]:
        """Discovered devices: [{role, kind, serial, ...}] bound by stable id."""
    def calibration(self) -> dict[str, Any]:
        return {}
    @motor_write
    def reset_scene(self, initial_condition: Any | None = None) -> None:
        """Bring the scene to an initial condition (sim, replay). It moves the arm, so it is a motor write: only
        rplat.safety calls it. Never turns torque off. Capability ``reset_scene``."""
        raise self._unsupported("reset_scene")
    def task_success(self) -> bool | None:
        """Ground-truth success when the adapter can know it. Capability ``success_signal``."""
        raise self._unsupported("success_signal")
    def solve_ik(self, arm: str, pose: tuple[float, ...]) -> tuple[float, ...]:
        """Joint targets for an end-effector pose (meters plus quat_wxyz, ADR 0008). Capability ``ee_pose``."""
        raise self._unsupported("ee_pose")
    @motor_write
    def set_torque(self, on: bool) -> None:
        """Power the arm's motors on or off. With torque off, ``act`` raises RuntimeError. Capability
        ``torque_control``. Only rplat.safety calls this, and turns torque off only at a verified safe pose."""
        raise self._unsupported("torque_control")


# ---------------------------------------------------------------- sensors

@dataclass(frozen=True)
class ModalitySpec:
    """One stream a sensor adapter delivers."""

    key: str  # cam_top, wrist_depth, follower_left/joint_states
    kind: str  # image, depth, joint_state, force_torque, ... (open: a new kind needs no change here)
    shape: tuple[int, ...]
    dtype: str  # numpy dtype name: uint8, float32, ...
    rate_hz: float
    serial: str  # unique hardware id, never an OS index
    role: str | None = None  # device role in the station snapshot

    def __post_init__(self) -> None:
        if not self.key or any(c.isspace() for c in self.key):
            raise ValueError(f"modality key {self.key!r} must be non-empty with no spaces")
        if not self.kind:
            raise ValueError(f"modality {self.key!r} needs a kind")
        if any((not isinstance(n, int)) or n < 0 for n in self.shape):
            raise ValueError(f"modality {self.key!r}: shape must be non-negative ints")
        if not (math.isfinite(self.rate_hz) and self.rate_hz > 0):
            raise ValueError(f"modality {self.key!r}: rate_hz must be finite and > 0")
        if not self.serial.strip():
            raise ValueError(f"modality {self.key!r} needs a serial (bind by unique id, never OS index)")


@dataclass(frozen=True)
class SensorSample:
    key: str
    capture_time_ns: int  # device time mapped to the station clock, else when it was read (ADR 0007)
    receive_time_ns: int  # when the station process got it
    data: Any  # numpy array of the modality's shape and dtype


class Sensors(Adapter, abc.ABC):
    """Cameras, depth, joint state, force and torque: anything read at a station that is not the arm itself."""

    KNOWN_CAPABILITIES = frozenset({"reference_image"})
    CAPABILITY_METHODS = {"reference_image": ("reference_image",)}

    @abc.abstractmethod
    def modalities(self) -> tuple[ModalitySpec, ...]: ...
    @abc.abstractmethod
    def open(self) -> None: ...
    @abc.abstractmethod
    def close(self) -> None: ...
    @abc.abstractmethod
    def read(self) -> dict[str, SensorSample]:
        """The newest sample of every modality, keyed by modality key."""
    def reference_image(self, key: str) -> bytes:
        """The stored image this camera's view is checked against at open. Capability ``reference_image``."""
        raise self._unsupported("reference_image")


# ---------------------------------------------------------------- teleop

@dataclass(frozen=True)
class TeleopReading:
    time_ns: int
    values: tuple[float, ...]  # one per name in the device's action spec
    engaged: bool  # the operator holds control (deadman, takeover button or pedal)


class Teleop(Adapter, abc.ABC):
    """A device a person drives the robot with: leader arm, keyboard, gamepad, VR, scripted expert.

    The one home of leader arm writes (PLAN.md section 4). ``torque_leader`` and ``sync_to`` are motor writes:
    only System 0 calls them, and a registered device that declares ``leader_sync`` is a fake or names its
    hardware in ``REQUIRES``. Motor writes go only through the methods marked ``@motor_write``; no other method may move or power a motor.

    ``engaged_signal`` (flag only): a reading's ``engaged`` can say the person let go (a deadman, a pedal). A device
    that always reads engaged does not state it. Takeover with leader drive needs it (ADR 0023).
    """

    KNOWN_CAPABILITIES = frozenset({"leader_sync", "engaged_signal"})
    FLAG_ONLY_CAPABILITIES = frozenset({"engaged_signal"})
    CAPABILITY_METHODS = {"leader_sync": ("torque_leader", "sync_to")}

    @abc.abstractmethod
    def action_spec(self) -> "ActionSpec": ...
    @abc.abstractmethod
    def connect(self) -> None: ...
    @abc.abstractmethod
    def disconnect(self) -> None: ...
    @abc.abstractmethod
    def read(self) -> TeleopReading: ...
    @motor_write
    def torque_leader(self, on: bool) -> None:
        """Power the leader's motors on or off. Capability ``leader_sync``. Only rplat.safety calls this."""
        raise self._unsupported("leader_sync")
    @motor_write
    def sync_to(self, values: tuple[float, ...]) -> None:
        """Drive the leader to match the follower before handing it control (needs torque on). Wrong length or
        NaN: ValueError. Capability ``leader_sync``. Only rplat.safety calls this."""
        raise self._unsupported("leader_sync")
