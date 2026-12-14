"""Places and hardware: site, station, station snapshot, template, twin."""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any

from pydantic import Field, model_validator

from rplat.schema.base import Model, Name, Record, Ref, Sha256, WriteOnce
from rplat.schema.vocab import CommandSpace, DeviceKind, FidelityLevel, StationStatus


class DeviceBinding(Model):
    """A device bound by a stable id, never an OS index. Arms name their joints in a fixed order."""

    role: Name  # follower_left, cam_top, leader_left, plc
    kind: DeviceKind
    adapter: Name
    serial: Name  # unique hardware id
    params: dict[str, Any] = {}
    reference_image: str | None = None  # blob key, cameras only
    joint_names: list[Name] = []  # arms: every joint, in the order joint states and actions use
    command_space: CommandSpace | None = None  # arms: the command form System 0 writes

    @model_validator(mode="after")
    def _arm(self) -> "DeviceBinding":
        if self.kind == "arm":
            if not self.joint_names:
                raise ValueError(f"arm {self.role!r} needs joint_names")
            if self.command_space is None:
                raise ValueError(f"arm {self.role!r} needs a command_space")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError(f"device {self.role!r} repeats a joint name")
        return self


class Calibration(Model):
    role: Name
    values: dict[str, Any]
    digest: Name  # hash of values, so a change is detected


def _unique_roles(devices: list[DeviceBinding]) -> None:
    roles = [d.role for d in devices]
    for r in roles:
        if roles.count(r) > 1:
            raise ValueError(f"duplicate device role {r!r}")


class Site(Record):
    KIND = "site"
    name: Name
    timezone: str = "UTC"
    notes: str = ""


class Station(Record):
    KIND = "station"
    name: Name
    site_id: Ref("site") | None = None
    template_id: Ref("tpl") | None = None
    current_snapshot_id: Ref("snap") | None = None  # mutable
    live_checkpoint_id: Ref("ck") | None = None  # mutable
    status: StationStatus = "setup"  # mutable


class StationSnapshot(WriteOnce):
    """A frozen, hashed record of a station's devices, calibration and camera state at one moment."""

    KIND = "station_snapshot"
    station_id: Ref("sta")
    version: Annotated[int, Field(ge=1)]
    devices: Annotated[list[DeviceBinding], Field(min_length=1)]
    calibrations: list[Calibration] = []
    safety_profile: dict[str, Any] = {}
    control_hz: Annotated[float, Field(gt=0)] = 30.0
    digest: Sha256

    @model_validator(mode="after")
    def _roles(self) -> "StationSnapshot":
        _unique_roles(self.devices)
        return self

    @property
    def arm_roles(self) -> list[str]:
        return [d.role for d in self.devices if d.kind == "arm"]

    def content_digest(self) -> str:
        """sha256 over the snapshot's content (everything but id, time and digest), as canonical JSON."""
        body = self.model_dump(mode="json", exclude={"id", "created_at", "digest", "workspace_id"})
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Template(Record):
    """A station definition that new stations are created from."""

    KIND = "template"
    name: Name
    devices: list[DeviceBinding]
    safety_profile: dict[str, Any] = {}
    control_hz: Annotated[float, Field(gt=0)] = 30.0
    task_defaults: dict[str, Any] = {}

    @model_validator(mode="after")
    def _roles(self) -> "Template":
        _unique_roles(self.devices)
        return self


class Twin(Record):
    """A simulated copy of a real station, with a stated fidelity level."""

    KIND = "twin"
    station_id: Ref("sta")
    snapshot_id: Ref("snap") | None = None
    fidelity_level: FidelityLevel
    scene_key: str | None = None  # blob key of the scene
    scene_digest: str | None = None
    notes: str = ""
