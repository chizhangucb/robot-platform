"""Calibration: what the device holds against what the station's file holds, and one step to put the file back.

A device keeps its own calibration (motor offsets, scales). The station keeps a file per role that a person
approved. They can drift apart: a power cycle, a swapped board, a vendor tool. ``compare`` says which keys differ;
``restore`` writes the file's values to the device and reads them back, so a mismatch is fixed in one step and
the fix is checked. Nothing here moves a motor: a calibration write is data, not a command (System 0 is the only
motor writer).

``Calibration.digest`` (schema) is the sha256 of the values, so a snapshot notices a change.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from rplat.schema import Calibration

SIM6_NOMINAL = {"joint_offsets": [0.0] * 6, "gripper_scale": 1.0}  # the sim arm's calibration as enrolled


def values_digest(values: Mapping[str, Any]) -> str:
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_calibration(role: str, values: Mapping[str, Any]) -> Calibration:
    plain = json.loads(json.dumps(values))  # JSON values only, so the digest is the same after a round trip
    return Calibration(role=role, values=plain, digest=values_digest(plain))


class CalibrationDevice(Protocol):
    """What a station needs from a device's own calibration: read it and write it back."""

    def read_calibration(self, role: str) -> dict[str, Any]: ...

    def write_calibration(self, role: str, values: Mapping[str, Any]) -> None: ...


class CalibrationFile:
    """The approved calibration, one JSON file per role in a folder."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def _path(self, role: str) -> Path:
        if not role or "/" in role or role.startswith("."):
            raise ValueError(f"bad role {role!r}")
        return self.folder / f"{role}.json"

    def has(self, role: str) -> bool:
        return self._path(role).exists()

    def read(self, role: str) -> dict[str, Any]:
        p = self._path(role)
        if not p.exists():
            raise FileNotFoundError(f"no calibration file for {role!r} at {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    def write(self, role: str, values: Mapping[str, Any]) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(role).write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")


class SimCalibrationDevice:
    """The sim arm's own calibration, kept in a folder so it survives between commands like a real board's does."""

    def __init__(self, folder: str | Path | None = None, nominal: Mapping[str, Any] = SIM6_NOMINAL):
        self._folder = None if folder is None else Path(folder)
        self._nominal = json.loads(json.dumps(nominal))
        self._mem: dict[str, dict[str, Any]] = {}

    def read_calibration(self, role: str) -> dict[str, Any]:
        if self._folder is not None:
            p = self._folder / f"{role}.json"
            if p.exists():
                return json.loads(p.read_text(encoding="utf-8"))
        return json.loads(json.dumps(self._mem.get(role, self._nominal)))

    def write_calibration(self, role: str, values: Mapping[str, Any]) -> None:
        plain = json.loads(json.dumps(values))
        if self._folder is None:
            self._mem[role] = plain
            return
        self._folder.mkdir(parents=True, exist_ok=True)
        (self._folder / f"{role}.json").write_text(json.dumps(plain, indent=2, sort_keys=True), encoding="utf-8")


@dataclass(frozen=True)
class CalibrationDiff:
    role: str
    ok: bool
    differing: tuple[str, ...] = ()
    device: Mapping[str, Any] = field(default_factory=dict)
    file: Mapping[str, Any] = field(default_factory=dict)
    missing_file: bool = False

    def describe(self) -> str:
        if self.missing_file:
            return f"{self.role}: no calibration file to compare with"
        if self.ok:
            return f"{self.role}: device matches the file"
        keys = ", ".join(self.differing)
        return f"{self.role}: device differs from the file in {keys}; `rplat station restore` writes the file to the device"


def compare(role: str, device: CalibrationDevice, files: CalibrationFile) -> CalibrationDiff:
    on_device = device.read_calibration(role)
    if not files.has(role):
        return CalibrationDiff(role, False, device=on_device, missing_file=True)
    on_file = files.read(role)
    if values_digest(on_device) == values_digest(on_file):
        return CalibrationDiff(role, True, device=on_device, file=on_file)
    keys = sorted(k for k in set(on_device) | set(on_file) if on_device.get(k) != on_file.get(k))
    return CalibrationDiff(role, False, tuple(keys), on_device, on_file)


def restore(role: str, device: CalibrationDevice, files: CalibrationFile) -> CalibrationDiff:
    """One step: write the file's values to the device, read them back, and return the comparison after.

    Raises ``RuntimeError`` when the device does not hold what was written (a restore that did not take must not look
    like one that did)."""
    values = files.read(role)  # no file: FileNotFoundError, nothing is written
    device.write_calibration(role, values)
    after = compare(role, device, files)
    if not after.ok:
        raise RuntimeError(f"restore of {role}: the device still differs from the file in {', '.join(after.differing)}")
    return after
