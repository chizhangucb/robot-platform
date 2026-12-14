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
import os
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


class CalibrationFileError(ValueError):
    """A calibration file that cannot be read, or that belongs to another station, workspace, role or arm."""


def atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` without ever leaving it half-written: a temp file in the same folder, fsync,
    rename over the target, fsync the folder, then read it back and compare."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if path.read_text(encoding="utf-8") != text:
        raise OSError(f"{path}: read back differs from what was written")


class CalibrationFile:
    """The approved calibration of one station's arms: a JSON file per role under ``<folder>/<workspace>/<station>/``.

    Each file records the station, workspace, role and arm serial it belongs to, and is refused by any other: a file
    copied from another station (or for another arm) never reaches a device."""

    def __init__(self, folder: str | Path, station_id: str, workspace_id: str):
        for what, v in (("station id", station_id), ("workspace id", workspace_id)):
            if not v or "/" in v or v.startswith("."):
                raise ValueError(f"bad {what} {v!r}")
        self.station_id, self.workspace_id = station_id, workspace_id
        self.folder = Path(folder) / workspace_id / station_id

    def _path(self, role: str) -> Path:
        if not role or "/" in role or role.startswith("."):
            raise ValueError(f"bad role {role!r}")
        return self.folder / f"{role}.json"

    def has(self, role: str) -> bool:
        return self._path(role).exists()

    def read(self, role: str, serial: str | None = None) -> dict[str, Any]:
        """The approved values. ``serial`` is the arm now on the station: a file for another arm is refused."""
        p = self._path(role)
        if not p.exists():
            raise FileNotFoundError(f"no calibration file for {role!r} at {p}")
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError) as e:
            raise CalibrationFileError(f"{role}: calibration file {p} cannot be read: {type(e).__name__}") from None
        if not isinstance(doc, dict) or not isinstance(doc.get("values"), dict):
            raise CalibrationFileError(f"{role}: calibration file {p} is not a calibration file")
        for key, want in (("station_id", self.station_id), ("workspace_id", self.workspace_id), ("role", role)):
            if doc.get(key) != want:
                raise CalibrationFileError(f"{role}: calibration file is for {key} {doc.get(key)!r}, this is {want!r}")
        if serial is not None and doc.get("arm_serial") != serial:
            raise CalibrationFileError(f"{role}: calibration file is for arm {doc.get('arm_serial')!r}, "
                                       f"the arm here is {serial!r}")
        return doc["values"]

    def write(self, role: str, serial: str, values: Mapping[str, Any]) -> None:
        doc = {"station_id": self.station_id, "workspace_id": self.workspace_id, "role": role, "arm_serial": serial,
               "values": json.loads(json.dumps(values))}
        atomic_write(self._path(role), json.dumps(doc, indent=2, sort_keys=True))

    def archive(self, role: str) -> str | None:
        """Keep the current file for ``role`` under ``history/`` before it is replaced. Returns where, or None."""
        p = self._path(role)
        if not p.exists():
            return None
        n = len(list((self.folder / "history").glob(f"{role}.*.json"))) + 1 if (self.folder / "history").exists() else 1
        dest = self.folder / "history" / f"{role}.{n}.json"
        atomic_write(dest, p.read_text(encoding="utf-8"))
        return str(dest)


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
        atomic_write(self._folder / f"{role}.json", json.dumps(plain, indent=2, sort_keys=True))


@dataclass(frozen=True)
class CalibrationDiff:
    role: str
    ok: bool
    differing: tuple[str, ...] = ()
    device: Mapping[str, Any] = field(default_factory=dict)
    file: Mapping[str, Any] = field(default_factory=dict)
    missing_file: bool = False
    error: str | None = None  # the file is unreadable or belongs to another station or arm

    def describe(self) -> str:
        if self.error:
            return self.error
        if self.missing_file:
            return f"{self.role}: no calibration file to compare with"
        if self.ok:
            return f"{self.role}: device matches the file"
        keys = ", ".join(self.differing)
        return f"{self.role}: device differs from the file in {keys}; `rplat station restore` writes the file to the device"


def compare(role: str, device: CalibrationDevice, files: CalibrationFile, serial: str | None = None) -> CalibrationDiff:
    on_device = device.read_calibration(role)
    if not files.has(role):
        return CalibrationDiff(role, False, device=on_device, missing_file=True)
    try:
        on_file = files.read(role, serial)
    except CalibrationFileError as e:
        return CalibrationDiff(role, False, device=on_device, error=str(e))
    if values_digest(on_device) == values_digest(on_file):
        return CalibrationDiff(role, True, device=on_device, file=on_file)
    keys = sorted(k for k in set(on_device) | set(on_file) if on_device.get(k) != on_file.get(k))
    return CalibrationDiff(role, False, tuple(keys), on_device, on_file)


def restore(role: str, device: CalibrationDevice, files: CalibrationFile, serial: str) -> CalibrationDiff:
    """One step: write the file's values to the device, read them back, and return the comparison after.

    ``serial`` is the arm on the station; a file for another station or arm raises ``CalibrationFileError`` and
    nothing is written. Raises ``RuntimeError`` when the device does not hold what was written."""
    values = files.read(role, serial)  # no file: FileNotFoundError; wrong identity: CalibrationFileError
    device.write_calibration(role, values)
    after = compare(role, device, files, serial)
    if not after.ok:
        raise RuntimeError(f"restore of {role}: the device still differs from the file in {', '.join(after.differing)}")
    return after
