"""The station snapshot: devices, calibration and the camera bundle, hashed.

A snapshot is write-once (schema). Its ``digest`` is the sha256 of its content, so two sessions on an unchanged
station share one hash, and any change to a device id, a calibration value, a reference image or the camera
bundle gives a new one. The camera bundle is one versioned object: every camera's role, serial and reference image
digest travel together under one version and one digest, and each camera binding in the snapshot names it.

``dependents`` lists what was built on a snapshot (sessions and twins today). Impact queries over lineage are A09's
(PR 18); ``extra_finders`` is the seam: pass its finder and the answer includes it, nothing here changes.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Annotated, Any, Callable, Iterable

from pydantic import Field

from rplat.schema import Calibration, DeviceBinding, Session, Station, StationSnapshot, Twin
from rplat.schema.base import DeviceRole, Model, Name, Sha256, Version
from rplat.station.calibration import make_calibration
from rplat.station.discovery import Found

LOCAL_WORKSPACE_ID = "ws_000000000000000a"  # a stand-in for a single-user local home, until sign-in assigns one


class BundleCamera(Model):
    role: DeviceRole
    serial: Name
    reference_key: Name  # blob key of this camera's reference PNG
    reference_sha256: Sha256
    rows: Annotated[int, Field(gt=0)]
    columns: Annotated[int, Field(gt=0)]


class CameraBundle(Model):
    """All of a station's cameras as one versioned object. A change to any camera is a new version."""

    version: Version
    cameras: Annotated[tuple[BundleCamera, ...], Field(min_length=1)]
    digest: Sha256

    @classmethod
    def make(cls, version: int, cameras: Iterable[BundleCamera]) -> "CameraBundle":
        cams = tuple(sorted(cameras, key=lambda c: c.role))
        return cls(version=version, cameras=cams, digest=_digest_of(version, cams))

    def content_digest(self) -> str:
        return _digest_of(self.version, self.cameras)

    def camera(self, role: str) -> BundleCamera | None:
        return next((c for c in self.cameras if c.role == role), None)


def _digest_of(version: int, cameras: tuple[BundleCamera, ...]) -> str:
    body = {"version": version, "cameras": [c.model_dump(mode="json", exclude={"reference_key"}) for c in cameras]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _bundle_prefix(station_id: str) -> str:
    return f"stations/{station_id}/bundle/"


def reference_key(station_id: str, version: int, role: str) -> str:
    return f"{_bundle_prefix(station_id)}v{version}/{role}.png"


def latest_bundle(blob: Any, station_id: str) -> CameraBundle | None:
    pat = re.compile(re.escape(_bundle_prefix(station_id)) + r"v(\d+)\.json$")
    versions = [int(m.group(1)) for k in blob.list(_bundle_prefix(station_id)) if (m := pat.match(k))]
    if not versions:
        return None
    return CameraBundle.model_validate_json(blob.get(f"{_bundle_prefix(station_id)}v{max(versions)}.json"))


def save_bundle(blob: Any, station_id: str, bundle: CameraBundle) -> None:
    blob.put(f"{_bundle_prefix(station_id)}v{bundle.version}.json", bundle.model_dump_json().encode("utf-8"))


def new_bundle(blob: Any, station_id: str, references: dict[str, tuple[Found, bytes]]) -> CameraBundle:
    """Store each camera's reference PNG and the bundle that holds them. Same cameras and images as the latest
    bundle: that bundle again, no new version."""
    latest = latest_bundle(blob, station_id)
    version = 1 if latest is None else latest.version + 1

    def cameras(v: int) -> list[BundleCamera]:
        return [BundleCamera(role=role, serial=f.serial, reference_key=reference_key(station_id, v, role),
                             reference_sha256=hashlib.sha256(png).hexdigest(), rows=f.shape[0], columns=f.shape[1])
                for role, (f, png) in references.items()]

    if latest is not None and CameraBundle.make(latest.version, cameras(latest.version)).digest == latest.digest:
        return latest
    candidate = CameraBundle.make(version, cameras(version))
    for role, (_, png) in references.items():
        blob.put(reference_key(station_id, version, role), png)
    save_bundle(blob, station_id, candidate)
    return candidate


def ensure_station(meta: Any, name: str, workspace_id: str) -> Station:
    found = [s for s in meta.find(Station, name=name) if s.workspace_id == workspace_id]
    if found:
        return found[0]
    return meta.put(Station(workspace_id=workspace_id, name=name))


def build_snapshot(station: Station, version: int, found: Iterable[Found], bundle: CameraBundle | None,
                   calibrations: Iterable[Calibration] = (), control_hz: float = 30.0,
                   safety_profile: dict[str, Any] | None = None) -> StationSnapshot:
    devices = []
    for f in sorted(found, key=lambda f: f.role):
        cam = bundle.camera(f.role) if (bundle is not None and f.kind == "camera") else None
        params = {"bundle_version": bundle.version, "bundle_digest": bundle.digest} if cam is not None else {}
        devices.append(DeviceBinding(role=f.role, kind=f.kind, adapter=f.adapter, serial=f.serial, params=params,
                                     reference_image=cam.reference_key if cam else None, joint_names=f.joint_names,
                                     command_space=f.command_space))
    return StationSnapshot(workspace_id=station.workspace_id, station_id=station.id, version=version,
                           devices=tuple(devices), calibrations=tuple(sorted(calibrations, key=lambda c: c.role)),
                           control_hz=control_hz, safety_profile=safety_profile or {})


def device_calibrations(found: Iterable[Found], device: Any) -> list[Calibration]:
    return [make_calibration(f.role, device.read_calibration(f.role)) for f in found if f.kind == "arm"]


def current_snapshot(meta: Any, station: Station) -> StationSnapshot | None:
    """The station's current snapshot, read from the store (the ``station`` you hold may be out of date)."""
    return meta.try_get(StationSnapshot, meta.get(Station, station.id).current_snapshot_id)


def save_snapshot(meta: Any, station: Station, snap: StationSnapshot) -> StationSnapshot:
    """Store a snapshot and make it the station's current one. The same content as the current snapshot is not
    stored twice: the current one comes back."""
    cur = current_snapshot(meta, station)
    if cur is not None and cur.digest == snap.digest:
        return cur
    meta.put(snap)
    meta.update(Station, station.id, current_snapshot_id=snap.id)
    return snap


def dependents(meta: Any, snapshot_id: str,
               extra_finders: Iterable[Callable[[str], Iterable[str]]] = ()) -> list[str]:
    """Ids of what was built on this snapshot: sessions and twins, plus whatever ``extra_finders`` add (A09's lineage
    impact query plugs in here). Empty when nothing depends on it."""
    out = [r.id for cls in (Session, Twin) for r in meta.find(cls, snapshot_id=snapshot_id)]
    for finder in extra_finders:
        out.extend(finder(snapshot_id))
    return sorted(set(out))


def diff_snapshots(old: StationSnapshot, new: StationSnapshot) -> list[str]:
    """What changed between two snapshots, by device role or part."""
    out: list[str] = []
    o = {d.role: d for d in old.devices}
    n = {d.role: d for d in new.devices}
    for role in sorted(set(o) | set(n)):
        if role not in n:
            out.append(f"{role}: removed")
        elif role not in o:
            out.append(f"{role}: added")
        elif o[role] != n[role]:
            fields = [f for f in type(o[role]).model_fields if getattr(o[role], f) != getattr(n[role], f)]
            out.append(f"{role}: {', '.join(fields)} changed")
    oc = {c.role: c.digest for c in old.calibrations}
    nc = {c.role: c.digest for c in new.calibrations}
    out += [f"{r}: calibration changed" for r in sorted(set(oc) | set(nc)) if oc.get(r) != nc.get(r)]
    for part in ("control_hz", "safety_profile"):
        if getattr(old, part) != getattr(new, part):
            out.append(f"{part} changed")
    return out


def live_snapshot(meta: Any, blob: Any, station: Station, found: tuple[Found, ...], device: Any, control_hz: float,
                  version: int) -> StationSnapshot:
    """The station as it is now, built against the latest camera bundle."""
    return build_snapshot(station, version, found, latest_bundle(blob, station.id),
                          device_calibrations(found, device), control_hz)


def enroll(meta: Any, blob: Any, station: Station, found: tuple[Found, ...], sensors: Any, files: Any, device: Any,
           control_hz: float) -> StationSnapshot:
    """Record the station as it should be: a reference image per camera (one versioned bundle), the calibration
    file from the device, and a snapshot that becomes current. Enrolling an unchanged station changes nothing."""
    refs = {f.role: (f, sensors.reference_image(f.role)) for f in found if f.kind == "camera"}
    new_bundle(blob, station.id, refs)
    for f in found:
        if f.kind == "arm":
            files.write(f.role, device.read_calibration(f.role))
    cur = current_snapshot(meta, station)
    s = live_snapshot(meta, blob, station, found, device, control_hz, 1 if cur is None else cur.version)
    if cur is not None and cur.digest != s.digest:
        s = live_snapshot(meta, blob, station, found, device, control_hz, cur.version + 1)
    return save_snapshot(meta, station, s)
