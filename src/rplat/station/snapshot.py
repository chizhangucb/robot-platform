"""The station snapshot: devices, calibration and the camera bundle, hashed.

A snapshot is write-once (schema). Its ``digest`` is the sha256 of its content, so two sessions on an unchanged
station share one hash, and any change to a device id, a calibration value, a reference image or the camera
bundle gives a new one. The camera bundle is one versioned object: every camera's role, serial and reference image
digest travel together under one version and one digest, and each camera binding in the snapshot names it.

``dependents`` lists what was built on a snapshot (sessions and twins today). Impact queries over lineage are A09's
(PR 18); ``extra_finders`` is the seam: pass its finder and the answer includes it, nothing here changes.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import re
from dataclasses import dataclass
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


class BundleError(ValueError):
    """A stored camera bundle whose content does not match its own digest, or that cannot be read."""


def latest_bundle(blob: Any, station_id: str) -> CameraBundle | None:
    """The newest stored bundle. Its digest is recomputed from its content: a bundle edited in storage is refused."""
    pat = re.compile(re.escape(_bundle_prefix(station_id)) + r"v(\d+)\.json$")
    versions = [int(m.group(1)) for k in blob.list(_bundle_prefix(station_id)) if (m := pat.match(k))]
    if not versions:
        return None
    key = f"{_bundle_prefix(station_id)}v{max(versions)}.json"
    try:
        bundle = CameraBundle.model_validate_json(blob.get(key))
    except ValueError as e:  # includes pydantic's validation error
        raise BundleError(f"camera bundle {key} cannot be read: {type(e).__name__}") from None
    if bundle.digest != bundle.content_digest():
        raise BundleError(f"camera bundle {key}: its content does not match its digest "
                          f"(stored {bundle.digest[:12]}, content {bundle.content_digest()[:12]})")
    return bundle


def bundle_image_problems(blob: Any, bundle: CameraBundle) -> list[tuple[str, str]]:
    """(role, problem) for each reference image present in storage whose bytes no longer match the bundle's hash.
    A missing image is the reference check's to name."""
    out = []
    for c in bundle.cameras:
        try:
            data = blob.get(c.reference_key)
        except (KeyError, FileNotFoundError):
            continue
        if hashlib.sha256(data).hexdigest() != c.reference_sha256:
            out.append((c.role, f"{c.role}: reference image {c.reference_key} no longer matches the bundle's hash"))
    return out


def save_bundle(blob: Any, station_id: str, bundle: CameraBundle) -> None:
    blob.put(f"{_bundle_prefix(station_id)}v{bundle.version}.json", bundle.model_dump_json().encode("utf-8"))


def plan_bundle(blob: Any, station_id: str, references: dict[str, tuple[Found, bytes]]) -> tuple[CameraBundle, bool]:
    """The bundle these references make, and whether it is new. Same cameras and images as the latest bundle: that
    bundle, not new. Nothing is written."""
    latest = latest_bundle(blob, station_id)
    version = 1 if latest is None else latest.version + 1

    def cameras(v: int) -> list[BundleCamera]:
        return [BundleCamera(role=role, serial=f.serial, reference_key=reference_key(station_id, v, role),
                             reference_sha256=hashlib.sha256(png).hexdigest(), rows=f.shape[0], columns=f.shape[1])
                for role, (f, png) in references.items()]

    if latest is not None and CameraBundle.make(latest.version, cameras(latest.version)).digest == latest.digest:
        return latest, False
    return CameraBundle.make(version, cameras(version)), True


def new_bundle(blob: Any, station_id: str, references: dict[str, tuple[Found, bytes]]) -> CameraBundle:
    """Store each camera's reference PNG and the bundle that holds them (nothing is stored when the latest bundle
    already holds them). Older bundle versions and their images stay."""
    bundle, is_new = plan_bundle(blob, station_id, references)
    if is_new:
        for role, (_, png) in references.items():
            blob.put(reference_key(station_id, bundle.version, role), png)
        save_bundle(blob, station_id, bundle)
    return bundle


def ensure_station(meta: Any, name: str, workspace_id: str, lock: Any = None) -> Station:
    """The station named ``name`` in this workspace, made on first use. Where two runs can come at once, pass the
    index lock (``Index.locked()``): the find and the put run under it, so the second run reuses the first's
    station instead of making another."""
    with lock if lock is not None else contextlib.nullcontext():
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
        params: dict[str, Any] = {}
        if cam is not None:
            params = {"bundle_version": bundle.version, "bundle_digest": bundle.digest}
        elif f.assets:
            params = {"asset_pins": dict(f.assets)}  # the pinned asset hashes (pins.json) this device was built from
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


def diff_roles(changes: Iterable[str]) -> tuple[str, ...]:
    """The device roles a ``diff_snapshots`` list names (each line starts ``role:`` for a device)."""
    return tuple(sorted({c.split(":", 1)[0] for c in changes if ":" in c}))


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
                  version: int, bundle: CameraBundle | None = None,
                  safety_profile: dict[str, Any] | None = None) -> StationSnapshot:
    """The station as it is now, built against the latest camera bundle (or ``bundle``), with its safety profile
    (``rplat.station.limits``)."""
    return build_snapshot(station, version, found, bundle or latest_bundle(blob, station.id),
                          device_calibrations(found, device), control_hz, safety_profile)


class EnrollRefused(RuntimeError):
    """Enrolling over an enrolled station would replace approved calibration or references. Pass ``replace``."""

    def __init__(self, changes: list[str]):
        self.changes = changes
        super().__init__("the station is already enrolled and differs from it: " + "; ".join(changes)
                         + "; enroll with --replace to replace it")


@dataclass
class Enrolled:
    snapshot: StationSnapshot
    replaced: list[str]  # what a --replace overwrote, and where the old copy is kept


def enroll(meta: Any, blob: Any, station: Station, found: tuple[Found, ...], sensors: Any, files: Any, device: Any,
           control_hz: float, replace: bool = False, safety_profile: dict[str, Any] | None = None) -> Enrolled:
    """Record the station as it should be: a reference image per camera (one versioned bundle), the calibration
    file from the device, and a snapshot that becomes current. Enrolling an unchanged station changes nothing.

    Over an enrolled station that differs (the device's calibration is not the approved file, the references or the
    devices changed) it raises ``EnrollRefused`` unless ``replace``; a replace keeps the old bundle version (bundles
    are versioned) and archives the old calibration files, and says so in ``replaced``."""
    cur = current_snapshot(meta, station)
    refs = {f.role: (f, sensors.reference_image(f.role)) for f in found if f.kind == "camera"}
    bundle, bundle_is_new = plan_bundle(blob, station.id, refs)
    changes: list[str] = []
    arms = [f for f in found if f.kind == "arm"]
    if cur is not None:
        changes += diff_snapshots(cur, live_snapshot(meta, blob, station, found, device, control_hz, cur.version,
                                                     bundle=bundle, safety_profile=safety_profile))
        for f in arms:
            try:
                same = files.has(f.role) and files.read(f.role, f.serial) == device.read_calibration(f.role)
            except ValueError:
                same = False
            if not same:
                changes.append(f"{f.role}: device calibration differs from the approved file")
    if bundle_is_new and latest_bundle(blob, station.id) is not None and "reference" not in " ".join(changes):
        changes.append(f"camera bundle v{bundle.version}: references differ from v{bundle.version - 1}")
    changes = list(dict.fromkeys(changes))
    if changes and not replace:
        raise EnrollRefused(changes)
    replaced: list[str] = []
    if changes:
        replaced += [f"camera bundle v{bundle.version - 1} kept; v{bundle.version} replaces it"] if bundle_is_new else []
        for f in arms:
            where = files.archive(f.role)
            if where:
                replaced.append(f"{f.role}: old calibration file kept at {where}")
        replaced += [c for c in changes]
    if bundle_is_new:
        new_bundle(blob, station.id, refs)
    for f in arms:
        files.write(f.role, f.serial, device.read_calibration(f.role))
    s = live_snapshot(meta, blob, station, found, device, control_hz, 1 if cur is None else cur.version, bundle=bundle,
                      safety_profile=safety_profile)
    if cur is not None and cur.digest != s.digest:
        s = live_snapshot(meta, blob, station, found, device, control_hz, cur.version + 1, bundle=bundle,
                          safety_profile=safety_profile)
    return Enrolled(save_snapshot(meta, station, s), replaced)


def enroll_on_first_use(meta: Any, blob: Any, station: Station, wiring: Any, files: Any, device: Any,
                        allow_fakes: bool, lock: Any) -> bool:
    """Enrol a simulated station that has no snapshot yet, from its nominal wiring, as a run does on first use.
    True only for the call that enrolled it. The check and the enrolment run under ``lock`` (the index lock,
    ``Index.locked()``): of two first runs at once, one enrols and the other waits, then finds the snapshot and uses
    it, so a station gets one version-1 snapshot and one run says it enrolled."""
    from rplat.station.discovery import SimStation

    if current_snapshot(meta, station) is not None:
        return False
    with lock:
        if current_snapshot(meta, station) is not None:  # another run enrolled it while this one waited
            return False
        with SimStation(wiring.nominal(), allow_fakes) as live:
            enroll(meta, blob, station, live.found(), live.sensors, files, device, wiring.control_hz,
                   safety_profile=live.safety_profile())
        return True
