"""The station check: identity, reference images, stream health and calibration, as pass or a named block.

``run_check`` runs every check (a block does not hide the next one) and returns a ``CheckReport``. It passes only
when nothing blocks. A check can be skipped on purpose: a skip names the check (and optionally a role), a reason
and who skipped it, it is recorded as a ``CheckException`` (excluded from clean comparisons), and the report lists it.
A skip waives the finding; it never hides it. No check moves a motor.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from rplat.schema import StationSnapshot
from rplat.station import calibration as cal
from rplat.station.discovery import Finding, Found, check_identity
from rplat.station.snapshot import BundleError, bundle_image_problems, diff_roles, diff_snapshots, latest_bundle

CHECKS = ("identity", "reference_image", "stream_health", "calibration", "snapshot")
PIXEL_DELTA = 0.12  # a pixel counts as changed when any channel moves more than this (0..1)
REFERENCE_MAX_DIFF = 0.10  # fraction of changed pixels allowed; a cell at rest is 0.00, another camera is 0.37 or more
HEALTH_READS = 5
MAX_AGE_S = 0.5  # a sample older than this when read is stale


@dataclass(frozen=True)
class Skip:
    """A check skipped on purpose. ``role`` None skips the check for every role."""

    check: str
    reason: str
    by: str  # member id
    role: str | None = None

    def covers(self, f: Finding) -> bool:
        return f.check == self.check and (self.role is None or self.role in f.roles)

    @property
    def name(self) -> str:
        return self.check if self.role is None else f"{self.check}:{self.role}"


@dataclass
class CheckReport:
    station: str
    findings: list[Finding] = field(default_factory=list)  # what blocks
    waived: list[tuple[Finding, Skip]] = field(default_factory=list)
    skips: list[Skip] = field(default_factory=list)
    ran: tuple[str, ...] = CHECKS
    elapsed_s: float = 0.0
    live_digest: str | None = None
    enrolled_digest: str | None = None
    exception_ids: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.findings

    def text(self) -> str:
        head = "PASS" if self.passed else "BLOCKED"
        lines = [f"{head} {self.station}: {len(self.ran)} checks in {self.elapsed_s:.2f}s"]
        if self.enrolled_digest:
            lines.append(f"  snapshot enrolled {self.enrolled_digest} live {self.live_digest}")
        lines += [f"  {f.line()}" for f in self.findings]
        lines += [f"  skipped {s.name}: {s.reason} (by {s.by})" for s in self.skips]
        lines += [f"    waived: {f.line()}" for f, _ in self.waived]
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "station": self.station, "passed": self.passed, "elapsed_s": round(self.elapsed_s, 4), "ran": list(self.ran),
            "blocks": [{"check": f.check, "roles": list(f.roles), "detail": f.detail} for f in self.findings],
            "skipped": [{"check": s.name, "reason": s.reason, "by": s.by} for s in self.skips],
            "waived": [{"check": f.check, "roles": list(f.roles), "detail": f.detail} for f, _ in self.waived],
            "exceptions": list(self.exception_ids),
            "live_digest": self.live_digest, "enrolled_digest": self.enrolled_digest,
        }


def _decode(png: bytes) -> Any:
    import numpy as np
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def image_difference(live: Any, reference_png: bytes) -> float | None:
    """Fraction (0..1) of pixels that differ from a reference PNG by more than ``PIXEL_DELTA``; None when the sizes
    differ. A few moved objects change a few pixels, another camera's view changes most of them."""
    import numpy as np

    ref = _decode(reference_png)
    img = np.asarray(live)
    if img.shape != ref.shape:
        return None
    return float((np.abs(img.astype(np.int16) - ref.astype(np.int16)).max(axis=2) / 255.0 > PIXEL_DELTA).mean())


def check_references(snapshot: StationSnapshot, frames: dict[str, Any], blob: Any,
                     max_diff: float = REFERENCE_MAX_DIFF) -> list[Finding]:
    """Each camera role's live frame against its reference image. A camera with no reference blocks."""
    out: list[Finding] = []
    for d in snapshot.devices:
        if d.kind != "camera":
            continue
        if not d.reference_image:
            out.append(Finding("reference_image", (d.role,), f"{d.role} has no reference image"))
            continue
        try:
            png = blob.get(d.reference_image)
        except (KeyError, FileNotFoundError):
            out.append(Finding("reference_image", (d.role,), f"{d.role}: reference image {d.reference_image} is "
                                                              "missing from storage"))
            continue
        frame = frames.get(d.role)
        if frame is None:
            out.append(Finding("reference_image", (d.role,), f"{d.role}: no frame to compare"))
            continue
        diff = image_difference(frame, png)
        if diff is None:
            out.append(Finding("reference_image", (d.role,), f"{d.role}: live frame and reference differ in size"))
        elif diff > max_diff:
            out.append(Finding("reference_image", (d.role,), f"{d.role}: live view does not match its reference "
                                                              f"({diff:.0%} of pixels differ, limit {max_diff:.0%})"))
    return out


def check_streams(sensors: Any, reads: int = HEALTH_READS, max_age_s: float = MAX_AGE_S,
                  now: Callable[[], float] = time.monotonic) -> tuple[list[Finding], dict[str, Any]]:
    """Read the streams ``reads`` times. Each modality must deliver every time, in order, fresh, in its stated shape,
    with finite numbers. Returns findings and the last frame of each camera role (for the reference check)."""
    import numpy as np

    specs = {m.role: m for m in sensors.modalities()}
    keys = {m.role: m.key for m in sensors.modalities()}
    last_t: dict[str, int] = {}
    problems: dict[str, str] = {}
    frames: dict[str, Any] = {}
    for _ in range(reads):
        try:
            got = sensors.read()
        except Exception as e:  # a failing driver is a block, named, not a crash
            return [Finding("stream_health", tuple(specs), f"reading the sensors failed: {type(e).__name__}: {e}")], frames
        for role, spec in specs.items():
            if role in problems:
                continue
            s = got.get(keys[role])
            if s is None:
                problems[role] = f"{role}: no sample delivered"
                continue
            data = np.asarray(s.data)
            if tuple(data.shape) != tuple(spec.shape):
                problems[role] = f"{role}: sample shape {tuple(data.shape)}, stream says {tuple(spec.shape)}"
            elif data.dtype.kind == "f" and not np.isfinite(data).all():
                problems[role] = f"{role}: sample holds NaN or infinity"
            elif role in last_t and s.capture_time_ns <= last_t[role]:
                problems[role] = (f"{role}: capture times do not advance (a repeated or older sample: "
                                  f"{s.capture_time_ns} after {last_t[role]})")
            elif now() - s.capture_time_ns / 1e9 > max_age_s:
                problems[role] = f"{role}: stale sample ({now() - s.capture_time_ns / 1e9:.2f}s old, limit {max_age_s}s)"
            elif s.receive_time_ns < s.capture_time_ns:
                problems[role] = f"{role}: sample arrived before it was captured"
            last_t[role] = s.capture_time_ns
            if spec.kind == "image":
                frames[role] = data
    return [Finding("stream_health", (r,), m) for r, m in problems.items()], frames


def check_calibrations(roles: Iterable[str], device: cal.CalibrationDevice, files: cal.CalibrationFile,
                       serials: dict[str, str] | None = None) -> list[Finding]:
    out = []
    for role in roles:
        diff = cal.compare(role, device, files, (serials or {}).get(role))
        if not diff.ok:
            out.append(Finding("calibration", (role,), diff.describe()))
    return out


def run_check(*, station: str, expected: StationSnapshot | None, found: tuple[Found, ...], sensors: Any, blob: Any,
              files: cal.CalibrationFile, device: cal.CalibrationDevice, skips: Iterable[Skip] = (),
              live_snapshot: Callable[[], StationSnapshot] | None = None) -> CheckReport:
    """All four checks against the enrolled snapshot. No enrolled snapshot is one block: nothing to check against."""
    t0 = time.monotonic()
    skips = list(skips)
    report = CheckReport(station=station, skips=skips)
    found_all: list[Finding] = []
    if expected is None:
        found_all.append(Finding("enrollment", (), f"{station} has no enrolled snapshot; run `rplat station enroll`"))
    else:
        found_all += check_identity(expected.devices, found)
        stream, frames = check_streams(sensors)
        found_all += stream
        found_all += check_references(expected, frames, blob)
        serials = {d.role: d.serial for d in expected.devices}
        found_all += check_calibrations([c.role for c in expected.calibrations], device, files, serials)
        report.enrolled_digest = expected.digest
        try:
            bundle = latest_bundle(blob, expected.station_id)
            for role, why in (bundle_image_problems(blob, bundle) if bundle else ()):
                found_all.append(Finding("reference_image", (role,), why))
            if live_snapshot is not None:
                live = live_snapshot()
                report.live_digest = live.digest
                if live.digest != expected.digest:
                    changes = diff_snapshots(expected, live) or ["content differs"]
                    found_all.append(Finding("snapshot", diff_roles(changes), "the station differs from its enrolled "
                                             f"snapshot: {'; '.join(changes)}"))
        except BundleError as e:
            found_all.append(Finding("snapshot", (), str(e)))
    for f in found_all:
        by = next((s for s in skips if s.covers(f)), None)
        (report.waived.append((f, by)) if by else report.findings.append(f))
    report.elapsed_s = time.monotonic() - t0
    return report


def record_skips(meta: Any, report: CheckReport, workspace_id: str, station_id: str) -> list[str]:
    """Store each skip as a ``CheckException`` on the station. Returns the exception ids."""
    from rplat.schema import CheckException

    ids = []
    for s in report.skips:
        ex = meta.put(CheckException(workspace_id=workspace_id, check=s.name, skipped_by=s.by, reason=s.reason,
                                     station_id=station_id))
        ids.append(ex.id)
    report.exception_ids = ids
    return ids


__all__ = ["CHECKS", "CheckReport", "Skip", "check_references", "check_streams", "check_calibrations", "image_difference",
           "record_skips", "run_check"]
