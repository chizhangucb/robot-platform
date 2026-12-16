"""Capture for a splat twin: the guide (where to stand), and the capture bundle (the frames and what is known of them).

Data shape
----------

- **Guide**: a look-at target in the station frame, rings of views around it (horizontal distance, height above the
  target, views per ring), the camera's vertical field of view and image size, the anchor cameras (the station's own
  calibrated cameras, each shooting one frame) and the overlap neighbouring views must keep. ``Guide.problems`` refuses
  a guide whose neighbouring views (in a ring, and between rings) overlap less than ``min_overlap``: a pose solver
  cannot chain views that share too little.
- **Capture bundle**: a directory, written whole or not at all::

      capture.json        format, station, source (sim or real), the guide, every frame and the anchor poses
      frames/<name>.png   8-bit RGB, one per frame; its sha256 is in capture.json
      sim_truth.npz       sim captures only: the true pose of every frame and points on every surface (station frame)

  Each frame says its role: ``guide`` (handheld views, used to train) or ``anchor`` (a calibrated station camera,
  used to fix scale and frame, and held out of training so the image gate compares views the splat never saw). An
  anchor names its camera, and ``anchors`` holds that camera's calibrated pose (centre, rotation with the camera's
  axes as columns, looking down its own -z axis, as sim6 reports it) and where that pose came from.
- **Loading** checks everything and reads every file once: the bytes hashed are the bytes decoded. A missing or
  changed file, an unknown key, a non-finite number, a frame of the wrong size, an anchor with no pose or a station
  camera with no anchor is refused by name (``CaptureError``).

Sim capture (``capture_sim``) renders the guide's views of sim6 with the flat renderer, so the truth is known. Two
things differ from the station's ordinary render, both on purpose and the same for every frame, anchors included:

- The renderer draws only the station's named cameras, so a guide view is a camera added through a view of the arm
  that reports more camera poses (``_Posed``). Nothing about the arm or its cell changes.
- The flat renderer skips a part that reaches behind the camera. A handheld camera stands inside the floor slab's
  and the table's extent, so they would vanish from views that plainly see them. Large boxes are cut into tiles, each
  drawn or skipped on its own, as a real camera would see the part in front of it.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import re
import secrets
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["CAPTURE_FORMAT", "Capture", "CaptureError", "Frame", "Guide", "PlannedView", "Ring", "capture_sim",
           "default_guide", "load_capture", "look_at", "sample_surfaces"]

CAPTURE_FORMAT = "rplat.capture/1"
ROLES = ("guide", "anchor")
SOURCES = ("sim", "real")
_NAME = re.compile(r"^[a-z0-9][a-z0-9_]{0,63}$")
MAX_SIDE = 4096
#: the guide's camera, by default: a phone in landscape held at 4:3, the field of view of sim6's fixed cameras
DEFAULT_FOVY = 55.0
DEFAULT_MIN_OVERLAP = 0.6
#: how far the sim capture's environment (the flat renderer's sky and floor backdrop) is put, as points on a dome
DOME_RADIUS_M = 30.0
DOME_POINTS = 8000
#: boxes are cut into tiles of about these half extents (sim capture only, see the module doc)
TILE_ABOVE_M = 0.1
SMALL_TILE_M = 0.006
MAX_TILES_PER_SIDE = 8
#: surface sample spacing for the sim truth, and the most points one part gets (big parts get a coarser spacing)
SAMPLE_SPACING_M = 0.003
SAMPLE_CAP = 500


class CaptureError(ValueError):
    """A guide or capture that cannot be used, with the reason."""


def _plain_numbers(x: Any) -> bool:
    """True when ``x`` is a number or nested lists of numbers, with no bool or text anywhere (``np.asarray`` would turn
    ``True`` into 1.0 and ``"1"`` into 1.0)."""
    if isinstance(x, np.ndarray):
        return x.dtype.kind in "iuf"
    if isinstance(x, (list, tuple)):
        return all(_plain_numbers(v) for v in x)
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _finite(x: Any, what: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    if not _plain_numbers(x):
        raise CaptureError(f"{what}: must be numbers")
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise CaptureError(f"{what}: must be numbers") from None
    if shape is not None and a.shape != shape:
        raise CaptureError(f"{what}: expected shape {shape}, got {a.shape}")
    if not np.all(np.isfinite(a)):
        raise CaptureError(f"{what}: must be finite")
    return a


def _number(x: Any, what: str, lo: float, hi: float, whole: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)) \
            or (whole and not isinstance(x, (int, np.integer))):
        raise CaptureError(f"{what} must be a {'whole number' if whole else 'number'}, got {x!r}")
    f = float(x)
    if not (math.isfinite(f) and lo <= f <= hi):
        raise CaptureError(f"{what} must be from {lo:g} to {hi:g}, got {x!r}")
    return f


def look_at(center: Any, target: Any) -> np.ndarray:
    """The rotation (camera axes as columns, looking down -z, +y up) of a camera at ``center`` looking at ``target``
    with the world's +z up. Refused when it looks straight up or down (no horizon to keep level)."""
    c, t = np.asarray(center, dtype=float), np.asarray(target, dtype=float)
    z = c - t
    n = float(np.linalg.norm(z))
    if n < 1e-9:
        raise CaptureError("a camera cannot look at its own position")
    z = z / n
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        raise CaptureError("a guide view looks straight up or down; give it a horizontal offset")
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# ---------------------------------------------------------------- the guide


@dataclass(frozen=True)
class Ring:
    radius_m: float  # horizontal distance from the target
    height_m: float  # height above the target
    views: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "radius_m", _number(self.radius_m, "ring radius_m", 0.05, 20.0))
        object.__setattr__(self, "height_m", _number(self.height_m, "ring height_m", -20.0, 20.0))
        object.__setattr__(self, "views", int(_number(self.views, "ring views", 3, 360, whole=True)))

    @property
    def elevation_deg(self) -> float:
        return math.degrees(math.atan2(self.height_m, self.radius_m))


@dataclass(frozen=True)
class PlannedView:
    name: str
    role: str
    camera: str | None
    center: np.ndarray
    rotation: np.ndarray
    fovy_deg: float


@dataclass(frozen=True)
class Guide:
    station: str
    target_m: tuple[float, float, float]
    rings: tuple[Ring, ...]
    fovy_deg: float
    width: int
    height: int
    anchors: tuple[str, ...]
    min_overlap: float = DEFAULT_MIN_OVERLAP
    near_views: int = 4  # handheld views beside each station camera, so training sees what it sees
    near_offset_m: float = 0.03

    def __post_init__(self) -> None:
        if not isinstance(self.station, str) or not _NAME.fullmatch(self.station):
            raise CaptureError(f"station must be a plain name, got {self.station!r}")
        object.__setattr__(self, "target_m", tuple(float(v) for v in _finite(self.target_m, "target_m", (3,))))
        if not isinstance(self.rings, (tuple, list)) or not self.rings or not all(isinstance(r, Ring) for r in self.rings):
            raise CaptureError("a guide needs at least one ring of views")
        object.__setattr__(self, "rings", tuple(self.rings))
        object.__setattr__(self, "fovy_deg", _number(self.fovy_deg, "fovy_deg", 10.0, 120.0))
        object.__setattr__(self, "width", int(_number(self.width, "width", 16, MAX_SIDE, whole=True)))
        object.__setattr__(self, "height", int(_number(self.height, "height", 16, MAX_SIDE, whole=True)))
        object.__setattr__(self, "min_overlap", _number(self.min_overlap, "min_overlap", 0.3, 0.95))
        if isinstance(self.anchors, str) or not isinstance(self.anchors, (tuple, list)) or not self.anchors \
                or not all(isinstance(a, str) and _NAME.fullmatch(a) for a in self.anchors) \
                or len(set(self.anchors)) != len(self.anchors):
            raise CaptureError("anchors must name the station's calibrated cameras, each once")
        object.__setattr__(self, "anchors", tuple(self.anchors))
        object.__setattr__(self, "near_views", int(_number(self.near_views, "near_views", 0, 16, whole=True)))
        object.__setattr__(self, "near_offset_m", _number(self.near_offset_m, "near_offset_m", 0.005, 0.5))

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2 * math.atan(math.tan(math.radians(self.fovy_deg) / 2) * self.width / self.height))

    def views(self, anchor_poses: Mapping[str, tuple[Any, Any, float]] | None = None) -> list[PlannedView]:
        """The guide views: ring by ring, each looking at the target; then ``near_views`` beside each station camera
        (``near_offset_m`` off its centre in its own image plane, the same way and field of view), which need the
        station cameras' poses. Anchor views themselves are the station's own cameras, not planned here."""
        t = np.asarray(self.target_m)
        out, k = [], 0
        for ring in self.rings:
            for i in range(ring.views):
                a = 2 * math.pi * i / ring.views
                c = t + np.array([ring.radius_m * math.cos(a), ring.radius_m * math.sin(a), ring.height_m])
                out.append(PlannedView(f"guide_{k:03d}", "guide", None, c, look_at(c, t), self.fovy_deg))
                k += 1
        if self.near_views:
            if anchor_poses is None:
                raise CaptureError("views beside the station cameras need the cameras' calibrated poses")
            for cam in self.anchors:
                if cam not in anchor_poses:
                    raise CaptureError(f"no calibrated pose for station camera {cam!r}")
                c0, r0, fovy = anchor_poses[cam]
                c0, r0 = _finite(c0, f"{cam} centre", (3,)), _finite(r0, f"{cam} rotation", (3, 3))
                for i in range(self.near_views):
                    a = 2 * math.pi * i / self.near_views
                    c = c0 + self.near_offset_m * (math.cos(a) * r0[:, 0] + math.sin(a) * r0[:, 1])
                    out.append(PlannedView(f"guide_{k:03d}", "guide", None, c, r0.copy(), float(fovy)))
                    k += 1
        return out

    def problems(self) -> list[str]:
        """Why a pose solver could not chain these views, or [] when it could: neighbours in a ring must overlap by
        ``min_overlap`` of the horizontal field of view, and neighbouring rings by that share of the vertical one."""
        out = []
        for n, ring in enumerate(self.rings):
            e = math.radians(ring.elevation_deg)
            step = math.degrees(2 * math.asin(min(1.0, math.cos(e) * math.sin(math.pi / ring.views))))
            overlap = 1 - step / self.hfov_deg
            if overlap < self.min_overlap:
                out.append(f"ring {n}: neighbouring views turn {step:.1f} deg, an overlap of {overlap:.2f}; need "
                           f"{self.min_overlap:.2f} (more views in the ring)")
        elev = sorted(r.elevation_deg for r in self.rings)
        for lo, hi in zip(elev, elev[1:]):
            overlap = 1 - (hi - lo) / self.fovy_deg
            if overlap < self.min_overlap:
                out.append(f"rings at {lo:.1f} and {hi:.1f} deg elevation overlap {overlap:.2f}; need "
                           f"{self.min_overlap:.2f} (add a ring between them)")
        return out

    def text(self) -> str:
        lines = [f"Capture guide for {self.station}",
                 "Before: park the arm at its home pose, clear the cell of anything that moves, fix the lights.",
                 f"Camera: {self.width}x{self.height}, vertical field of view {self.fovy_deg:g} deg, fixed focus and "
                 "exposure, no zoom.",
                 f"Aim every handheld view at the point {list(self.target_m)} m (station frame)."]
        k = 0
        for n, r in enumerate(self.rings):
            lines.append(f"Ring {n}: {r.views} views, {r.radius_m:g} m out and {r.height_m:g} m above the target "
                         f"({r.elevation_deg:.0f} deg up), every {360 / r.views:.1f} deg around: "
                         f"guide_{k:03d} to guide_{k + r.views - 1:03d}.")
            k += r.views
        if self.near_views:
            lines.append(f"Beside each station camera ({', '.join(self.anchors)}): {self.near_views} views "
                         f"{self.near_offset_m * 100:g} cm off its lens, around it, pointing the same way with the "
                         "same field of view.")
        lines.append("Then one frame from each calibrated station camera, nothing moved: "
                     + ", ".join(f"anchor_{a}" for a in self.anchors) + ".")
        lines.append(f"Neighbouring views overlap at least {self.min_overlap:.0%}.")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"station": self.station, "target_m": list(self.target_m),
                "rings": [{"radius_m": r.radius_m, "height_m": r.height_m, "views": r.views} for r in self.rings],
                "fovy_deg": self.fovy_deg, "width": self.width, "height": self.height, "anchors": list(self.anchors),
                "min_overlap": self.min_overlap, "near_views": self.near_views, "near_offset_m": self.near_offset_m}

    @classmethod
    def from_dict(cls, d: Any) -> "Guide":
        keys = {"station", "target_m", "rings", "fovy_deg", "width", "height", "anchors", "min_overlap", "near_views",
                "near_offset_m"}
        if not isinstance(d, Mapping) or set(d) != keys:
            raise CaptureError(f"a guide holds exactly {sorted(keys)}")
        rings = d["rings"]
        if not isinstance(rings, list) or not all(isinstance(r, Mapping) and set(r) == {"radius_m", "height_m", "views"}
                                                  for r in rings):
            raise CaptureError("guide rings are a list of {radius_m, height_m, views}")
        return cls(d["station"], d["target_m"], tuple(Ring(**r) for r in rings), d["fovy_deg"], d["width"],
                   d["height"], tuple(d["anchors"]) if isinstance(d["anchors"], list) else d["anchors"],
                   d["min_overlap"], d["near_views"], d["near_offset_m"])


def default_guide(station: str = "sim6", width: int = 160, height: int = 120) -> Guide:
    """sim6's guide: three rings 1.2 m from the middle of the table (15, 35 and 55 deg up) and its three cameras."""
    if station != "sim6":
        raise CaptureError(f"no capture guide for station {station!r}; known: sim6")
    rings = []
    for elev, views in ((15.0, 16), (35.0, 14), (55.0, 10)):
        e = math.radians(elev)
        rings.append(Ring(round(1.2 * math.cos(e), 4), round(1.2 * math.sin(e), 4), views))
    return Guide("sim6", (0.15, 0.05, 0.05), tuple(rings), DEFAULT_FOVY, width, height, ("front", "overhead", "wrist"))


# ---------------------------------------------------------------- the bundle


@dataclass(frozen=True)
class Frame:
    name: str
    role: str
    camera: str | None
    fovy_deg: float
    image: np.ndarray  # HxWx3 uint8
    sha256: str


@dataclass
class Capture:
    """A loaded capture bundle: every file read once and checked."""

    path: Path
    station: str
    source: str
    guide: Guide
    frames: dict[str, Frame]
    anchors: dict[str, tuple[np.ndarray, np.ndarray, str]]  # camera -> (centre, rotation, where the pose came from)
    digest: str  # sha256 of capture.json as read
    truth: dict[str, np.ndarray] | None = None  # sim only: centers, rotations, names, points
    truth_sha256: str | None = None
    manifest: dict[str, Any] = field(default_factory=dict)

    def of_role(self, role: str) -> list[Frame]:
        return [f for f in self.frames.values() if f.role == role]

    def anchor_frame(self, camera: str) -> Frame:
        hits = [f for f in self.frames.values() if f.role == "anchor" and f.camera == camera]
        if len(hits) != 1:
            raise CaptureError(f"capture has {len(hits)} anchor frames of camera {camera!r}, need exactly one")
        return hits[0]


def _png_bytes(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _decode_png(data: bytes, what: str) -> np.ndarray:
    from PIL import Image

    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise CaptureError(f"{what}: not a PNG")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            if im.mode != "RGB":
                raise CaptureError(f"{what}: must be 8-bit RGB, got mode {im.mode}")
            return np.asarray(im).copy()
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise CaptureError(f"{what}: cannot read the image ({e})") from None


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_once(root: Path, rel: str, what: str) -> bytes:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise CaptureError(f"{what}: file {rel!r} must be a plain path inside the capture")
    p = root / rel
    # every part of the path, not just the last: a linked directory would read files from outside the bundle
    cur = root
    for part in Path(rel).parts:
        cur = cur / part
        if cur.is_symlink():
            raise CaptureError(f"{what}: {rel} goes through a link ({cur.name}); a capture holds plain files only")
    if not p.is_file():
        raise CaptureError(f"{what}: {rel} is missing (or not a plain file)")
    try:
        return p.read_bytes()
    except OSError as e:
        raise CaptureError(f"{what}: cannot read {rel}: {e}") from None


def load_capture(path: str | Path) -> Capture:
    """Read and check a capture bundle (see the module doc). Every problem is refused by name."""
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise CaptureError(f"capture: {root} is not a directory (a link to one is refused too)")
    raw = _read_once(root, "capture.json", "capture")
    try:
        m = json.loads(raw.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(
            CaptureError(f"capture.json: {c} is not a number")))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CaptureError(f"capture.json is not JSON: {e}") from None
    keys = {"format", "station", "source", "guide", "frames", "anchors", "truth"}
    if not isinstance(m, dict) or set(m) != keys:
        raise CaptureError(f"capture.json holds exactly {sorted(keys)}")
    if m["format"] != CAPTURE_FORMAT:
        raise CaptureError(f"capture.json: format must be {CAPTURE_FORMAT!r}, got {m['format']!r}")
    if m["source"] not in SOURCES:
        raise CaptureError(f"capture.json: source must be one of {SOURCES}, got {m['source']!r}")
    guide = Guide.from_dict(m["guide"])
    if guide.station != m["station"]:
        raise CaptureError(f"the guide is for {guide.station!r}, the capture says {m['station']!r}")
    if not isinstance(m["frames"], list) or not m["frames"]:
        raise CaptureError("capture.json: frames must be a non-empty list")
    frames: dict[str, Frame] = {}
    fkeys = {"name", "file", "sha256", "role", "camera", "width", "height", "fovy_deg"}
    for i, f in enumerate(m["frames"]):
        if not isinstance(f, dict) or set(f) != fkeys:
            raise CaptureError(f"frame {i}: holds exactly {sorted(fkeys)}")
        name = f["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name) or name in frames:
            raise CaptureError(f"frame {i}: name {name!r} must be a plain, unique name")
        if f["role"] not in ROLES:
            raise CaptureError(f"frame {name}: role must be one of {ROLES}, got {f['role']!r}")
        cam = f["camera"]
        if (f["role"] == "anchor") != isinstance(cam, str) or (cam is not None and cam not in guide.anchors):
            raise CaptureError(f"frame {name}: an anchor names one of the guide's cameras {list(guide.anchors)}, a "
                               "guide frame names none")
        w = int(_number(f["width"], f"frame {name} width", 16, MAX_SIDE, whole=True))
        h = int(_number(f["height"], f"frame {name} height", 16, MAX_SIDE, whole=True))
        fovy = _number(f["fovy_deg"], f"frame {name} fovy_deg", 10.0, 120.0)
        data = _read_once(root, f["file"], f"frame {name}")
        if _sha(data) != f["sha256"]:
            raise CaptureError(f"frame {name}: {f['file']} does not match its sha256 (changed since capture)")
        img = _decode_png(data, f"frame {name}")
        if img.shape != (h, w, 3):
            raise CaptureError(f"frame {name}: image is {img.shape[1]}x{img.shape[0]}, capture.json says {w}x{h}")
        if f["role"] == "guide" and (w, h) != (guide.width, guide.height):
            raise CaptureError(f"frame {name}: guide frames are {guide.width}x{guide.height}, got {w}x{h}")
        frames[name] = Frame(name, f["role"], cam, fovy, img, f["sha256"])
    if not isinstance(m["anchors"], dict) or set(m["anchors"]) != set(guide.anchors):
        raise CaptureError(f"capture.json: anchors must give a calibrated pose for exactly {sorted(guide.anchors)}")
    anchors = {}
    for cam, a in m["anchors"].items():
        if not isinstance(a, dict) or set(a) != {"center", "rotation", "source"} or not isinstance(a["source"], str) \
                or not a["source"].strip():
            raise CaptureError(f"anchor {cam}: holds exactly center, rotation and a non-blank source")
        from rplat.twin.align import AlignError, check_rotation

        c = _finite(a["center"], f"anchor {cam} center", (3,))
        try:
            r = check_rotation(_finite(a["rotation"], f"anchor {cam} rotation", (3, 3)), f"anchor {cam} rotation")
        except AlignError as e:
            raise CaptureError(str(e)) from None
        anchors[cam] = (c, r, a["source"])
    cap = Capture(root, m["station"], m["source"], guide, frames, anchors, _sha(raw), manifest=m)
    for cam in guide.anchors:
        cap.anchor_frame(cam)
    if not cap.of_role("guide"):
        raise CaptureError("a capture needs guide frames to train on")
    if m["source"] == "sim":
        t = m["truth"]
        if not isinstance(t, dict) or set(t) != {"file", "sha256"}:
            raise CaptureError("a sim capture names its truth file and its sha256")
        data = _read_once(root, t["file"], "sim truth")
        if _sha(data) != t["sha256"]:
            raise CaptureError("sim truth does not match its sha256")
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                truth = {k: z[k] for k in ("names", "centers", "rotations", "points")}
        except (OSError, ValueError, KeyError) as e:
            raise CaptureError(f"sim truth cannot be read: {e}") from None
        n = len(truth["names"])
        if truth["centers"].shape != (n, 3) or truth["rotations"].shape != (n, 3, 3) \
                or truth["points"].ndim != 2 or truth["points"].shape[1:] != (3,) \
                or set(map(str, truth["names"])) != set(frames) \
                or not all(np.all(np.isfinite(truth[k])) for k in ("centers", "rotations", "points")):
            raise CaptureError("sim truth does not hold one finite pose per frame and finite points")
        cap.truth, cap.truth_sha256 = truth, t["sha256"]
    elif m["truth"] is not None:
        raise CaptureError("a real capture has no sim truth")
    return cap


# ---------------------------------------------------------------- sim capture


def _tiles(prims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Boxes cut into tiles (see the module doc): a big box into tiles up to ``TILE_ABOVE_M`` across, a small one into
    tiles up to ``SMALL_TILE_M``, each axis at most ``MAX_TILES_PER_SIDE``. Everything else as it is."""
    out = []
    for p in prims:
        size = np.asarray(p["size"], dtype=float)
        if p["kind"] != "box":
            out.append(p)
            continue
        step = TILE_ABOVE_M if max(size[:3]) > TILE_ABOVE_M else SMALL_TILE_M
        n = [min(MAX_TILES_PER_SIDE, max(1, math.ceil(size[i] / step))) for i in range(3)]
        for i in range(n[0]):
            for j in range(n[1]):
                for k in range(n[2]):
                    off = np.array([(-1 + (2 * i + 1) / n[0]) * size[0], (-1 + (2 * j + 1) / n[1]) * size[1],
                                    (-1 + (2 * k + 1) / n[2]) * size[2]])
                    out.append({**p, "pos": p["pos"] + p["mat"] @ off,
                                "size": np.array([size[0] / n[0], size[1] / n[1], size[2] / n[2]])})
    return out


def _grid(lo: float, hi: float, spacing: float) -> np.ndarray:
    n = max(1, math.ceil((hi - lo) / spacing))
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n


def _fibonacci(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _surface_local(kind: str, size: np.ndarray, spacing: float) -> np.ndarray:
    if kind == "box":
        a, b, c = size[:3]
        pts = []
        for axis, (u, v), half in ((0, (b, c), a), (1, (a, c), b), (2, (a, b), c)):
            uu, vv = np.meshgrid(_grid(-u, u, spacing), _grid(-v, v, spacing), indexing="ij")
            for sign in (-1.0, 1.0):
                q = np.zeros((uu.size, 3))
                others = [k for k in range(3) if k != axis]
                q[:, others[0]], q[:, others[1]], q[:, axis] = uu.ravel(), vv.ravel(), sign * half
                pts.append(q)
        return np.concatenate(pts)
    if kind == "sphere":
        r = float(size[0])
        return r * _fibonacci(max(12, math.ceil(4 * math.pi * r * r / spacing ** 2)))
    r, h = float(size[0]), float(size[1])
    ring_n = max(8, math.ceil(2 * math.pi * r / spacing))
    a = np.linspace(0, 2 * math.pi, ring_n, endpoint=False)
    zs = _grid(-h, h, spacing)
    side = np.stack([np.repeat(r * np.cos(a)[None], len(zs), 0).ravel(), np.repeat(r * np.sin(a)[None], len(zs), 0).ravel(),
                     np.repeat(zs[:, None], ring_n, 1).ravel()], axis=1)
    if kind == "capsule":
        cap = r * _fibonacci(max(12, math.ceil(4 * math.pi * r * r / spacing ** 2)))
        ends = np.concatenate([cap[cap[:, 2] >= 0] + [0, 0, h], cap[cap[:, 2] < 0] - [0, 0, h]])
        return np.concatenate([side, ends])
    disc = []
    for rr in _grid(0, r, spacing):
        n = max(6, math.ceil(2 * math.pi * rr / spacing))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        disc.append(np.stack([rr * np.cos(t), rr * np.sin(t)], axis=1))
    d = np.concatenate(disc)
    caps = [np.column_stack([d, np.full(len(d), z)]) for z in (-h, h)]
    return np.concatenate([side, *caps])


def _area(kind: str, size: np.ndarray) -> float:
    if kind == "box":
        a, b, c = size[:3]
        return 8 * (a * b + b * c + a * c)
    r, h = float(size[0]), float(size[1]) if len(size) > 1 else 0.0
    if kind == "sphere":
        return 4 * math.pi * r * r
    return 2 * math.pi * r * 2 * h + (4 * math.pi * r * r if kind == "capsule" else 2 * math.pi * r * r)


def sample_surfaces(prims: Sequence[Mapping[str, Any]], spacing: float = SAMPLE_SPACING_M,
                    cap: int = SAMPLE_CAP) -> np.ndarray:
    """Points on every part's surface, in the station frame. A part whose surface would take more than ``cap`` points
    at ``spacing`` gets a coarser spacing."""
    out = []
    for p in prims:
        size = np.asarray(p["size"], dtype=float)
        s = max(spacing, math.sqrt(_area(p["kind"], size) / cap))
        out.append(np.asarray(p["pos"]) + _surface_local(p["kind"], size, s) @ np.asarray(p["mat"]).T)
    if not out:
        raise CaptureError("the station has no visible parts to sample")
    return np.concatenate(out)


def _posed_arm(arm: Any, extra: Mapping[str, tuple[np.ndarray, np.ndarray, float]], prims: list[dict[str, Any]]) -> Any:
    """A view of ``arm`` that also reports the ``extra`` camera poses and draws ``prims`` (the tiled parts)."""
    base = type(arm)

    class _Posed(base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:  # no robot is built: this only reports poses and parts
            pass

        def camera_names(self) -> tuple[str, ...]:
            return tuple(arm.camera_names()) + tuple(extra)

        def camera_poses(self) -> dict[str, tuple[Any, Any, float]]:
            return {**arm.camera_poses(), **extra}

        def primitives(self) -> list[dict[str, Any]]:
            return prims

    return _Posed()


def capture_sim(out: str | Path, guide: Guide | None = None, *, arm: Any = None, renderer: Any = None) -> Path:
    """Render ``guide`` (default: sim6's) from the sim6 cell into a new capture bundle at ``out`` (refused if it
    exists). Written whole or not at all: into a temporary directory beside ``out``, renamed into place at the end."""
    from rplat import slots

    guide = guide or default_guide()
    bad = guide.problems()
    if bad:
        raise CaptureError("the guide cannot be captured: " + "; ".join(bad))
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise CaptureError(f"{out} exists; a capture is never written over another")
    if arm is None:
        arm = slots.create("robot", guide.station)
        arm.connect()
    if renderer is None:
        renderer = slots.create("renderer", "flat")
    poses = arm.camera_poses()
    missing = [a for a in guide.anchors if a not in poses]
    if missing:
        raise CaptureError(f"station {guide.station} has no cameras {missing}")
    planned = guide.views(poses)
    extra = {v.name: (v.center, v.rotation, v.fovy_deg) for v in planned}
    prims = _tiles(arm.primitives())
    view = _posed_arm(arm, extra, prims)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(out)  # the claim: one writer per bundle; it stays empty (unloadable) until the rename below
    except FileExistsError:
        raise CaptureError(f"{out} exists; a capture is never written over another") from None
    tmp = out.parent / f".{out.name}.{secrets.token_hex(4)}.tmp"
    try:
        (tmp / "frames").mkdir(parents=True)
        frames, names, centers, rots = [], [], [], []
        shots = [(v.name, "guide", None, v.name, guide.width, guide.height) for v in planned]
        shots += [(f"anchor_{a}", "anchor", a, a, guide.width, guide.height) for a in guide.anchors]
        for name, role, cam, src, w, h in shots:
            img = renderer.render(view, src, w, h)
            data = _png_bytes(np.ascontiguousarray(img, dtype=np.uint8))
            (tmp / "frames" / f"{name}.png").write_bytes(data)
            c, r, fovy = view.camera_poses()[src]
            frames.append({"name": name, "file": f"frames/{name}.png", "sha256": _sha(data), "role": role,
                           "camera": cam, "width": w, "height": h, "fovy_deg": float(fovy)})
            names.append(name)
            centers.append(np.asarray(c, dtype=float))
            rots.append(np.asarray(r, dtype=float))
        dome = np.asarray(guide.target_m) + DOME_RADIUS_M * _fibonacci(DOME_POINTS)
        points = np.concatenate([sample_surfaces(prims), dome])
        buf = io.BytesIO()
        np.savez(buf, names=np.array(names), centers=np.stack(centers), rotations=np.stack(rots), points=points)
        truth = buf.getvalue()
        (tmp / "sim_truth.npz").write_bytes(truth)
        anchors = {a: {"center": [float(x) for x in poses[a][0]], "rotation": np.asarray(poses[a][1]).tolist(),
                       "source": f"{guide.station} camera pose at capture (pinned MJCF, arm at its home pose)"}
                   for a in guide.anchors}
        manifest = {"format": CAPTURE_FORMAT, "station": guide.station, "source": "sim", "guide": guide.to_dict(),
                    "frames": frames, "anchors": anchors,
                    "truth": {"file": "sim_truth.npz", "sha256": _sha(truth)}}
        (tmp / "capture.json").write_text(json.dumps(manifest, indent=1, sort_keys=True, allow_nan=False),
                                          encoding="utf-8")
        os.rename(tmp, out)  # replaces the empty claim with the whole bundle in one step
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        with contextlib.suppress(OSError):
            os.rmdir(out)  # only while it is still our empty claim
        raise
    return out
