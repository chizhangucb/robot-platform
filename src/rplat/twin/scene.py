"""The twin's scene: ``scene.yaml``, where every value says where it came from.

A twin is only as good as its numbers, and a number nobody can trace is a guess that looks like a measurement. So a
scene value is a pair: the value and its source. A value with no source is refused when the scene is built, loaded or
changed; there is no way to hold one.

A source is a tag and a reference. The tag says what kind of evidence stands behind the value, and the tag's rank says
which fidelity level it can support (``fidelity.py`` reads the ranks):

====================  ====  ==============================================================
tag                   rank  meaning
====================  ====  ==============================================================
``default``           1     a library or author default nobody checked against the station
``asset``             1     read from a pinned simulation asset, or drawn by hand
``datasheet``         1     a manufacturer's stated number
``measured``          2     measured on the real station (ruler, scale, protractor)
``scan``              2     taken from a scan of the real station
``calibration``       2     read from the station's calibration file
``identified``        3     fitted to real data (system ID) with a residual on record
``capture``           3     taken from a capture of the real station (splat, filmed views)
====================  ====  ==============================================================

Keys are dotted paths. The first part is the section: ``geometry``, ``physics``, ``cameras`` or ``visual``.

A value in ``geometry``, ``physics`` or ``cameras`` is a finite number or a non-empty list of finite numbers (no text,
no booleans), and a key with a known unit (``radius_m``, ``mass_kg``, ``fovy_deg``, ``range_rad`` and the rest of
``RANGES``) must be in that unit's range. ``visual`` may also hold text (a splat digest). The same rules check a real
measurement before a gate compares it (``check_value``).

    twin_of: sim6
    values:
      geometry.ball.radius_m: {value: 0.02, source: {tag: asset, ref: "sim6_cell.xml"}}
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import secrets
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator, model_validator

from rplat import yamlfile
from rplat.twin._num import finite

__all__ = ["SOURCE_TAGS", "SECTIONS", "NUMERIC_SECTIONS", "RANGES", "Scene", "SceneError", "SceneValue", "Source",
           "check_value", "scene_from_sim6", "base_keys", "base_shapes"]

#: tag -> rank. The rank is the fidelity level (1 to 3) the evidence can support.
SOURCE_TAGS: dict[str, int] = {"default": 1, "asset": 1, "datasheet": 1, "measured": 2, "scan": 2, "calibration": 2,
                               "identified": 3, "capture": 3}
SECTIONS = ("geometry", "physics", "cameras", "visual")
#: sections whose values are numbers only
NUMERIC_SECTIONS = ("geometry", "physics", "cameras")


def _positive(x: float) -> bool:
    return x > 0


def _not_negative(x: float) -> bool:
    return x >= 0


#: last key part -> (check on every number, what it says). A key whose last part is not here may be any finite number.
RANGES: dict[str, tuple[Any, str]] = {
    "radius_m": (_positive, "above 0"),
    "half_extents_m": (_positive, "above 0"),
    "floor_half_extents_m": (_positive, "above 0"),
    "mass_kg": (_positive, "above 0"),
    "timestep_s": (_positive, "above 0"),
    "kp": (_positive, "above 0"),
    "fovy_deg": (lambda x: 0 < x < 180, "between 0 and 180"),
    "friction": (_not_negative, "0 or more"),
    "damping": (_not_negative, "0 or more"),
    "armature": (_not_negative, "0 or more"),
    "frictionloss": (_not_negative, "0 or more"),
}


class SceneError(ValueError):
    """A scene that breaks the rules: a value with no source, a bad key, an unreadable file."""


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    tag: str
    ref: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]  # a file, page, measurement id

    @field_validator("tag")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in SOURCE_TAGS:
            raise ValueError(f"unknown source tag {v!r}; tags: {', '.join(SOURCE_TAGS)}")
        return v

    @property
    def rank(self) -> int:
        return SOURCE_TAGS[self.tag]


Scalar = float | int | str | bool
Value = Scalar | tuple[float | int, ...]


def _number(x: Any) -> float:
    """A finite number as a float, or ValueError, through the shared check (``rplat.twin._num``): checked as given,
    so a bool and text are refused, never read as 1.0, 0.0 or a parsed number."""
    f = finite(x)
    if f is None:
        raise ValueError(f"a scene number must be a finite number (an int or a float), got {x!r}")
    return f


def _finite(v: Any) -> Any:
    """Runs on the raw value, before pydantic converts it (which would turn ``[True, "0"]`` into ``(1.0, 0.0)``).
    A value is text, a finite number, or a non-empty list of finite numbers; a bool is none of them. Where text may
    stand is the section rule in ``check_value``."""
    if isinstance(v, (tuple, list)):
        if not v:
            raise ValueError("a scene value list must hold at least one number")
        for x in v:
            _number(x)
    elif not isinstance(v, str):
        _number(v)
    return v


def check_value(key: str, value: Any) -> tuple[float, ...] | None:
    """Refuse a value that cannot stand at ``key``: text or a boolean in a numeric section, a number that is not
    finite, an empty list, a number out of its unit's range (``RANGES``), a joint range whose low end is not below
    its high end. Returns the numbers, or None for text in ``visual``. Raises ValueError naming the key."""
    _check_key(key)
    section, last = key.split(".", 1)[0], key.rsplit(".", 1)[-1]
    if isinstance(value, str) and section not in NUMERIC_SECTIONS:
        return None
    try:
        if isinstance(value, (tuple, list)):
            if not value:
                raise ValueError("a list needs at least one number")
            nums = tuple(_number(x) for x in value)
        else:
            nums = (_number(value),)
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from None
    if last in RANGES:
        ok, what = RANGES[last]
        if not all(ok(x) for x in nums):
            raise ValueError(f"{key}: every number must be {what}, got {value!r}")
    if last == "range_rad" and not (len(nums) == 2 and nums[0] < nums[1]):
        raise ValueError(f"{key}: a joint range is (low, high) with low below high, got {value!r}")
    return nums


class SceneValue(BaseModel):
    """A value and its source. A list value may also say where each element came from (``elements``, one source per
    element): then ``source`` is the weakest of them (the first of the lowest rank), so everything that reads ranks
    reads the weakest element, never a stronger neighbour's. Without ``elements`` every element has ``source``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    value: Value
    source: Source
    elements: tuple[Source, ...] | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _ok(cls, v: Any) -> Any:
        return _finite(v)

    @model_validator(mode="after")
    def _weakest(self) -> "SceneValue":
        if self.elements is not None:
            if not isinstance(self.value, tuple) or len(self.elements) != len(self.value):
                raise ValueError("elements needs one source per element of a list value")
            if self.source != min(self.elements, key=lambda e: e.rank):
                raise ValueError("a value's source must be the weakest of its elements' sources")
        return self

    def element_source(self, i: int) -> Source:
        return self.elements[i] if self.elements is not None else self.source

    def dump(self) -> dict[str, Any]:
        """Plain form for files and the digest: ``elements`` only when there are some, so a scene without them keeps
        the digest it always had."""
        d = self.model_dump(mode="json", exclude_none=True)
        return d


def _check_key(key: Any) -> str:
    parts = key.split(".") if isinstance(key, str) else []
    if len(parts) < 2 or any(not p for p in parts) or parts[0] not in SECTIONS:
        raise SceneError(f"scene key {key!r}: use section.name with a section in {', '.join(SECTIONS)}")
    return key


class Scene(BaseModel):
    """The values of one twin, each with its source."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    twin_of: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    values: Mapping[str, SceneValue] = Field(default_factory=dict)

    @field_validator("values")
    @classmethod
    def _keys(cls, v: Mapping[str, SceneValue]) -> Mapping[str, SceneValue]:
        for k, sv in v.items():
            check_value(k, sv.value)
        return dict(sorted(v.items()))

    @model_validator(mode="after")
    def _shapes(self) -> "Scene":
        """A key in the station's pinned manifest has the pinned shape: a scalar stays a scalar, a 3-vector keeps
        three numbers. Cutting ``geometry.table.pos_m`` to one number is not a twin of the table."""
        shapes = base_shapes(self.twin_of)
        for k, sv in self.values.items():
            if k in shapes and _shape(sv.value) != shapes[k]:
                raise SceneError(f"scene value {k!r}: expected {_shape_text(shapes[k])}, got {_shape_text(_shape(sv.value))}")
        return self

    # ---------------------------------------------------------------- building

    @classmethod
    def build(cls, twin_of: str, raw: Mapping[str, Any]) -> "Scene":
        """From plain mappings (``{key: {"value": .., "source": {"tag": .., "ref": ..}}}``). A value with no source,
        or a bare number, is refused and the message names the key."""
        values: dict[str, SceneValue] = {}
        for key, item in raw.items():
            _check_key(key)
            if not isinstance(item, Mapping) or "value" not in item:
                raise SceneError(f"scene value {key!r} needs a value and a source, got {item!r}")
            if not item.get("source"):
                raise SceneError(f"scene value {key!r} has no source; give a tag ({', '.join(SOURCE_TAGS)}) and a ref")
            try:
                values[key] = SceneValue.model_validate(item)
                check_value(key, values[key].value)
            except ValidationError as e:
                raise SceneError(f"scene value {key!r}: {e.errors()[0]['msg']}") from None
            except ValueError as e:
                raise SceneError(f"scene value {e}") from None
        try:
            return cls(twin_of=twin_of, values=values)
        except ValidationError as e:
            raise SceneError(str(e.errors()[0]["msg"])) from None

    def with_value(self, key: str, value: Any, tag: str, ref: str | None = None) -> "Scene":
        """A new scene with ``key`` set. The source is required here too: no ref, no change."""
        if not ref:
            raise SceneError(f"scene value {key!r} has no source ref")
        raw = {k: v.dump() for k, v in self.values.items()}
        raw[key] = {"value": value, "source": {"tag": tag, "ref": ref}}
        return Scene.build(self.twin_of, raw)

    def with_element(self, key: str, index: int, number: Any, tag: str, ref: str | None = None) -> "Scene":
        """A new scene with element ``index`` of the list value at ``key`` set, and only that element's source changed.
        The value's own source becomes the weakest of its elements', so setting one element can never raise the rank of
        its neighbours."""
        if not ref:
            raise SceneError(f"scene value {key!r} has no source ref")
        cur = self.values.get(key)
        if cur is None or not isinstance(cur.value, tuple):
            raise SceneError(f"scene value {key!r} is not a list")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(cur.value):
            raise SceneError(f"scene value {key!r} has no element {index!r}")
        if tag not in SOURCE_TAGS:
            raise SceneError(f"unknown source tag {tag!r}; tags: {', '.join(SOURCE_TAGS)}")
        elems = [cur.element_source(i) for i in range(len(cur.value))]
        elems[index] = Source(tag=tag, ref=ref)
        vals = list(cur.value)
        vals[index] = number
        raw = {k: v.dump() for k, v in self.values.items()}
        raw[key] = {"value": vals, "source": min(elems, key=lambda e: e.rank).model_dump(),
                    "elements": [e.model_dump() for e in elems]}
        return Scene.build(self.twin_of, raw)

    # ---------------------------------------------------------------- reading

    def get(self, key: str) -> Any:
        try:
            return self.values[key].value
        except KeyError:
            raise SceneError(f"scene has no value {key!r}") from None

    def section(self, name: str) -> dict[str, SceneValue]:
        return {k: v for k, v in self.values.items() if k.split(".", 1)[0] == name}

    def min_rank(self, section: str) -> int | None:
        """The weakest evidence rank in a section, or None when the section is empty."""
        ranks = [v.source.rank for v in self.section(section).values()]
        return min(ranks) if ranks else None

    def digest(self) -> str:
        """sha256 over the scene's content as canonical JSON: any changed value or source changes it."""
        body = {"twin_of": self.twin_of, "values": {k: v.dump() for k, v in self.values.items()}}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # ---------------------------------------------------------------- files

    def to_yaml(self) -> str:
        body = {"twin_of": self.twin_of,
                "values": {k: {"value": list(v.value) if isinstance(v.value, tuple) else v.value,
                               "source": {"tag": v.source.tag, "ref": v.source.ref},
                               **({"elements": [{"tag": e.tag, "ref": e.ref} for e in v.elements]} if v.elements else {})}
                           for k, v in self.values.items()}}
        return yaml.safe_dump(body, sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str, source: str = "scene.yaml") -> "Scene":
        try:
            data = yamlfile.load(text)
        except yaml.YAMLError as e:
            raise SceneError(f"{source} is not valid YAML: {e}") from None
        if not isinstance(data, dict) or not isinstance(data.get("values"), dict) or not data.get("twin_of"):
            raise SceneError("scene.yaml needs twin_of and values")
        if set(data) - {"twin_of", "values"}:
            raise SceneError(f"scene.yaml has unknown keys {sorted(set(data) - {'twin_of', 'values'})}")
        return cls.build(str(data["twin_of"]), data["values"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Scene":
        try:
            return cls.from_yaml(Path(path).read_text(encoding="utf-8"), str(path))
        except OSError as e:
            raise SceneError(f"cannot read {path}: {e}") from None


#: ``replace_scene`` with this as ``expected``: the scene file must not exist yet
ABSENT = "absent"
#: ``replace_scene`` with this as ``expected``: replace whatever is there (``twin build --force``)
ANY = "any"


@contextlib.contextmanager
def scene_lock(scene_path: Path) -> Iterator[None]:
    """The twin's one writer lock (``.scene.lock`` beside the scene). Every writer of a twin's scene holds it from its
    digest check to its last write, so a check and the write it allows cannot be split by another writer."""
    scene_path = Path(scene_path)
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scene_path.parent / ".scene.lock", "a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        yield


def check_scene(scene_path: Path, expected: str) -> None:
    """Under ``scene_lock``: refuse unless the scene on disk is the one the caller read (its digest), or absent, or
    ``ANY``. A scene that cannot be read is refused too: nothing is written over what cannot be checked."""
    scene_path = Path(scene_path)
    if expected == ANY:
        return
    if expected == ABSENT:
        if scene_path.exists():
            raise SceneError(f"{scene_path} exists")
        return
    now = Scene.load(scene_path).digest()
    if now != expected:
        raise SceneError(f"the twin's scene changed since it was read (it was {expected[:12]}, it is {now[:12]}); "
                         "run it again")


def write_whole(path: Path, data: bytes) -> None:
    """``data`` at ``path`` whole or not at all: a temp file beside it, then one rename."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def replace_scene(scene_path: Path, expected: str, scene: Scene) -> None:
    """Write ``scene`` whole, under ``scene_lock``, only while ``check_scene(expected)`` holds."""
    with scene_lock(scene_path):
        check_scene(scene_path, expected)
        write_whole(scene_path, scene.to_yaml().encode("utf-8"))


def scene_from_sim6() -> Scene:
    """The L1 scene of sim6, read from its pinned MJCF: geometry and cameras tagged ``asset``, physics tagged ``default``."""
    from rplat.adapters.robot._sim6_scene import raw_scene_values

    return Scene.build("sim6", raw_scene_values())


def camera_poses(scene: Scene) -> dict[str, tuple[Any, Any, float]]:
    """The twin's calibrated cameras in the station frame, read from ``scene`` alone: ``name -> (centre (3,),
    rotation (3, 3) with the camera's axes as columns, fovy degrees)``, posed by the station's pinned model with the
    arm at its home pose. A station with no camera model, or a scene that cannot place a camera, is refused
    (``SceneError``)."""
    if scene.twin_of != "sim6":
        raise SceneError(f"no camera model for station {scene.twin_of!r}: its cameras cannot be placed from the scene")
    from rplat.adapters.robot._sim6_scene import camera_poses as sim6_camera_poses

    try:
        return sim6_camera_poses({k: v.value for k, v in scene.values.items()})
    except (ValueError, KeyError) as e:
        raise SceneError(f"the scene's cameras cannot be placed: {e}") from None


def _shape(value: Any) -> int:
    """0 for a scalar, else the list length."""
    return len(value) if isinstance(value, (tuple, list)) else 0


def _shape_text(shape: int) -> str:
    return "a single number" if shape == 0 else f"a list of {shape} numbers"


def _manifest() -> dict[str, dict[str, int]]:
    return json.loads(Path(__file__).with_name("base_keys.json").read_text(encoding="utf-8"))


def base_shapes(twin_of: str) -> dict[str, int]:
    """key -> shape (0 for a scalar, n for a list of n numbers) pinned in ``base_keys.json`` for this station, or {}
    for a station with no manifest (``base_keys`` refuses those)."""
    return dict(_manifest().get(twin_of, {}))


def base_keys(twin_of: str) -> frozenset[str]:
    """The keys every twin of this station must hold, pinned in ``base_keys.json`` with their shapes (a test checks
    it against the station's own scene). A scene missing any of them is not a twin of that station at any level."""
    try:
        return frozenset(_manifest()[twin_of])
    except KeyError:
        raise SceneError(f"no pinned key manifest for {twin_of!r}") from None
