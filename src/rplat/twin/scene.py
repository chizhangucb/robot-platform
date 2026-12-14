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

    twin_of: sim6
    values:
      geometry.ball.radius_m: {value: 0.02, source: {tag: asset, ref: "sim6_cell.xml"}}
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

__all__ = ["SOURCE_TAGS", "SECTIONS", "Scene", "SceneError", "SceneValue", "Source", "scene_from_sim6", "base_keys"]

#: tag -> rank. The rank is the fidelity level (1 to 3) the evidence can support.
SOURCE_TAGS: dict[str, int] = {"default": 1, "asset": 1, "datasheet": 1, "measured": 2, "scan": 2, "calibration": 2,
                               "identified": 3, "capture": 3}
SECTIONS = ("geometry", "physics", "cameras", "visual")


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


def _finite(v: Any) -> Any:
    items = v if isinstance(v, (tuple, list)) else [v]
    for x in items:
        if isinstance(x, float) and not math.isfinite(x):
            raise ValueError("a scene value must be finite")
    return v


class SceneValue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    value: Value
    source: Source

    @field_validator("value")
    @classmethod
    def _ok(cls, v: Any) -> Any:
        return _finite(v)


def _check_key(key: str) -> str:
    parts = key.split(".")
    if len(parts) < 2 or any(not p for p in parts) or parts[0] not in SECTIONS:
        raise SceneError(f"scene key {key!r}: use section.name with a section in {', '.join(SECTIONS)}")
    return key


class Scene(BaseModel):
    """The values of one twin, each with its source."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    twin_of: Annotated[str, StringConstraints(min_length=1)]
    values: Mapping[str, SceneValue] = Field(default_factory=dict)

    @field_validator("values")
    @classmethod
    def _keys(cls, v: Mapping[str, SceneValue]) -> Mapping[str, SceneValue]:
        for k in v:
            _check_key(k)
        return dict(sorted(v.items()))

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
            except ValidationError as e:
                raise SceneError(f"scene value {key!r}: {e.errors()[0]['msg']}") from None
        try:
            return cls(twin_of=twin_of, values=values)
        except ValidationError as e:
            raise SceneError(str(e.errors()[0]["msg"])) from None

    def with_value(self, key: str, value: Any, tag: str, ref: str | None = None) -> "Scene":
        """A new scene with ``key`` set. The source is required here too: no ref, no change."""
        if not ref:
            raise SceneError(f"scene value {key!r} has no source ref")
        raw = {k: v.model_dump(mode="json") for k, v in self.values.items()}
        raw[key] = {"value": value, "source": {"tag": tag, "ref": ref}}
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
        body = {"twin_of": self.twin_of, "values": {k: v.model_dump(mode="json") for k, v in self.values.items()}}
        return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    # ---------------------------------------------------------------- files

    def to_yaml(self) -> str:
        body = {"twin_of": self.twin_of,
                "values": {k: {"value": list(v.value) if isinstance(v.value, tuple) else v.value,
                               "source": {"tag": v.source.tag, "ref": v.source.ref}} for k, v in self.values.items()}}
        return yaml.safe_dump(body, sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> "Scene":
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise SceneError(f"scene.yaml is not valid YAML: {e}") from None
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
            return cls.from_yaml(Path(path).read_text(encoding="utf-8"))
        except OSError as e:
            raise SceneError(f"cannot read {path}: {e}") from None


def scene_from_sim6() -> Scene:
    """The L1 scene of sim6, read from its pinned MJCF: geometry and cameras tagged ``asset``, physics tagged ``default``."""
    from rplat.adapters.robot._sim6_scene import raw_scene_values

    return Scene.build("sim6", raw_scene_values())


def base_keys(twin_of: str) -> frozenset[str]:
    """The keys every twin of this station must hold, pinned in ``base_keys.json`` (a test checks it against the
    station's own scene). A scene missing any of them is not a twin of that station at any level."""
    path = Path(__file__).with_name("base_keys.json")
    try:
        return frozenset(json.loads(path.read_text(encoding="utf-8"))[twin_of])
    except KeyError:
        raise SceneError(f"no pinned key manifest for {twin_of!r}") from None
