"""Measured values: how a person's measurements of the real station get into a twin's scene.

A twin reaches L2 only when every scene value has evidence of rank 2 or better, and nothing but a measurement (or a
scan or a calibration file) is that. ``measure`` writes such values through the scene's own API: each gets a source
tag and a ref naming the measurement (a file, a ruler session, a log id), and every number goes through the one shared
check (``rplat.twin._num``, by way of ``check_value``) and the station's pinned key shapes.

A key is a scene key (``geometry.table.pos_m``) or one element of a list value (``physics.ball.friction[0]``); an
element keeps its own source, and the value's source stays the weakest of its elements. Fail closed:

* a key the scene does not hold is refused (a typo would otherwise add a value nothing reads);
* a value that is not a finite number or a list of them, a bool, text, or out of its unit's range is refused;
* a value (or element) fitted by system ID is refused: measuring over it would silently throw the fit away;
* the whole batch is applied or none of it is.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from rplat.twin.scene import SOURCE_TAGS, Scene, SceneError

__all__ = ["MeasureError", "MEASURE_TAGS", "measure"]

#: tags a person's evidence about the real station may carry (rank 2)
MEASURE_TAGS = tuple(t for t, rank in SOURCE_TAGS.items() if rank == 2)
_KEY = re.compile(r"^(?P<key>[^\[\]]+)(?:\[(?P<i>\d+)\])?$")


class MeasureError(ValueError):
    """Measurements that cannot go into the scene."""


def measure(scene: Scene, values: Mapping[str, Any], ref: str, tag: str = "measured") -> Scene:
    """A new scene with ``values`` (key or ``key[i]`` -> number or list) written with source ``tag`` and ``ref``."""
    if tag not in MEASURE_TAGS:
        raise MeasureError(f"a measurement is tagged one of {', '.join(MEASURE_TAGS)}, got {tag!r}")
    if not isinstance(ref, str) or not ref.strip():
        raise MeasureError("a measurement needs a ref naming where it came from")
    if not isinstance(values, Mapping) or not values:
        raise MeasureError("give at least one measured value (key -> number)")
    parsed: list[tuple[str, int | None, Any]] = []
    for name, v in values.items():
        m = _KEY.match(name) if isinstance(name, str) else None
        if m is None:
            raise MeasureError(f"measurement key {name!r}: use a scene key, or key[i] for one element of a list")
        key, idx = m["key"], None if m["i"] is None else int(m["i"])
        if key not in scene.values:
            raise MeasureError(f"the scene has no value {key!r}")
        if any(k == key and (i is None or idx is None or i == idx) for k, i, _ in parsed):
            raise MeasureError(f"{name} is measured twice (as a whole and by element, or listed again)")
        cur = scene.values[key]
        if idx is None:
            if any(cur.element_source(i).rank >= 3 for i in range(len(cur.value) if isinstance(cur.value, tuple) else 1)):
                raise MeasureError(f"{key} was identified by system ID; measuring over it would discard the fit")
        else:
            if not isinstance(cur.value, tuple) or idx >= len(cur.value):
                raise MeasureError(f"{key} has no element {idx}")
            if cur.element_source(idx).rank >= 3:
                raise MeasureError(f"{name} was identified by system ID; measuring over it would discard the fit")
        parsed.append((key, idx, v))
    out = scene
    try:
        for key, idx, v in parsed:
            out = out.with_value(key, v, tag, ref) if idx is None else out.with_element(key, idx, v, tag, ref)
    except SceneError as e:
        raise MeasureError(str(e)) from None
    return out
