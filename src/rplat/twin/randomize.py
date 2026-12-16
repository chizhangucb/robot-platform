"""Domain randomization as config: which physics values vary, over what range, from which seed.

A config is validated where it is built or loaded, not where it is used. Each range names a scene key, optionally
which element of a list value, and either an absolute interval (``low`` to ``high``) or a scale around the scene's
own value (``mode: scale``, ``low`` 0.8 and ``high`` 1.2 means 80 to 120 percent of it). Every number goes through
the shared check (``rplat.twin._num``): NaN, inf, bool and text are refused, and so is a range that is empty, a
bound the scene would refuse at that key (a negative mass), or a key outside ``physics`` and ``cameras``: geometry is
measured, and randomizing it would say the twin does not know where things are. A scale range on a value that is 0
in the scene is refused by name (``check``): any scale of 0 is 0, so it would vary nothing; give it an absolute range.

Samples are a pure function of the config and the scene: the same seed gives the same samples, and sample ``i``
does not depend on how many others were asked for (each is drawn from its own stream, ``[seed, i]``). A sample is a
mapping from key to value; every value is checked against the scene's rules before it is returned. A sample is not
evidence and is never written into a scene's evidence: it is the input to a simulator run, nothing else.

    seed: 7
    ranges:
      - {key: physics.ball.mass_kg, low: 0.8, high: 1.2, mode: scale}
      - {key: physics.ball.friction, index: 2, low: 0.01, high: 0.03}
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from rplat import yamlfile
from rplat.twin._num import finite, is_whole, whole
from rplat.twin.scene import Scene, check_value

__all__ = ["RandomizationError", "Range", "Randomization", "MODES", "SECTIONS", "MAX_SAMPLES"]

MODES = ("absolute", "scale")
SECTIONS = ("physics", "cameras")
MAX_SAMPLES = 100_000


class RandomizationError(ValueError):
    """A randomization config or request that cannot be used."""


def _num(x: Any, what: str) -> float:
    f = finite(x)
    if f is None:
        raise RandomizationError(f"{what} must be a finite number (an int or a float), got {x!r:.60}")
    return f


@dataclass(frozen=True)
class Range:
    key: str
    low: float
    high: float
    mode: str = "absolute"
    index: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or self.key.split(".", 1)[0] not in SECTIONS or "." not in self.key:
            raise RandomizationError(f"randomize {self.key!r}: only {', '.join(SECTIONS)} values may vary")
        if self.mode not in MODES:
            raise RandomizationError(f"{self.key}: mode must be one of {', '.join(MODES)}, got {self.mode!r}")
        lo, hi = _num(self.low, f"{self.key} low"), _num(self.high, f"{self.key} high")
        if not lo < hi:
            raise RandomizationError(f"{self.key}: low must be below high, got {self.low!r} and {self.high!r}")
        if self.mode == "scale" and lo <= 0:
            raise RandomizationError(f"{self.key}: a scale must be above 0, got low {self.low!r}")
        if self.index is not None and (not is_whole(self.index) or int(self.index) < 0):
            raise RandomizationError(f"{self.key}: index must be a whole number of 0 or more, got {self.index!r}")
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)
        if self.index is not None:
            object.__setattr__(self, "index", int(self.index))
        if self.mode == "absolute":
            for edge in (lo, hi):
                try:
                    check_value(self.key, edge if self.index is None else [edge])
                except ValueError as e:
                    raise RandomizationError(f"bound {e}") from None

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"key": self.key, "low": self.low, "high": self.high, "mode": self.mode}
        if self.index is not None:
            d["index"] = self.index
        return d


@dataclass(frozen=True)
class Randomization:
    seed: int
    ranges: tuple[Range, ...]

    def __post_init__(self) -> None:
        sd = whole(self.seed)
        if sd is None or sd < 0:
            raise RandomizationError(f"seed must be a whole number of 0 or more, got {self.seed!r}")
        object.__setattr__(self, "seed", sd)
        rs = tuple(self.ranges)
        if not rs or not all(isinstance(r, Range) for r in rs):
            raise RandomizationError("a randomization needs at least one range")
        names = [(r.key, r.index) for r in rs]
        if len(set(names)) != len(names):
            raise RandomizationError("a value is given two ranges")
        object.__setattr__(self, "ranges", tuple(sorted(rs, key=lambda r: (r.key, -1 if r.index is None else r.index))))

    # ------------------------------------------------------------ building and files

    @classmethod
    def build(cls, raw: Mapping[str, Any]) -> "Randomization":
        if not isinstance(raw, Mapping) or set(raw) != {"seed", "ranges"}:
            raise RandomizationError("a randomization config holds exactly seed and ranges")
        if not isinstance(raw["ranges"], Sequence) or isinstance(raw["ranges"], (str, bytes)):
            raise RandomizationError("ranges is a list")
        rs = []
        for item in raw["ranges"]:
            if not isinstance(item, Mapping) or not {"key", "low", "high"} <= set(item) or set(item) - {"key", "low", "high", "mode", "index"}:
                raise RandomizationError(f"a range holds key, low, high and optionally mode and index, got {item!r:.80}")
            rs.append(Range(**dict(item)))
        return cls(raw["seed"], tuple(rs))

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "ranges": [r.as_dict() for r in self.ranges]}

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str, source: str = "randomization config") -> "Randomization":
        try:
            data = yamlfile.load(text)
        except yaml.YAMLError as e:
            raise RandomizationError(f"{source} is not valid YAML: {e}") from None
        return cls.build(data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_yaml(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Randomization":
        try:
            return cls.from_yaml(Path(path).read_text(encoding="utf-8"), str(path))
        except OSError as e:
            raise RandomizationError(f"cannot read {path}: {e}") from None

    # ------------------------------------------------------------ sampling

    def check(self, scene: Scene) -> None:
        """Every range names a value the scene holds, of a shape that fits, and every value it could draw is one the
        scene accepts (a scale that would take a friction below 0 is caught here, not at sample 4000)."""
        for r in self.ranges:
            if r.key not in scene.values:
                raise RandomizationError(f"the scene has no {r.key}")
            base = scene.get(r.key)
            if r.index is None and isinstance(base, tuple):
                raise RandomizationError(f"{r.key} holds a list: give the index of the element to vary")
            if r.index is not None and (not isinstance(base, tuple) or r.index >= len(base)):
                raise RandomizationError(f"{r.key} has no element {r.index}")
            for edge in (r.low, r.high):
                try:
                    self._draw(r, base, base, edge)
                except RandomizationError:
                    raise
                except ValueError as e:
                    raise RandomizationError(f"range for {r.key} would draw a value the scene refuses: {e}") from None

    @staticmethod
    def _draw(r: Range, own: Any, current: Any, draw: float) -> Any:
        """``current`` with this range's number set from ``draw``: the draw itself (absolute) or the draw times the
        scene's own number (scale), checked by the scene's rule for the key. ``current`` carries earlier draws of
        other elements of the same list; a scale still reads the scene's own element."""
        elem = own[r.index] if r.index is not None else own
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise RandomizationError(f"{r.key} is not a number")
        if r.mode == "scale" and elem == 0:  # any scale of 0 is 0: the range would vary nothing and say it did
            name = r.key if r.index is None else f"{r.key}[{r.index}]"
            raise RandomizationError(f"{name} is 0 in the scene, and a scale of 0 is always 0, so mode scale would never "
                                     f"vary it; give an absolute range (mode absolute, low and high in its own units)")
        x = float(draw) * float(elem) if r.mode == "scale" else float(draw)
        if not math.isfinite(x):
            raise RandomizationError(f"range for {r.key} draws a value that is not finite")
        if r.index is None:
            out: Any = x
        else:
            lst = list(current)
            lst[r.index] = x
            out = tuple(lst)
        check_value(r.key, out)
        return out

    def sample(self, scene: Scene, i: int) -> dict[str, Any]:
        """Sample ``i`` (0 or more): key -> value. Same seed, same scene, same ``i``: the same sample."""
        k = whole(i)
        if k is None or k < 0:
            raise RandomizationError(f"sample number must be a whole number of 0 or more, got {i!r}")
        self.check(scene)
        rng = np.random.default_rng([self.seed, k])
        out: dict[str, Any] = {}
        for r in self.ranges:  # sorted: the draw order never depends on how the config was written
            out[r.key] = self._draw(r, scene.get(r.key), out.get(r.key, scene.get(r.key)), float(rng.uniform(r.low, r.high)))
        return out

    def samples(self, scene: Scene, n: int) -> list[dict[str, Any]]:
        k = whole(n)
        if k is None or not 1 <= k <= MAX_SAMPLES:
            raise RandomizationError(f"n must be a whole number from 1 to {MAX_SAMPLES}, got {n!r}")
        return [self.sample(scene, i) for i in range(k)]

    def digest_text(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)
