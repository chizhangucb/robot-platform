"""Recipes as config: a YAML file names its rung and its training settings; storing it makes a versioned ``Recipe``.

Data shape (a recipe file)::

    key: bc-sim6              # stable across versions
    rung: 1                   # a built rung, by number or name (rplat.improve.ladder)
    name: bc sim6 ball into tray
    trainer: bc
    policy: bc_mlp
    compute: local
    max_seconds: 120
    execution: {horizon: 10, steps_per_call: 5}
    train: {seed: 0, steps: 3000, batch_size: 256, lr: 0.001, hidden: [128, 128]}

Everything but ``key`` and ``rung`` is A10's training recipe (``TrainRecipe``), checked by it: every key stated,
nothing left to a default. The rung checks the recipe fits it. Unknown keys are refused.

Stored (``store_recipe``): a write-once ``Recipe`` record per version, id derived from workspace, key and version, so
two processes storing the same file make the same record. The same settings as the newest version reuse it; changed
settings make the next version, naming the one it replaced. The store refuses two different records at one key and
version, so two racing writers of different settings cannot both become version n (one is refused and reads again).
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rplat import yamlfile
from rplat.improve.ladder import Rung, UnknownRung, rung

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
_TRIES = 8


class RecipeRefused(ValueError):
    pass


@dataclass(frozen=True)
class RecipeConfig:
    key: str
    rung: Rung
    train: Any  # rplat.improve.checkpoint.TrainRecipe

    @classmethod
    def from_dict(cls, d: Any) -> "RecipeConfig":
        from rplat.improve.checkpoint import TrainRecipe

        if not isinstance(d, Mapping):
            raise RecipeRefused("a recipe is a mapping")
        missing = [k for k in ("key", "rung") if k not in d]
        if missing:
            raise RecipeRefused(f"recipe needs {missing}: which recipe family it is and which rung it is on")
        key = d["key"]
        if not isinstance(key, str) or not KEY_RE.match(key):
            raise RecipeRefused(f"recipe key {key!r} must be lowercase letters, digits, '.', '_' or '-'")
        try:
            r = rung(d["rung"])
        except UnknownRung as e:
            raise RecipeRefused(str(e)) from None
        rest = {k: v for k, v in d.items() if k not in ("key", "rung")}
        try:
            tr = TrainRecipe.from_dict(rest)
        except ValueError as e:
            raise RecipeRefused(str(e)) from None
        problems = r.recipe_problems(tr.to_dict())
        if problems:
            raise RecipeRefused("; ".join(problems))
        return cls(key, r, tr)

    @classmethod
    def load(cls, path: str | Path) -> "RecipeConfig":
        try:
            d = yamlfile.load(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, yaml.YAMLError) as e:
            raise RecipeRefused(f"{path}: cannot read the recipe: {' '.join(str(e).split())}") from None
        try:
            return cls.from_dict(d)
        except RecipeRefused as e:
            raise RecipeRefused(f"{path}: {e}") from None

    def config(self) -> dict[str, Any]:
        return self.train.to_dict()

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "rung": self.rung.number, **self.config()}


def recipe_id(workspace_id: str, key: str, version: int) -> str:
    from rplat.schema import derived_id

    return derived_id("rcp", workspace_id, key, str(version))


def versions(meta: Any, workspace_id: str, key: str) -> list[Any]:
    """Every stored version of ``key`` in the workspace, oldest first."""
    from rplat.schema import Recipe

    return sorted((r for r in meta.find(Recipe, key=key) if r.workspace_id == workspace_id), key=lambda r: r.version)


def store_recipe(meta: Any, workspace_id: str, cfg: RecipeConfig) -> tuple[Any, bool]:
    """``(record, made)``: the newest version if its settings, rung and name are these, else a new version."""
    from rplat.schema import Recipe

    for _ in range(_TRIES):
        have = versions(meta, workspace_id, cfg.key)
        newest = have[-1] if have else None
        if newest is not None and _same(newest, cfg):
            return newest, False
        v = 1 if newest is None else newest.version + 1
        rec = Recipe(id=recipe_id(workspace_id, cfg.key, v), workspace_id=workspace_id, key=cfg.key, version=v,
                     previous_id=None if newest is None else newest.id, name=cfg.train.name, rung=cfg.rung.name,
                     trainer=cfg.train.trainer, config=cfg.config())
        try:
            return meta.put(rec), True
        except ValueError:
            stored = meta.try_get(Recipe, rec.id)
            if stored is not None and _same(stored, cfg):
                return stored, False
            continue  # another writer took version v with other settings: read again
    raise RecipeRefused(f"recipe {cfg.key}: could not store a version after {_TRIES} tries")


def _same(rec: Any, cfg: RecipeConfig) -> bool:
    return (dict(_thaw(rec.config)) == cfg.config() and rec.rung == cfg.rung.name and rec.name == cfg.train.name
            and rec.trainer == cfg.train.trainer)


def _thaw(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _thaw(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_thaw(x) for x in v]
    return v


def config_of(rec: Any) -> RecipeConfig:
    """The ``RecipeConfig`` a stored ``Recipe`` holds, checked again as a file would be (a record that no longer
    passes A10's recipe check or its rung's bounds is refused)."""
    return RecipeConfig.from_dict({"key": rec.key, "rung": rec.rung, **_thaw(rec.config)})
