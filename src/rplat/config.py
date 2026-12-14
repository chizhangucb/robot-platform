"""Platform configuration: which adapter fills each slot, and where data lives.

Defaults are fully local and offline: meta ``sqlite``, blob ``local``, no other slot chosen. Override with
``rplat.yaml`` in the working directory or ``RPLAT_<SLOT>`` env vars (e.g. ``RPLAT_META=postgres``).

Fails closed: an unknown key in ``rplat.yaml``, an unknown slot, or an adapter name that is not registered is
refused, never silently replaced. A fake adapter (tests only) is refused unless ``allow_fakes`` is set
(``allow_fakes: true`` in ``rplat.yaml`` or ``RPLAT_ALLOW_FAKES=1``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CHOOSABLE = ("meta", "blob", "metrics", "trainer", "planner")  # slots the platform builds from config today
REQUIRED = ("meta", "blob")
YAML_KEYS = frozenset({"home", "allow_fakes", "sync", *CHOOSABLE})


class ConfigError(ValueError):
    """A configuration that names something that does not exist or is not allowed."""


@dataclass
class SlotChoice:
    adapter: str
    config: dict[str, Any] = field(default_factory=dict)


def _truthy(v: str | None) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    home: Path = field(default_factory=lambda: Path(os.environ.get("RPLAT_HOME", Path.home() / ".rplat")))
    meta: SlotChoice | None = field(default_factory=lambda: SlotChoice("sqlite"))
    blob: SlotChoice | None = field(default_factory=lambda: SlotChoice("local"))
    metrics: SlotChoice | None = None
    trainer: SlotChoice | None = None
    planner: SlotChoice | None = None
    sync: SlotChoice | None = None   # optional remote blob/meta to mirror into (offline-first)
    allow_fakes: bool = field(default_factory=lambda: _truthy(os.environ.get("RPLAT_ALLOW_FAKES")))

    def resolve(self, choice: SlotChoice, slot: str) -> SlotChoice:
        cfg = dict(choice.config)
        if slot in ("meta", "metrics") and choice.adapter == "sqlite":
            cfg.setdefault("path", str(self.home / f"{slot}.db"))
        if slot == "blob" and choice.adapter == "local":
            cfg.setdefault("root", str(self.home / "blobs"))
        return SlotChoice(choice.adapter, cfg)

    def choices(self) -> dict[str, str | None]:
        """The adapter name configured for each choosable slot, None when none is."""
        return {s: (c.adapter if (c := getattr(self, s)) else None) for s in CHOOSABLE}

    def check(self, slot: str) -> type | None:
        """The adapter class configured for ``slot``, after refusing an unknown name or an unallowed fake."""
        from rplat import slots
        from rplat.slots.base import is_fake

        if slot not in CHOOSABLE:
            raise KeyError(f"{slot!r} is not chosen by config; choosable: {CHOOSABLE}")
        choice = getattr(self, slot)
        if choice is None:
            if slot in REQUIRED:
                raise ConfigError(f"{slot}: no adapter configured; the platform needs one")
            return None
        found = slots.adapters(slot)
        if choice.adapter not in found:
            raise ConfigError(f"{slot}: no adapter {choice.adapter!r}; known: {sorted(found)}")
        cls = found[choice.adapter]
        if is_fake(cls) and not self.allow_fakes:
            raise ConfigError(f"{slot}: {choice.adapter!r} is a fake (tests only); set allow_fakes to use it")
        return cls

    def problems(self) -> dict[str, str]:
        """Slot -> why its choice is refused, for every choosable slot."""
        out = {}
        for s in CHOOSABLE:
            try:
                self.check(s)
            except ConfigError as e:
                out[s] = str(e)
        return out

    @classmethod
    def load(cls, path: str | Path | None = None, create_home: bool = True) -> "Config":
        c = cls()
        p = Path(path) if path else Path("rplat.yaml")
        if p.exists():
            d = yaml.safe_load(p.read_text()) or {}
            unknown = set(d) - YAML_KEYS
            if unknown:
                raise ConfigError(f"{p}: unknown keys {sorted(unknown)}; known: {sorted(YAML_KEYS)}")
            if "home" in d:
                c.home = Path(d["home"]).expanduser()
            if "allow_fakes" in d:
                if not isinstance(d["allow_fakes"], bool):
                    raise ConfigError(f"{p}: allow_fakes must be true or false, got {d['allow_fakes']!r}")
                c.allow_fakes = d["allow_fakes"]
            for slot in (*CHOOSABLE, "sync"):
                if slot in d:
                    v = d[slot]
                    if v and not (isinstance(v, dict) and isinstance(v.get("adapter"), str)
                                  and set(v) <= {"adapter", "config"}):
                        raise ConfigError(f"{p}: {slot} must be {{adapter: <name>, config: {{...}}}}, got {v!r}")
                    setattr(c, slot, SlotChoice(v["adapter"], v.get("config") or {}) if v else None)
        for slot in CHOOSABLE:
            env = os.environ.get(f"RPLAT_{slot.upper()}")
            if env:
                cur = getattr(c, slot)
                setattr(c, slot, SlotChoice(env, cur.config if cur is not None and cur.adapter == env else {}))
        if create_home:
            c.home.mkdir(parents=True, exist_ok=True)
        return c
