"""Platform configuration: which adapter fills each slot, and where data lives.

Defaults are fully local and offline. Override with ``rplat.yaml`` in the working
directory or ``RPLAT_*`` env vars (e.g. ``RPLAT_META=postgres``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class SlotChoice:
    adapter: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    home: Path = Path(os.environ.get("RPLAT_HOME", Path.home() / ".rplat"))
    meta: SlotChoice = field(default_factory=lambda: SlotChoice("sqlite"))
    blob: SlotChoice = field(default_factory=lambda: SlotChoice("local"))
    metrics: SlotChoice = field(default_factory=lambda: SlotChoice("sqlite"))
    trainer: SlotChoice = field(default_factory=lambda: SlotChoice("local"))
    planner: SlotChoice = field(default_factory=lambda: SlotChoice("rule"))
    sync: SlotChoice | None = None   # optional remote blob/meta to mirror into (offline-first)

    def resolve(self, choice: SlotChoice, slot: str) -> SlotChoice:
        cfg = dict(choice.config)
        if slot in ("meta", "metrics") and choice.adapter == "sqlite":
            cfg.setdefault("path", str(self.home / f"{slot}.db"))
        if slot == "blob" and choice.adapter == "local":
            cfg.setdefault("root", str(self.home / "blobs"))
        return SlotChoice(choice.adapter, cfg)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        c = cls()
        p = Path(path) if path else Path("rplat.yaml")
        if p.exists():
            d = yaml.safe_load(p.read_text()) or {}
            if "home" in d:
                c.home = Path(d["home"]).expanduser()
            for slot in ("meta", "blob", "metrics", "trainer", "planner", "sync"):
                if slot in d and d[slot]:
                    v = d[slot]
                    setattr(c, slot, SlotChoice(v["adapter"], v.get("config", {})))
        for slot in ("meta", "blob", "metrics", "trainer", "planner"):
            env = os.environ.get(f"RPLAT_{slot.upper()}")
            if env:
                setattr(c, slot, SlotChoice(env, getattr(c, slot).config if getattr(c, slot).adapter == env else {}))
        c.home.mkdir(parents=True, exist_ok=True)
        return c
