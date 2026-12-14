"""The Platform object: one handle to the configured store, blobs, metrics and events.

Every service (station agent, trainer queue, API, agents) takes a ``Platform``. Building one refuses a
configuration that names an unknown adapter or an unallowed fake (``Config.check``); nothing falls back.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rplat.config import Config, ConfigError
from rplat.schema import Event


class Platform:
    def __init__(self, config: Config | None = None, *, meta=None, blob=None, metrics=None):
        self.config = config or Config.load()
        c = self.config
        built: dict[str, Any] = {}
        for slot, given in (("meta", meta), ("blob", blob), ("metrics", metrics)):
            if given is not None:
                built[slot] = given
                continue
            cls = c.check(slot)
            if cls is None:
                if slot in ("meta", "blob"):
                    raise ConfigError(f"{slot}: no adapter configured; the platform needs one")
                built[slot] = None
                continue
            choice = c.resolve(getattr(c, slot), slot)
            built[slot] = cls(**choice.config)
        for slot in ("trainer", "planner"):
            c.check(slot)  # refuse a bad name now, not when the first job runs
        self.meta = built["meta"]
        self.blob = built["blob"]
        self.metrics = built["metrics"]

    @classmethod
    def ephemeral(cls, home: str | Path) -> "Platform":
        """A throwaway local platform rooted at ``home`` (tests, demos)."""
        cfg = Config(home=Path(home))
        Path(home).mkdir(parents=True, exist_ok=True)
        return cls(cfg)

    @property
    def home(self) -> Path:
        return self.config.home

    def workdir(self, *parts: str) -> Path:
        p = self.home.joinpath("work", *parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def event(self, type: str, *, workspace_id: str, severity: str = "info", station_id: str | None = None,
              **data: Any) -> Event:
        e = Event(workspace_id=workspace_id, station_id=station_id, type=type, severity=severity, data=data)
        self.meta.put(e)
        return e
