"""The Platform object: one handle to the configured store, blobs, metrics and events.

Every service (station agent, trainer queue, API, agents) takes a ``Platform``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rplat import slots
from rplat.config import Config
from rplat.schema import Event


class Platform:
    def __init__(self, config: Config | None = None, *, meta=None, blob=None, metrics=None):
        self.config = config or Config.load()
        c = self.config
        if meta is None:
            m = c.resolve(c.meta, "meta"); meta = slots.create("meta", m.adapter, **m.config)
        if blob is None:
            b = c.resolve(c.blob, "blob"); blob = slots.create("blob", b.adapter, **b.config)
        if metrics is None:
            try:
                mm = c.resolve(c.metrics, "metrics"); metrics = slots.create("metrics", mm.adapter, **mm.config)
            except KeyError:
                metrics = None
        self.meta = meta
        self.blob = blob
        self.metrics = metrics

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
