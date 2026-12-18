"""The Platform object: one handle to the configured store, blobs, metrics and events.

Every service (station agent, trainer queue, API, agents) takes a ``Platform``. Building one refuses a
configuration that names an unknown adapter or an unallowed fake (``Config.check``); nothing falls back.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rplat.config import Config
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
            cls = c.check(slot)  # refuses an unset meta or blob
            if cls is None:
                built[slot] = None
                continue
            choice = c.resolve(getattr(c, slot), slot)
            built[slot] = cls(**choice.config)
        c.check_all()  # refuse a bad trainer, planner or sync name now, not when the first job runs
        self.meta = built["meta"]
        from rplat.store.spent import bind_spent_tokens

        bind_spent_tokens(self.meta)  # spent start tokens survive a restart (ADR 0005)
        # every blob store sits behind the storage cap, whichever adapter or caller supplied it
        from rplat.store.quota import DEFAULT_CAP_BYTES, QuotaBlobStore, wrap

        raw = built["blob"]._inner if isinstance(built["blob"], QuotaBlobStore) else built["blob"]
        cap = c.cap_bytes if c.cap_bytes is not None else (DEFAULT_CAP_BYTES if raw.REMOTE else None)
        self.blob = wrap(raw, self.meta, cap=cap, warn_fraction=c.warn_fraction, emit=self._storage_event)
        self.metrics = built["metrics"]
        from rplat.station.folder import move_name_keyed

        move_name_keyed(c.home, self.meta)  # station folders keyed by name move, last: a refused open moves nothing

    def _storage_event(self, type: str, severity: str, data: dict[str, Any]) -> None:
        from rplat.store.quota import SYSTEM_WORKSPACE_ID

        self.event(type, workspace_id=SYSTEM_WORKSPACE_ID, severity=severity, **data)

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
