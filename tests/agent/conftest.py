"""A sim6 cell on a throwaway platform, its key store and its tool server."""

from __future__ import annotations

import pytest

from rplat.station.snapshot import LOCAL_WORKSPACE_ID

TWO_SKILLS = "sweep the ball into the tray, then retract"


@pytest.fixture
def platform(tmp_path, monkeypatch):
    from rplat.platform import Platform

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return Platform.ephemeral(tmp_path / "home")


@pytest.fixture
def cell(platform):
    from rplat.agent.cell import Cell
    from rplat.station.discovery import SimWiring

    return Cell(platform, wiring=SimWiring(), workspace_id=LOCAL_WORKSPACE_ID, allow_fakes=True, episode_s=10.0)


@pytest.fixture
def keys(platform):
    from rplat.agent.permissions import KeyStore

    return KeyStore(platform.home)


@pytest.fixture
def issue(keys):
    def make(level: str, station: str = "sim6") -> str:
        return keys.issue(level=level, station=station, workspace_id=LOCAL_WORKSPACE_ID)[1]

    return make


@pytest.fixture
def server(cell, keys):
    from rplat.agent.server import CellToolServer

    return CellToolServer(cell, keys)


@pytest.fixture
def call_log(platform):
    """The call log's events, oldest first, for one call or all."""
    from rplat.agent.server import CHANNEL_END_EVENT, CHANNEL_EVENT
    from rplat.schema import Event

    def read(call_id: str | None = None) -> list:
        evs = [*platform.meta.find(Event, type=CHANNEL_EVENT), *platform.meta.find(Event, type=CHANNEL_END_EVENT)]
        evs = [e for e in evs if call_id is None or e.data.get("call_id") == call_id]
        return sorted(evs, key=lambda e: (e.created_at, e.type != CHANNEL_EVENT))

    return read
