"""A seeded store for the web app: one small v0 round on sim6, run through the same functions as ``rplat demo``
(a starting checkpoint, then ``run_round``), once per test process, copied for any test that writes.

People: ``eng`` is an Engineer and Operator of sim6 in the round's workspace (added by its local owner, its Admin,
through ``Access.add_member``), ``op`` only an Operator of sim6, ``out`` a person who is no member there.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from web_kit import WS, Site, build_site  # noqa: E402


@pytest.fixture(scope="session")
def seeded_home(tmp_path_factory) -> Path:
    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli.demo import starter_recipe
    from rplat.data.index import Index
    from rplat.improve.round import RoundSettings, RoundStopped, run_round, start_station
    from rplat.platform import Platform
    from rplat.safety import reset_stations

    home = tmp_path_factory.mktemp("web") / "home"
    plat = Platform.ephemeral(home)
    with Index(plat.home / "index").locked():
        member = ensure_local_owner(plat.meta)
    reset_stations()
    try:
        start_station(plat, member_id=member, workspace_id=WS, recipe=starter_recipe(), episodes=2,
                      allow_fakes=True)
        try:
            run_round(plat, member_id=member, workspace_id=WS, allow_fakes=True,
                      settings=RoundSettings(episodes=3, pairs=2))
        except RoundStopped:  # two pairs may decide nothing; the round's records are what the pages show
            pass
    finally:
        reset_stations()
    return home


@pytest.fixture(scope="session")
def site(seeded_home) -> Site:
    """The seeded store served read-only: tests that write use ``fresh_site``."""
    return build_site(seeded_home)


@pytest.fixture
def fresh_site(seeded_home, tmp_path) -> Site:
    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    return build_site(home)
