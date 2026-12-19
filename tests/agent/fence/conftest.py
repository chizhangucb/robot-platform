"""Fixtures of the fence tests; the helpers are in ``fence_kit``."""
from __future__ import annotations

import pytest

from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


@pytest.fixture
def platform(tmp_path, monkeypatch):
    from rplat.platform import Platform

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return Platform.ephemeral(tmp_path / "home")


@pytest.fixture
def member(platform):
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index

    with Index(platform.home / "index").locked():
        return ensure_local_owner(platform.meta)


@pytest.fixture
def judge(platform):
    """A ground truth judge: a reference, so its verdicts count as they are."""
    from rplat.schema import Judge

    return platform.meta.put(Judge(workspace_id=WS, name="sim truth", kind="ground_truth", adapter="sim_truth")).id


