"""Seeded faults of the v2 fault pass (``fault_table.py``) whose existing tests only saw that something failed: here
each is caught by its own check, by name, and leaves nothing behind."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from dataset_helpers import World  # noqa: E402
from export_helpers import pattern_specs, revision  # noqa: E402


def test_a_raw_file_changed_after_indexing_is_refused_at_export_by_its_hash(tmp_path):
    from rplat.data.export import ExportRefused, export_revision
    from rplat.schema import Event

    world = World(tmp_path / "home")
    rev, ids = revision(world, pattern_specs(2))
    sid = world.ds.episode(ids[0]).session_id
    path = world.ds.session_path(sid)
    path.chmod(0o644)
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF  # one bit flipped on disk after the index recorded the file
    path.write_bytes(bytes(raw))
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    why = str(e.value)
    assert f"the raw file of session {sid} on disk" in why and "is not the one the index recorded" in why
    assert "sha256" in why
    assert not (tmp_path / "out").exists()
    assert world.platform.meta.find(Event, type="dataset_exported") == []  # nothing was exported
