"""Merge of C05 with B12 (coordinator ruling): an export refuses an episode that carries B12's ``license_unknown``
(or ``license_conflict``) mark, by name, whatever licence row or licence value sits beside it."""
import pytest
from dataset_helpers import World
from export_helpers import admin_of, allow, pattern_specs, revision, side_door_license

from rplat.data.export import ExportRefused, export_decision, export_revision
from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN
from rplat.schema import Episode


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


@pytest.mark.parametrize("mark", [LICENSE_UNKNOWN, LICENSE_CONFLICT])
@pytest.mark.parametrize("fmt", ["lerobot", "gr00t", "rlds"])
def test_a_meta_copy_with_a_licence_and_an_unknown_mark_is_refused_by_name(world, tmp_path, mark, fmt):
    rev, ids = revision(world, pattern_specs(1))
    meta = world.platform.meta
    e = meta.get(Episode, ids[0])  # a side door: a licence value set beside the mark, no decision behind it
    meta.update(Episode, ids[0], rights=e.rights.model_copy(update={"license": "mit",
                                                                    "restrictions": (*e.rights.restrictions, mark)}))
    d = export_decision(world.ds, ids[0], fmt)
    assert not d["allowed"] and mark in d["reason"] and ids[0] in d["reason"]
    with pytest.raises(ExportRefused, match=mark):
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_licence_row_written_past_the_admin_check_never_makes_an_episode_exportable(world, tmp_path):
    rev, ids = revision(world, pattern_specs(1))
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]  # an Admin decided: exportable
    side_door_license(world.index, ids[0], "mit")  # a later licence row with no member: no Admin check behind it
    world.ds.refresh()
    ep = world.index.episode(ids[0])
    assert ep.rights.license is None and LICENSE_UNKNOWN in ep.rights.restrictions  # the latest row wins, unproven
    d = export_decision(world.ds, ids[0], "lerobot")
    assert not d["allowed"] and LICENSE_UNKNOWN in d["reason"]
    with pytest.raises(ExportRefused, match=LICENSE_UNKNOWN):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    # an Admin's new decision clears it again
    world.index.add_label(ids[0], "license", "internal", member_id=admin_of(world.platform.meta, world.ws),
                          meta=world.platform.meta)
    world.ds.refresh()
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]


def test_the_admin_fixture_is_checked_for_real(world):
    from rplat.data.index import RightsRefused

    ids = world.add(pattern_specs(1), name="s0")
    with pytest.raises(RightsRefused, match="member_id is required"):
        world.index.add_label(ids[0], "license", "internal")
    with pytest.raises(RightsRefused, match="no workspace member store"):
        world.index.add_label(ids[0], "license", "internal", member_id=admin_of(world.platform.meta, world.ws))
    allow(world, ids)
    assert world.index.episode(ids[0]).rights.license == "internal"
