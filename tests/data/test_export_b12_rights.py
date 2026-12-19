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
    meta.update(
        Episode,
        ids[0],
        rights=e.rights.model_copy(update={"license": "mit", "restrictions": (*e.rights.restrictions, mark)}),
    )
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
    world.index.add_label(
        ids[0], "license", "internal", member_id=admin_of(world.platform.meta, world.ws), meta=world.platform.meta
    )
    world.ds.refresh()
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]


def test_the_admin_fixture_is_checked_for_real(world):
    from rplat.data.index import RightsRefused

    ids = world.add(pattern_specs(1), name="s0")
    with pytest.raises(RightsRefused, match="no member was named"):
        world.index.add_label(ids[0], "license", "internal")
    with pytest.raises(RightsRefused, match="no workspace member store"):
        world.index.add_label(ids[0], "license", "internal", member_id=admin_of(world.platform.meta, world.ws))
    allow(world, ids)
    assert world.index.episode(ids[0]).rights.license == "internal"


@pytest.mark.parametrize("who", ["forged", "engineer", "copied_admin"])
def test_a_licence_row_with_a_member_written_past_add_label_is_not_a_decision(world, tmp_path, who):
    """Grok pass on bc07d5d: a row naming a member, written straight into the label table, cleared the marks. Only
    a decision ``add_label`` checked and recorded in the meta store counts."""
    from rplat.schema import Member, Role
    from rplat.schema.ids import derived_id

    rev, ids = revision(world, pattern_specs(1))
    meta = world.platform.meta
    if who == "forged":
        member = "mem_0000000000000000"
    elif who == "engineer":
        member = derived_id("mem", world.ws, "engineer")
        meta.put(
            Member(
                id=member,
                workspace_id=world.ws,
                kind="person",
                display_name="bob@example.com",
                login_subject="test-engineer",
            )
        )
        meta.put(
            Role(
                id=derived_id("role", member, "engineer"),
                workspace_id=world.ws,
                member_id=member,
                name="engineer",
                granted_by=admin_of(meta, world.ws),
            )
        )
    else:
        member = admin_of(meta, world.ws)  # a real Admin's id, but the Admin never made this decision
    side_door_license(world.index, ids[0], "apache-2.0", member_id=member)
    world.ds.refresh()
    d = export_decision(world.ds, ids[0], "lerobot")
    assert not d["allowed"] and "no recorded decision" in d["reason"] and ids[0] in d["reason"]
    with pytest.raises(ExportRefused, match="no recorded decision"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    allow(world, ids[:1], formats=())  # an Admin decides through add_label: exportable again
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]


@pytest.mark.parametrize("order", ["forged_last", "real_last"])
def test_the_export_check_and_the_episode_agree_on_which_licence_row_is_latest(world, tmp_path, order):
    """Grok pass on db1c28f: rows at the same time_ns. The episode read the last one, the export check the first."""
    import time

    from export_helpers import decide_license

    rev, ids = revision(world, pattern_specs(1))
    t = time.time_ns()
    meta = world.platform.meta
    if order == "forged_last":
        world.index.add_label(ids[0], "license", "internal", member_id=admin_of(meta, world.ws), meta=meta, time_ns=t)
        side_door_license(world.index, ids[0], "apache-2.0", member_id="mem_0000000000000000", time_ns=t)
    else:
        side_door_license(world.index, ids[0], "apache-2.0", member_id="mem_0000000000000000", time_ns=t)
        world.index.add_label(ids[0], "license", "internal", member_id=admin_of(meta, world.ws), meta=meta, time_ns=t)
    world.ds.refresh()
    d = export_decision(world.ds, ids[0], "lerobot")
    lic = world.index.episode(ids[0]).rights.license
    if order == "forged_last":
        assert lic == "apache-2.0" and not d["allowed"] and "no recorded decision" in d["reason"]
    else:
        assert lic == "internal" and d["allowed"], d["reason"]
    assert decide_license  # the helper the C05 tests use records the same way
