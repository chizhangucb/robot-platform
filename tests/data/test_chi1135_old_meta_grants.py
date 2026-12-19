"""CHI-1135: meta store copies outside the index carry no export grant nobody recorded.

Before R2 a revise copied every ``allowed_export`` row into the meta store's copy of the episode, and every copy a
step derived from it (a ``trim_idle`` copy), with no record behind the grant. R2 stopped the meta store's own copy
taking such a grant, but not the derived copies a step writes (``derive.py``: a step derives from
``index.episodes()``, and ``store_dependent`` writes the result), and it left the copies already written. An export
pointed at an index that does not hold the captured episode (``--index <empty dir>``) read only those copies and
exported.

1. A step derives from the copy ``Datasets.captured`` reads, with only the grants the export counts.
2. A copy of a captured episode outside the index allows a format only on a recorded grant in the meta store
   (``index.copy_grant_problem``): an old copy is refused there until a workspace admin decides again, and so is a
   copy whose record was deleted by hand.
"""

from __future__ import annotations

# ruff: noqa: F811  (the fixtures home and people are imported by name)
import sqlite3

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import side_door_grant
from test_b12_round4_local_owner import owners, people  # noqa: F401  (people fixture)
from test_chi1017_allow_export import home, run  # noqa: F401  (home fixture)

from rplat.data.export import export_decision
from rplat.data.index import EXPORT_DECIDED
from rplat.schema import Episode, Event
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL

TRIM = [{"step": "trim_idle"}, {"step": "curate"}]


def _world(home):
    """One captured episode with still frames to trim, its licence decided by the local owner."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add([EpSpec(lead=3, move=6, trail=3)], name="s0")
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    return world, eid


def _uncounted(world, eid, how):
    """Leave ``eid`` with a ``lerobot`` grant row the export does not count: a member's row with no record
    (``member``), or a row with no member over a recorded withdrawal (``outranked``)."""
    if how == "member":
        (owner,) = owners(world.platform.meta)
        side_door_grant(world.index, eid, "lerobot", member_id=owner.id)
    else:
        assert run("data", "allow-export", eid, "lerobot")[0] == 0
        assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
        side_door_grant(world.index, eid, "lerobot")
    world.ds.refresh()
    assert (
        "lerobot" in world.index.episode(eid).allowed_exports
    )  # the index copy lists it, the export does not count it


def _export(home, tmp_path, rev, name, index=None):
    """``rplat export lerobot`` of ``rev``; ``index`` "empty" points it at an empty index directory."""
    args = ["export", "lerobot", rev.id, "--out", str(tmp_path / name), "--raw-dir", str(home)]
    if index == "empty":
        empty = tmp_path / f"empty-{name}"
        empty.mkdir()
        args += ["--index", str(empty)]
    return run(*args)


def _derived(world, rev, eid):
    (held,) = rev.episode_ids
    copy = world.platform.meta.get(Episode, held)
    assert held != eid and copy.derived_from == eid
    return copy


# ---------------------------------------------------------------- 1. a step derives only what the export counts


@pytest.mark.parametrize("how", ["member", "outranked"])
def test_a_derived_copy_never_carries_a_grant_the_export_does_not_count(home, tmp_path, how):  # noqa: F811
    """Main: the trim_idle copy took ``lerobot`` from ``index.episodes()`` and ``store_dependent`` wrote it."""
    world, eid = _world(home)
    _uncounted(world, eid, how)
    rev = world.revise(TRIM).revision
    assert "lerobot" not in world.platform.meta.get(Episode, eid).allowed_exports  # R2 round 2 already
    assert "lerobot" not in _derived(world, rev, eid).allowed_exports
    code, out = _export(home, tmp_path, rev, "x", index="empty")
    assert code == 1 and not (tmp_path / "x").exists(), out


def test_a_derived_copy_keeps_a_recorded_grant(home, tmp_path):  # noqa: F811
    world, eid = _world(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise(TRIM).revision
    assert "lerobot" in _derived(world, rev, eid).allowed_exports
    for name, index in (("real", None), ("bare", "empty")):
        code, out = _export(home, tmp_path, rev, name, index=index)
        assert code == 0, out


# ---------------------------------------------------------------- 2. a copy outside the index needs a record


def _pre_r2(world, eid, rev):
    """Write the copies a revise before R2 left: the captured episode's and the derived one, both listing
    ``lerobot`` with no record behind it (what main's ``mirror`` and ``store_dependent`` wrote then)."""
    meta = world.platform.meta
    for copy in (meta.get(Episode, eid), _derived(world, rev, eid)):
        meta.put(copy.model_copy(update={"allowed_exports": tuple(dict.fromkeys([*copy.allowed_exports, "lerobot"]))}))
    assert not meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)


@pytest.mark.parametrize("how", ["member", "no member"])
def test_an_old_copy_with_an_unrecorded_grant_is_refused_until_decided_again(home, tmp_path, how):  # noqa: F811
    """The ticket's repro: an old revision and its trim revision exported with an empty index. ``member``: the real
    index refuses its row too (R2 round 1). ``no member``: a pre-R2 row, which the real index still counts while no
    decision is recorded (Chi's open call, CHI-1144), but which no copy outside the index speaks for."""
    world, eid = _world(home)
    if how == "member":
        (owner,) = owners(world.platform.meta)
        side_door_grant(world.index, eid, "lerobot", member_id=owner.id)
    else:
        side_door_grant(world.index, eid, "lerobot")
    world.ds.refresh()
    done = world.revise(TRIM)
    trim_rev, rev = done.revisions[1], done.revision
    _pre_r2(world, eid, rev)
    for r, name in ((trim_rev, "trim"), (rev, "final")):
        code, out = _export(home, tmp_path, r, name, index="empty")  # main: exported
        assert code == 1 and "no export_decided record in this meta store allows its lerobot export" in out, out
        assert "rplat data allow-export" in out and not (tmp_path / name).exists(), out
    code, out = _export(home, tmp_path, rev, "real")
    assert (code == 0) == (how == "no member"), out  # through the home's own index: as R2 left it
    # deciding again records the grant: every copy that lists it now allows, with or without the index
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    for r, name in ((trim_rev, "trim2"), (rev, "final2")):
        code, out = _export(home, tmp_path, r, name, index="empty")
        assert code == 0, out
    assert _export(home, tmp_path, rev, "real2")[0] == 0


def test_a_deleted_record_takes_the_grant_with_it(home, tmp_path):  # noqa: F811
    """Grok, R2 round 3: after a good revise, deleting the episode's ``export_decided`` record from ``meta.db`` brought
    back the empty-index allow. Main: exported."""
    world, eid = _world(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise(TRIM).revision
    assert _export(home, tmp_path, rev, "before", index="empty")[0] == 0
    (rec,) = world.platform.meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)
    with sqlite3.connect(home / "meta.db") as db:
        assert db.execute("DELETE FROM records WHERE id = ?", (rec.id,)).rowcount == 1
    assert not world.platform.meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)
    code, out = _export(home, tmp_path, rev, "after", index="empty")
    assert code == 1 and "no export_decided record in this meta store allows" in out, out
    assert not (tmp_path / "after").exists()


def test_a_withdrawal_recorded_last_names_itself(home, tmp_path):  # noqa: F811
    """A copy outside the index that lists the format, with a grant then a withdrawal recorded: refused (the
    withdrawal check names it first), and ``copy_grant_problem`` says the latest record is a withdrawal."""
    from rplat.data.index import copy_grant_problem

    world, eid = _world(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise(TRIM).revision
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    assert "latest recorded lerobot decision is a withdrawal" in copy_grant_problem(world.platform.meta, eid, "lerobot")
    assert copy_grant_problem(world.platform.meta, eid, "rlds").startswith("the index read does not hold it, and no ")
    code, out = _export(home, tmp_path, rev, "x", index="empty")
    assert code == 1 and "withdrawn" in out, out


def test_the_rule_reads_only_copies_outside_the_index(home):  # noqa: F811
    """With the index holding the captured episode its rows decide (R2): the copy rule is not asked, so a pre-R2 row
    with no member still allows through the home's own index."""
    world, eid = _world(home)
    side_door_grant(world.index, eid, "lerobot")
    world.ds.refresh()
    rev = world.revise(TRIM).revision
    assert export_decision(world.ds, rev.episode_ids[0], "lerobot")["allowed"]


def test_audit_says_what_a_grant_record_allows_outside_the_index(home, tmp_path, monkeypatch):  # noqa: F811
    """A grant record with no index row allows nothing through the home's own index, but for an index read that does
    not hold the episode it is what lets a copy listing the format export: the audit says which (main: "allows
    nothing" for both)."""
    from rplat.data.index import Index
    from rplat.data.revision import Datasets, export_permissions

    world, eid = _world(home)
    rev = world.revise(TRIM).revision

    def killed(self, *a, **k):
        raise KeyboardInterrupt

    real = Index._commit
    monkeypatch.setattr(Index, "_commit", killed)
    with pytest.raises(KeyboardInterrupt):
        world.index.decide_export([eid], "lerobot", allow=True)
    monkeypatch.setattr(Index, "_commit", real)
    world.ds.refresh()
    assert [r["recorded"] for r in export_permissions(world.ds, rev)] == ["meta store only, allows nothing"]
    bare = Datasets(meta=world.platform.meta, blob=world.platform.blob, index=None, home=home)
    (row,) = export_permissions(bare, rev)
    assert "the index read does not hold the episode: allows a copy listing the format" in row["recorded"], row
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = run("data", "audit", rev.id, "--raw-dir", str(home), "--index", str(empty))
    assert "allows a copy listing the format" in out, out


def test_a_grant_recorded_after_a_withdrawal_stands_outside_the_index(home, tmp_path):  # noqa: F811
    """Grok self-check: grant, withdraw, grant again, revise. The copies list the format and the latest record is a
    grant, but the withdrawal check folded in withdrawal records only, so with an empty index the old withdrawal
    still won and deciding again never took (main: refused). Through the home's own index nothing changes."""
    world, eid = _world(home)
    for args in (
        ("allow-export", eid, "lerobot"),
        ("allow-export", "--withdraw", eid, "lerobot"),
        ("allow-export", eid, "lerobot"),
    ):
        assert run("data", *args)[0] == 0
    world.ds.refresh()
    rev = world.revise(TRIM).revision
    assert "lerobot" in _derived(world, rev, eid).allowed_exports
    code, out = _export(home, tmp_path, rev, "bare", index="empty")
    assert code == 0, out
    assert _export(home, tmp_path, rev, "real")[0] == 0
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0  # withdrawn last: refused again
    code, out = _export(home, tmp_path, rev, "bare2", index="empty")
    assert code == 1 and "withdrawn" in out and not (tmp_path / "bare2").exists(), out


def test_audit_never_says_a_superseded_grant_allows_a_copy(home):  # noqa: F811
    """Grok self-check: with the index read not holding the episode, a grant record a later withdrawal outranks is
    listed as outranked, not as what allows the copy."""
    from rplat.data.revision import Datasets, export_permissions

    world, eid = _world(home)
    rev = world.revise(TRIM).revision
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    bare = Datasets(meta=world.platform.meta, blob=world.platform.blob, index=None, home=home)
    rows = [(r["action"], r["recorded"]) for r in export_permissions(bare, rev)]
    assert rows == [
        ("allowed", "meta store only, the index read does not hold the episode: outranked by a later record"),
        ("withdrawn", "meta store only"),
    ], rows
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    rows = [r["recorded"] for r in export_permissions(bare, rev) if r["action"] == "allowed"]
    assert rows[-1].endswith("allows a copy listing the format, the latest decision") and "outranked" in rows[0], rows
