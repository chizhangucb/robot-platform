"""CHI-1030 round 1: the grant reads the copies the export reads, and a decided licence clears an odd-case mark.

1. ``rplat data allow-export`` checked only the index copy, while the export also checks the meta store's copy
   (``version_problem`` and the copy's own rights) and whether the index's licence row has a recorded decision. With
   the index clear and the meta copy saying ``N / A`` or ``No_Export : LeRobot``, or a licence row an older writer
   left with no record, the grant was recorded and the export refused. Now both run
   ``rplat.data.rights.copy_export_checks`` on every copy (the grant through ``export_problem``).
2. Main's revise wrote a meta copy with the decided licence and an odd-case mark kept beside it (main cleared only
   the lower-case mark). Main exported it; the PR read the mark in any case and refused, and deciding the licence
   again did nothing. Now a recorded decision naming the copy's licence clears the mark in any spelling, without
   rewriting the copy, and a refusal of a stale copy says to run ``rplat data revise`` again, which works.
"""

import time

import pytest
from dataset_helpers import World
from export_helpers import pattern_specs
from test_chi1017_allow_export import _set_rights, captured, export_rows, run

from rplat.data import rights as R
from rplat.data.index import EXPORT_DECIDED
from rplat.schema import Episode, Event
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A plain local home: RPLAT_HOME, default config (sqlite meta, no sync), nobody signed in."""
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no rplat.yaml
    return h


def _meta_copy(world, eid, **rights) -> Episode:
    """The meta store's copy of ``eid`` rewritten as an older revise (or a hand edit) left it; allowed exports kept."""
    ep = world.platform.meta.get(Episode, eid)
    odd = ep.model_copy(update={"rights": ep.rights.model_copy(update=rights)})
    world.platform.meta.put(odd)
    return odd


def _export(world, tmp_path, rev_id, name):
    return run("export", "lerobot", rev_id, "--out", str(tmp_path / name), "--raw-dir", str(world.home))


def _decisions(world, eid):
    return export_rows(world, eid), world.platform.meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)


# ---------------------------------------------------------------- 1. the grant reads the copies the export reads


#: Meta store copies the export refuses while the index copy is clear (licence internal, decided).
META_REFUSES = [
    {"license": "N / A"},
    {"license": "n/a"},
    {"license": "ｎ/ａ"},
    {"license": None, "restrictions": ("license_unknown",)},
    {"restrictions": ("No_Export : LeRobot",)},
    {"restrictions": ("NO_EXPORT",)},
    {"restrictions": ("LICENSE_CONFLICT",), "license": "cc-by-4.0"},  # a mark beside a licence nobody decided
    {"license": "cc-by-4.0"},  # a licence no recorded decision names
    {"provenance": "Unknown"},
]


@pytest.mark.parametrize("changes", META_REFUSES, ids=repr)
def test_a_grant_is_refused_when_the_meta_copy_refuses_the_export(home, tmp_path, changes):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    _meta_copy(world, eid, **changes)
    before = _decisions(world, eid)
    ecode, eout = _export(world, tmp_path, rev.id, "o")
    assert ecode == 1 and "in the meta" in eout and not (tmp_path / "o").exists(), eout
    gcode, gout = run("data", "allow-export", eid, "lerobot")
    assert gcode == 1 and "refused" in gout and eid in gout and "in the meta" in gout, gout
    assert "nothing was recorded" in gout and _decisions(world, eid) == before  # no row, no record


def test_a_grant_is_refused_for_a_licence_row_with_no_recorded_decision(home, tmp_path):
    """Live lane (d-lower): a licence row an older writer left (no ``license_decided`` record) on a marked episode,
    which the local owner upgrade skips. The export refuses the row; the grant took it as a decision."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="MIT", restrictions=("license_unknown",))
    with world.index._locked():
        snap = world.index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == eid)
        snap["label"].append(
            {
                "workspace_id": row["workspace_id"],
                "session_id": row["session_id"],
                "episode_id": eid,
                "key": "license",
                "value": "MIT",
                "member_id": "mem_olderwriter",
                "time_ns": time.time_ns(),
            }
        )
        world.index._commit({"label": snap["label"]})
    world.ds.refresh()
    gcode, gout = run("data", "allow-export", eid, "lerobot")
    assert gcode == 1 and "has no recorded decision" in gout and "nothing was recorded" in gout, gout
    assert _decisions(world, eid) == ([], [])


def test_the_grant_and_the_export_run_one_list_of_checks(home, tmp_path, monkeypatch):
    """One function decides the rights of a copy for both: a check added to it binds the grant and the export."""
    world, (eid,) = captured(home)
    seen, real = [], R.copy_export_checks

    def spy(ds, store, e, fmt, *read):  # ``read``: the call's one read of the stores (CHI-1008)
        seen.append(store)
        return ("rights refused by the one list", None) if store in refuse else real(ds, store, e, fmt, *read)

    refuse = {"index", "meta"}

    with monkeypatch.context() as m:
        m.setattr(R, "copy_export_checks", spy)
        gcode, gout = run("data", "allow-export", eid, "lerobot")
    assert gcode == 1 and "rights refused by the one list" in gout, gout
    assert seen == ["index"]  # no meta copy yet
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    seen.clear()
    refuse = {"meta"}  # the index copy passes: only the meta copy, which the grant never read before, refuses
    with monkeypatch.context() as m:
        m.setattr(R, "copy_export_checks", spy)
        gcode, gout = run("data", "allow-export", eid, "lerobot")
        ecode, eout = _export(world, tmp_path, rev.id, "o")
    assert gcode == 1 and ecode == 1 and "rights refused by the one list" in eout, (gout, eout)
    assert "index" in seen and "meta" in seen


@pytest.mark.parametrize("stated", [None, "MIT"], ids=repr)
def test_the_copy_a_capture_writes_does_not_block_the_grant(home, tmp_path, stated):
    """Live grid: `rplat run` writes the episode to the meta store at capture, with the licence its raw file states
    (none, or MIT). No revision holds that copy, so no export reads it (the revise that makes one rewrites it). A
    licence decided by CLI must still grant, as on main, and then export."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license=stated)
    world.platform.meta.put(world.index.episode(eid))  # what the station loop writes at capture
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    gcode, gout = run("data", "allow-export", eid, "lerobot")
    assert gcode == 0, gout
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    code, out = _export(world, tmp_path, rev.id, "o")
    assert code == 0 and (tmp_path / "o/meta/info.json").is_file(), out


def test_a_held_source_copy_reached_only_through_the_index_link_is_read():
    """``revision_copies`` follows the index's derivation links too, as the export does."""
    from types import SimpleNamespace

    from rplat.schema import DatasetRevision
    from rplat.schema.ids import new_id

    src, der = _ep_id(), _ep_id()
    index_rows = [
        {
            "episode_id": der,
            "record_json": Episode(
                id=der,
                workspace_id=LOCAL,
                session_id=new_id("ses"),
                station_id=new_id("sta"),
                index=0,
                derived_from=src,
            ).model_dump_json(),
        }
    ]
    rev = SimpleNamespace(episode_ids=(der,))
    meta = SimpleNamespace(find=lambda cls: [rev] if cls is DatasetRevision else [], try_get=lambda cls, i: None)
    tables = {"episode": index_rows, "label": []}  # the index as ``RightsRead`` reads it: one snapshot
    ds = SimpleNamespace(
        meta=meta, index=SimpleNamespace(rows=lambda t: tables[t], snapshot=lambda ts: {t: tables[t] for t in ts})
    )
    assert R.revision_copies(ds) == {der, src}


def _ep_id():
    from rplat.schema.ids import new_id

    return new_id("ep")


@pytest.mark.parametrize("changes", [{}, {"restrictions": ("NO_EXPORT:RLDS",)}, {"license": " internal "}], ids=repr)
def test_a_clear_meta_copy_still_grants_and_exports(home, tmp_path, changes):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    _meta_copy(world, eid, **changes)
    gcode, gout = run("data", "allow-export", eid, "lerobot")
    ecode, eout = _export(world, tmp_path, rev.id, "o")
    assert gcode == 0 and ecode == 0 and (tmp_path / "o/meta/info.json").is_file(), (gout, eout)


# ---------------------------------------------------------------- 2. a decided licence clears an odd-case mark


#: Marks main's revise left on the meta copy beside a decided licence (main cleared only the exact lower case).
MAIN_LEFT = [
    "LICENSE_UNKNOWN",
    "License_Conflict",
    " license_unknown ",
    "license _conflict",
    "ｌｉｃｅｎｓｅ_ｕｎｋｎｏｗｎ",
    "license_unknown",
]


def _decided_then_revised(home, mark):
    """A capture whose raw file states MIT beside ``mark``; an admin decides internal and allows lerobot by CLI; a
    revise holds it. Returns the world, the episode and the revision."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="MIT", restrictions=(mark,))
    assert run("data", "license", eid, "internal")[0] == 0
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    return world, eid, world.revise([{"step": "curate"}]).revision


@pytest.mark.parametrize("mark", MAIN_LEFT, ids=repr)
def test_a_decided_licence_clears_an_odd_case_mark_on_an_old_revision(home, tmp_path, mark):
    world, eid, rev = _decided_then_revised(home, mark)
    stored = _meta_copy(world, eid, restrictions=(mark,))  # what main's revise wrote
    assert stored.rights.license == "internal" and "lerobot" in stored.allowed_exports
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is None  # training reads it too
    code, out = _export(world, tmp_path, rev.id, "o")
    assert code == 0 and (tmp_path / "o/meta/info.json").is_file(), out
    assert run("data", "allow-export", eid, "lerobot")[0] == 0  # the grant agrees
    assert world.platform.meta.get(Episode, eid) == stored  # nothing rewritten


@pytest.mark.parametrize("mark", ["LICENSE_UNKNOWN", "license_conflict"], ids=repr)
def test_a_mark_beside_a_licence_no_decision_names_still_refuses(home, tmp_path, mark):
    """The copy says MIT (the raw claim) beside the mark; the only decision named internal: nobody decided MIT."""
    world, eid, rev = _decided_then_revised(home, mark)
    _meta_copy(world, eid, license="MIT", restrictions=(mark,))
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is not None
    code, out = _export(world, tmp_path, rev.id, "o")
    assert code == 1 and "rights are unknown (license_" in out and not (tmp_path / "o").exists(), out


def test_a_mark_with_no_decision_at_all_still_refuses(home, tmp_path):
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="internal", restrictions=("LICENSE_UNKNOWN",))
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    ep = world.platform.meta.get(Episode, eid)
    world.platform.meta.put(ep.model_copy(update={"allowed_exports": ("lerobot",)}))  # a grant written past it
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is not None
    assert R.export_problem(world.ds, eid, "lerobot", R.revision_copies(world.ds)) is not None
    assert _export(world, tmp_path, rev.id, "o")[0] == 1


def test_the_advice_of_a_stale_copy_refusal_works(home, tmp_path):
    """The repro: a revision made before anyone decided (MIT beside an odd-case mark). Each refusal names a step,
    and doing that step is what lets the export through, the old revision included."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="MIT", restrictions=("LICENSE_UNKNOWN",))
    world.ds.refresh()
    old = world.revise([{"step": "curate"}]).revision
    code, out = _export(world, tmp_path, old.id, "o1")
    assert code == 1 and "decides the licence (rplat data license)" in out, out
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    code, out = _export(world, tmp_path, old.id, "o2")  # deciding does not rewrite the copy the revise wrote
    assert code == 1 and "run rplat data revise again with the episode" in out, out
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 1 and "run rplat data revise again with the episode" in out, out
    world.ds.refresh()
    world.revise([{"step": "curate"}])
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    new = world.revise([{"step": "curate"}]).revision
    assert _export(world, tmp_path, new.id, "o3")[0] == 0
    code, out = _export(world, tmp_path, old.id, "o4")  # one copy per episode: the old revision exports too
    assert code == 0, out
