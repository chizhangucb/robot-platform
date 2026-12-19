"""CHI-1030: one definition of an unclear licence, and restriction labels read without regard to case or spaces.

On main the export's rule (``rplat.data.rights.export_rights_problem``, which ``rplat data allow-export`` runs too)
knew fewer unclear licences than ``UNCLEAR_LICENSES``: an episode licensed ``n/a``, ``none`` or ``other`` was granted
and exported. ``rplat data license`` took ``unspecified`` as a licence that the export then refused. Restrictions
matched exactly: ``NO_EXPORT``, `` no_export`` and ``no_export:LEROBOT`` restricted nothing, and an odd-case
``LICENSE_UNKNOWN`` mark was no mark. Now every reader asks ``rplat.data.rights``: ``clean_license`` for a licence,
``restriction_key`` for a restriction (case, Unicode width, invisible characters and whitespace do not count), and
rplat writes restrictions in their normal form. Rows already stored with odd case are read through the same key.
"""

import pytest
from dataset_helpers import World
from export_helpers import pattern_specs
from test_chi1017_allow_export import _set_rights, captured, export_rows, run

from rplat.data import rights as R
from rplat.data.index import (
    EXPORT_DECIDED,
    LICENSE_UNKNOWN,
    UNCLEAR_LICENSES,
    claimed_rights,
    clean_license,
    exports_blocked,
)
from rplat.schema import Episode, Event, Rights
from rplat.schema.ids import new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL

#: Every spelling of an unclear licence: each word of the one set, in odd case, with spaces, wide or invisible
#: characters around it. Each must read as no licence everywhere.
UNCLEAR_SPELLINGS = [
    None,
    "",
    "  ",
    "unknown",
    "UNKNOWN",
    " Unspecified ",
    "undecided",
    "n/a",
    "N/A",
    " n/a ",
    "N / A",
    "na",
    "NA",
    "none",
    "None",
    "NONE",
    " none\t",
    "other",
    "Other",
    "OTHER",
    "unlicensed",
    "Unlicensed",
    "null",
    "NULL",
    " n/a ",
    "ｎ/ａ",
    "n​/a",
    "﻿none",
]
#: Restrictions that forbid a lerobot export, however they are spelled.
NO_LEROBOT = [
    "no_export",
    "NO_EXPORT",
    "No_Export",
    " no_export",
    "no_export ",
    "\tno_export\n",
    " no_export",
    "no_export​",
    "ＮＯ_ＥＸＰＯＲＴ",
    "no_export:lerobot",
    "no_export:LEROBOT",
    "No_Export:LeRobot",
    "no_export: lerobot",
    "no_export : lerobot",
    " NO_EXPORT:LEROBOT ",
    "no _export",
    "no_export:",
    "no_export: ",
]
#: Restrictions that leave a lerobot export alone.
OTHER_FORMAT = ["no_export:rlds", "NO_EXPORT:RLDS", " no_export : gr00t ", "no_train", "research_only"]
#: The two B12 marks, spelled oddly: still marks.
ODD_MARKS = ["LICENSE_UNKNOWN", " license_unknown", "License_Conflict", "license_conflict ", "LICENSE_CONFLICT"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A plain local home: RPLAT_HOME, default config (sqlite meta, no sync), nobody signed in."""
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no rplat.yaml
    return h


def _ep(**rights) -> Episode:
    return Episode(
        workspace_id=new_id("ws"),
        session_id=new_id("ses"),
        station_id=new_id("sta"),
        index=0,
        rights=Rights(**({"license": "internal"} | rights)),
    )


# ---------------------------------------------------------------- one definition of an unclear licence


def test_the_one_set_holds_every_word_either_rule_used_before():
    assert {"", "unknown", "other", "none", "unlicensed", "n/a", "na", "null"} <= UNCLEAR_LICENSES
    assert R.UNKNOWN <= UNCLEAR_LICENSES  # unspecified and undecided: the export's words on main
    assert R.UNCLEAR_LICENSES is UNCLEAR_LICENSES and R.clean_license is clean_license  # one definition


@pytest.mark.parametrize("lic", UNCLEAR_SPELLINGS, ids=repr)
def test_every_unclear_spelling_is_no_licence_and_refuses_the_export(lic):
    assert clean_license(lic) is None
    why = R.export_rights_problem(_ep(license=lic), "lerobot")
    assert why == f"rights are unknown (license is {lic!r})", why


@pytest.mark.parametrize("lic", ["internal", "cc-by-4.0", "MIT", " apache-2.0 ", "Other-Permissive", "none-such"])
def test_a_clear_licence_stays_clear(lic):
    assert clean_license(lic) == lic.strip()
    assert R.export_rights_problem(_ep(license=lic), "lerobot") is None


# ---------------------------------------------------------------- restrictions: case and spaces do not count


@pytest.mark.parametrize("res", NO_LEROBOT, ids=repr)
def test_every_spelling_of_no_export_refuses(res):
    assert R.export_rights_problem(_ep(restrictions=(res,)), "lerobot") == f"rights restrict exports ({res})"


@pytest.mark.parametrize("res", OTHER_FORMAT, ids=repr)
def test_a_restriction_on_another_format_or_another_use_leaves_lerobot(res):
    assert R.export_rights_problem(_ep(restrictions=(res,)), "lerobot") is None


@pytest.mark.parametrize("mark", ODD_MARKS, ids=repr)
def test_an_odd_case_mark_is_still_a_mark(mark):
    e = _ep(restrictions=(mark,))
    assert R.marks_problem(e) is not None and R.export_rights_problem(e, "lerobot") == R.marks_problem(e)
    assert exports_blocked(e) == R.is_restriction(mark, LICENSE_UNKNOWN)


def test_the_normal_form_is_what_the_key_reads():
    for res in [*NO_LEROBOT, *OTHER_FORMAT, *ODD_MARKS]:
        n = R.normal_restriction(res)
        assert R.restriction_key(n) == R.restriction_key(res) and R.normal_restriction(n) == n
    assert R.normal_restriction(" No_Export : LeRobot ") == "no_export:lerobot"
    assert R.normal_restriction("Research  Only") == "research only"  # readable: inner spaces kept, collapsed


# ---------------------------------------------------------------- normalised where rplat writes restrictions


def test_an_import_claim_is_indexed_with_normal_restrictions():
    r = claimed_rights({"license": "mit", "restrictions": "NO_EXPORT, No_Export : LeRobot,no_export,"})
    assert r.license == "mit" and r.restrictions == ("no_export", "no_export:lerobot")
    r = claimed_rights({"license": "mit", "restrictions": "no_train, "})  # a part of spaces only: kept, as before
    assert r.restrictions == ("no_train", " ")
    r = claimed_rights(
        {"license": "mit", "episodes": [{"rights": {"license": "mit", "restrictions": ["License_Conflict"]}}]}
    )
    assert r.restrictions == ("license_conflict",)


@pytest.mark.parametrize("lic", ["N/A", " none ", "Other", "Unspecified", "NULL"])
def test_an_import_claiming_an_unclear_licence_is_unknown(lic):
    r = claimed_rights({"license": lic})
    assert r.license is None and LICENSE_UNKNOWN in r.restrictions


def test_a_session_writer_and_the_index_write_stated_restrictions_in_normal_form(tmp_path):
    from data_helpers import STEP, Clock, new_meta
    from dataset_helpers import ARM, JOINTS

    from rplat.data.index import Index
    from rplat.data.session import SessionReader, SessionWriter

    clock = Clock()
    path, eid = tmp_path / "s.mcap", new_id("ep")
    w = SessionWriter(
        path, new_meta(workspace_id=new_id("ws"), station_id=new_id("sta"), started_at_ns=clock.t), clock_ns=clock
    )
    w.add_arm(ARM, JOINTS, 30.0)
    w.begin_episode(
        eid, t_ns=clock.t, source="sim", license="internal", restrictions=["NO_EXPORT:LEROBOT", " Research  Only "]
    )
    for i in range(12):
        t = clock.tick(STEP)
        w.joint_states(ARM, t, [0.0] * len(JOINTS), [0.0] * len(JOINTS))
        w.action_commanded(ARM, t, [0.0] * len(JOINTS))
        w.action_applied(ARM, t + 1000, [0.0] * len(JOINTS))
        w.control_step(ARM, t, i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)
    w.end_episode(t_ns=clock.t)
    w.joint_states(ARM, clock.tick(STEP), [0.0] * len(JOINTS), [0.0] * len(JOINTS))
    w.poll()
    w.close()
    (start,) = [e for e in SessionReader(path).events() if e["type"] == "episode_start"]
    assert start["data"]["restrictions"] == ["no_export:lerobot", "research only"]
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    assert idx.episode(eid).rights.restrictions == ("no_export:lerobot", "research only")


def test_the_index_reads_odd_case_stated_restrictions_from_an_older_raw_file(tmp_path):
    """A raw file written before CHI-1030 keeps what it says (raw is never rewritten); the index reads it normal."""
    from rplat.data.index import _episode_rights

    r = _episode_rights(
        {"license": "internal", "restrictions": ["NO_EXPORT", " No_Export:RLDS "]}, "sim", "sim", "ep_x"
    )
    assert r.restrictions == ("no_export", "no_export:rlds")


# ---------------------------------------------------------------- a person's decision clears an odd-case mark


def test_a_licence_decision_clears_an_odd_case_mark_as_it_clears_the_lower_case_one(home, tmp_path):
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license=None, restrictions=("LICENSE_UNKNOWN", " License_Conflict "))
    assert run("data", "allow-export", eid, "lerobot")[0] == 1  # marked: refused
    assert run("data", "license", eid, "internal")[0] == 0
    assert world.index.episode(eid).rights.restrictions == ()
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 0, out


def test_the_local_owner_upgrade_skips_an_odd_case_marked_episode():
    from rplat.api.local_owner import _plan

    ep = Episode(
        workspace_id=LOCAL,
        session_id=new_id("ses"),
        station_id=new_id("sta"),
        index=0,
        rights=Rights(restrictions=("LICENSE_UNKNOWN",)),
    )
    snap = {
        "episode": [{"episode_id": ep.id, "record_json": ep.model_dump_json()}],
        "label": [
            {
                "workspace_id": LOCAL,
                "session_id": ep.session_id,
                "episode_id": ep.id,
                "key": "license",
                "value": "internal",
                "member_id": None,
                "time_ns": 5,
            }
        ],
        "event": [],
    }  # R3 (CHI-1011): the plan reads captured-here from the session's events
    covered, skipped = _plan(snap, None)
    assert covered == [] and skipped == {"marked": 1}


# ---------------------------------------------------------------- the CLI: grant and export agree, live rows


@pytest.mark.parametrize("lic", ["internal", "cc-by-4.0", "MIT"])
def test_rplat_data_license_takes_a_clear_licence(home, lic):
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    code, out = run("data", "license", eid, lic)
    assert code == 0, out


@pytest.mark.parametrize("lic", ["N/A", " none ", "Other", "Unspecified", "undecided", "NULL", "ｎ/ａ"])
def test_rplat_data_license_refuses_every_unclear_spelling(home, lic):
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    code, out = run("data", "license", eid, lic)
    assert code == 2 and "is not a clear licence" in out, out
    assert world.index.license_row(eid) is None


def _force_grant(world, eid, fmt="lerobot"):
    """A grant written past the grant command (an older writer, a hand edit): only the export's own rule stands."""
    import time

    with world.index._locked():
        snap = world.index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == eid)
        snap["label"].append(
            {
                "workspace_id": row["workspace_id"],
                "session_id": row["session_id"],
                "episode_id": eid,
                "key": "allowed_export",
                "value": fmt,
                "member_id": "mem_forced",
                "time_ns": time.time_ns(),
            }
        )
        world.index._commit({"label": snap["label"]})


def _grant_then_export(world, tmp_path, eid):
    gcode, gout = run("data", "allow-export", eid, "lerobot")
    if gcode != 0:
        assert export_rows(world, eid) == [] and world.platform.meta.find(Event, type=EXPORT_DECIDED) == []
        _force_grant(world, eid)  # what the export does with a grant on these rights
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    ecode, eout = run("export", "lerobot", rev.id, "--out", str(tmp_path / "o"), "--raw-dir", str(world.home))
    return gcode, gout, ecode, eout


@pytest.mark.parametrize("lic", [x for x in UNCLEAR_SPELLINGS if x is not None], ids=repr)
def test_an_unclear_licence_on_a_stored_row_refuses_the_grant_and_the_export(home, tmp_path, lic):
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license=lic)
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 1 and "rights are unknown (license is" in gout, gout
    assert ecode == 1 and "rights are unknown (license is" in eout and not (tmp_path / "o").exists(), eout


@pytest.mark.parametrize("mark", ODD_MARKS, ids=repr)
def test_an_odd_case_mark_on_a_stored_row_refuses_the_grant_and_the_export(home, tmp_path, mark):
    """A licence the record states (no person decided it) beside an odd-case mark: the mark wins, as in lower case.
    A person's decision clears the mark whatever its case (test above)."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="internal", restrictions=(mark,))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 1 and "rights are unknown (license_" in gout, gout
    assert ecode == 1 and "rights are unknown (license_" in eout and not (tmp_path / "o").exists(), eout


@pytest.mark.parametrize("res", NO_LEROBOT, ids=repr)
def test_an_odd_restriction_on_a_stored_row_refuses_the_grant_and_the_export(home, tmp_path, res):
    world, (eid,) = captured(home)
    _set_rights(world, eid, restrictions=(res,))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 1 and "refused" in gout and eid in gout and "rights restrict exports" in gout, gout
    assert ecode == 1 and "rights restrict exports" in eout and not (tmp_path / "o").exists(), eout


@pytest.mark.parametrize("res", OTHER_FORMAT, ids=repr)
def test_a_restriction_on_another_format_still_grants_and_exports(home, tmp_path, res):
    world, (eid,) = captured(home)
    _set_rights(world, eid, restrictions=(res,))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 0 and ecode == 0, (gout, eout)


def test_a_clear_licence_still_grants_and_exports(home, tmp_path):
    world, (eid,) = captured(home)
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 0 and ecode == 0 and (tmp_path / "o/meta/info.json").is_file(), (gout, eout)


def test_a_grant_made_before_the_rights_turned_unclear_no_longer_exports(home, tmp_path):
    """Data exported on main: granted while clear, then its stored licence reads ``n/a`` (a rebuild of a raw file
    that states it). The export refuses it now."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="cc-by-4.0")
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    _set_rights(world, eid, license="n/a")
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    code, out = run("export", "lerobot", rev.id, "--out", str(tmp_path / "o"), "--raw-dir", str(world.home))
    assert code == 1 and "rights are unknown (license is 'n/a')" in out and not (tmp_path / "o").exists(), out
