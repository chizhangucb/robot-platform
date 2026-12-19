"""CHI-1063 / CHI-1008, review round 1 of PR 88: three general rules, each found leaking on 0361957.

- F1. A carried rights claim keeps each restriction whole. ``rights_claim`` joined restrictions with ``,`` and the
  index split a string claim on every comma, so a rollout or watch copy of ``no_export:lerobot,rlds`` came back as
  ``no_export:lerobot`` and ``rlds``, and rlds exports were allowed. Now the claim carries a JSON list (round trip
  exact), and a restriction that names a format with no ``no_export`` (a split piece) forbids every format.
- F2. Anything outside plain ASCII fails closed. A restriction with any character outside ASCII after NFKC forbids
  every format; a licence or a mark with a letter or digit outside ASCII once combining marks are stripped is
  unclear; digit look-alikes (``N0NE``) are read as letters where a word is checked for naming nothing.
- F3. A shared rights read is stale once any rights row is written after it (a new index generation), whatever the
  overlay copy looks like: the check decides again from a fresh read before it allows.
"""

import json

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import allow, grant_export, side_door_license
from test_chi1017_allow_export import _set_rights, captured, run
from test_chi1030_unclear_rights import _grant_then_export, home  # noqa: F401  (home: the plain local home fixture)
from test_import_crash_points import HZ, ep as source_ep

from rplat.data import rights as R
from rplat.data.export.base import export_decision
from rplat.data.index import (
    Index,
    _decided,
    claimed_rights,
    clean_license,
    rights_claim,
)
from rplat.schema import Episode, Rights
from rplat.schema.ids import new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL

FORMATS = ("lerobot", "gr00t", "rlds")


def _ep(**rights) -> Episode:
    return Episode(
        workspace_id=new_id("ws"),
        session_id=new_id("ses"),
        station_id=new_id("sta"),
        index=0,
        rights=Rights(**({"license": "internal"} | rights)),
    )


def _refused(e: Episode) -> dict[str, bool]:
    return {f: R.export_rights_problem(e, f) is not None for f in FORMATS}


# ---------------------------------------------------------------- F1: a carried claim keeps each restriction whole


@pytest.mark.parametrize(
    "restrictions",
    [("no_export:lerobot,rlds",), ("no_export:lerobot,rlds", "research only"), ("no_export:gr00t", "no_train"), ()],
    ids=repr,
)
def test_a_carried_claim_reads_back_exactly_the_restrictions_it_carries(restrictions):
    src = Rights(provenance="station_capture", license="internal", restrictions=restrictions)
    claim = rights_claim(src, origin="session:ses_x", revision="ab")
    assert all(isinstance(v, str) for v in claim.values())  # SourceEpisode.rights is Mapping[str, str] (frozen)
    got = claimed_rights(
        {
            "provenance": "copied:ses_x",
            "license": claim["license"],
            "episodes": [{"episode_id": "ep_new", "task": "t", "rights": claim}],
        }
    )
    assert got.restrictions == restrictions and got.license == "internal"


def test_a_carried_list_of_formats_forbids_those_formats_and_no_other():
    claim = rights_claim(
        Rights(provenance="station_capture", license="internal", restrictions=("no_export:lerobot,rlds",))
    )
    got = claimed_rights({"provenance": "p", "episodes": [{"rights": claim}]})
    assert _refused(_ep(restrictions=got.restrictions)) == {"lerobot": True, "gr00t": False, "rlds": True}


def test_a_comma_claim_already_split_forbids_every_format():
    """A raw file an older ``rights_claim`` wrote holds the comma string; split, ``rlds`` names a format with no
    ``no_export``: unreadable, so it forbids every format (never read as allowing rlds)."""
    got = claimed_rights(
        {"provenance": "p", "episodes": [{"rights": {"license": "internal", "restrictions": "no_export:lerobot,rlds"}}]}
    )
    assert got.restrictions == ("no_export:lerobot", "rlds")
    assert _refused(_ep(restrictions=got.restrictions)) == dict.fromkeys(FORMATS, True)


@pytest.mark.parametrize("res", ["rlds", "LeRobot", "gr00t", "GR00T only", "lerobot_ok", "rlds:no"], ids=repr)
def test_a_restriction_naming_a_format_but_no_export_forbids_every_format(res):
    assert _refused(_ep(restrictions=(res,))) == dict.fromkeys(FORMATS, True)


@pytest.mark.parametrize("res", ["research_only", "no_train", "no_commercial"], ids=repr)
def test_a_restriction_naming_neither_leaves_exports_alone(res):
    assert _refused(_ep(restrictions=(res,))) == dict.fromkeys(FORMATS, False)


def test_a_json_list_of_strings_in_a_claim_is_that_list_and_anything_else_is_a_comma_list():
    assert claimed_rights({"license": "mit", "restrictions": json.dumps(["no_export:lerobot,rlds"])}).restrictions == (
        "no_export:lerobot,rlds",
    )
    assert claimed_rights({"license": "mit", "restrictions": "[no_export, no_train]"}).restrictions == (
        "[no_export",
        "no_train]",
    )
    assert claimed_rights({"license": "mit", "restrictions": "[1, 2]"}).restrictions == ("[1", "2]")


def test_a_carried_list_imported_grants_only_the_formats_it_leaves(home, tmp_path):  # noqa: F811
    """Live: a recorded source's claim carried through ``rights_claim`` into a real import, then the real CLI grant."""
    from rplat.data import source_ingest as ingest

    home.mkdir(parents=True, exist_ok=True)
    claim = rights_claim(
        Rights(provenance="station_capture", license="internal", restrictions=("no_export:lerobot,rlds",)),
        origin="session:ses_x",
    )
    e = source_ep()
    e = type(e)(source=e.source, frames=e.frames, action_names=e.action_names, task=e.task, rights=claim)
    ingest.import_sessions(
        [e],
        ingest.Target(LOCAL, new_id("sta"), new_id("snap"), "ab" * 32, home),
        {"provenance": "rplat:recorded"},
        Index(home / "index"),
        nominal_hz=HZ,
    )
    (got,) = Index(home / "index").episodes()
    assert got.rights.restrictions == ("no_export:lerobot,rlds",)
    for fmt, code in (("rlds", 1), ("lerobot", 1), ("gr00t", 0)):
        c, out = run("data", "allow-export", got.id, fmt)
        assert c == code, (fmt, out)
        if code:
            assert "rights restrict exports (no_export:lerobot,rlds)" in out, out


# ---------------------------------------------------------------- F2: anything outside plain ASCII fails closed


#: Restrictions the live lane exported on 0361957 (and near them): each forbids every format now.
FOREIGN_RESTRICTIONS = [
    "no_exp0rt",
    "no_exp0rt:*",
    "no_éxport",
    "no_éxport",
    "no_ᴇxport",
    "ꓠꓳ_ꓰꓫꓑꓳꓣꓔ",
    "no_e×port",
    "研究のみ",
    "no_export:ｌｅｒｏｂｏｔ,rlds⁣x",
]


@pytest.mark.parametrize("res", FOREIGN_RESTRICTIONS, ids=repr)
def test_a_restriction_outside_plain_ascii_or_with_a_digit_look_alike_forbids_every_format(res):
    assert _refused(_ep(restrictions=(res,))) == dict.fromkeys(FORMATS, True)


#: Licences the live lane exported on 0361957 (and near them): each names no licence now.
FOREIGN_LICENCES = [
    "N0NE",
    "ɴᴏɴᴇ",
    "ꓠꓳꓠꓰ",
    "noné",
    "noné",
    "nu11",
    "0ther",
    "n/4",
    "7bd",
    "N٠NE",
    "社内ライセンス",
    "Лицензия",
    "MITᴀ",
]


@pytest.mark.parametrize("lic", FOREIGN_LICENCES, ids=repr)
def test_a_licence_with_a_letter_outside_ascii_or_a_digit_look_alike_is_unclear(lic):
    assert clean_license(lic) is None
    for fmt in FORMATS:
        assert R.export_rights_problem(_ep(license=lic), fmt) == f"rights are unknown (license is {lic!r})"


@pytest.mark.parametrize(
    "lic", ["Café Licence", "José-1.0", "MIT", "Apache-2.0", "CC0-1.0", "GPL-3.0", "BSD-3-Clause"], ids=repr
)
def test_an_accent_or_a_real_version_number_leaves_a_licence_clear(lic):
    assert clean_license(lic) == lic
    assert R.export_rights_problem(_ep(license=lic), "lerobot") is None


@pytest.mark.parametrize("lic", ["N0NE", "noné", "ɴᴏɴᴇ"], ids=repr)
def test_a_person_cannot_decide_a_look_alike_licence(home, lic):  # noqa: F811
    world, (eid,) = captured(home)
    before = world.index.license_row(eid)
    code, out = run("data", "license", eid, lic)
    assert code == 2 and "is not a clear licence" in out, out
    assert world.index.license_row(eid) == before


@pytest.mark.parametrize("who", ["provenance", "owner", "consent"])
@pytest.mark.parametrize("v", ["N0NE", "noné", "n/4", "nu11"], ids=repr)
def test_a_provenance_owner_or_consent_naming_nothing_with_a_look_alike_refuses(who, v):
    assert R.export_rights_problem(_ep(**{who: v}), "lerobot") == f"rights are unknown ({who} is {v!r})"


@pytest.mark.parametrize("mark", ["l1cense_unkn0wn", "LICENSE_C0NFLICT", "licensé_unknown"], ids=repr)
def test_a_mark_spelled_with_a_digit_or_an_accent_is_a_mark_and_a_decision_clears_it(mark):
    e = _ep(license="MIT", restrictions=(mark,))
    assert R.marks_problem(e) is not None
    decided = _decided(
        e,
        [
            {
                "workspace_id": e.workspace_id,
                "session_id": e.session_id,
                "episode_id": e.id,
                "key": "license",
                "value": "internal",
                "member_id": "mem_admin",
                "time_ns": 5,
            }
        ],
    )
    assert decided.rights.restrictions == ()


@pytest.mark.parametrize("res", ["ʟɪᴄᴇɴsᴇ_ᴜɴᴋɴᴏᴡɴ", "ꓡꓲꓚꓰꓠꓢꓰ_ꓴꓠꓗꓠꓳꓪꓠ", "研究のみ"], ids=repr)
def test_a_restriction_rplat_cannot_read_may_be_a_mark_and_refuses_use_until_a_decision(res):
    e = _ep(license=None, restrictions=(res,))
    why = R.marks_problem(e)
    assert why is not None and "cannot read" in why
    assert R.marks_problem(e, decided=True) is None
    # a decision keeps it on the copy: it may be an export restriction too, and still forbids every format
    decided = _decided(
        e,
        [
            {
                "workspace_id": e.workspace_id,
                "session_id": e.session_id,
                "episode_id": e.id,
                "key": "license",
                "value": "internal",
                "member_id": "mem_admin",
                "time_ns": 5,
            }
        ],
    )
    assert decided.rights.restrictions == (res,)
    assert all(R._forbids_export(res, f) for f in FORMATS)


def test_a_restriction_rplat_cannot_read_refuses_training_until_a_recorded_decision(tmp_path):
    from export_helpers import decide_license

    world = World(tmp_path / "w")
    (eid,) = world.add([EpSpec(lead=2, move=4, trail=2)], name="s0")
    _set_rights(world, eid, license=None, restrictions=("ʟɪᴄᴇɴsᴇ_ᴜɴᴋɴᴏᴡɴ",))
    world.ds.refresh()
    why = R.licence_problem(world.ds, eid)
    assert why is not None and "cannot read" in why
    side_door_license(world.index, eid, "internal", member_id="mem_someone")  # a row with no record: no decision
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is not None
    decide_license(world.index, world.platform.meta, eid, "internal")
    world.ds.refresh()
    assert R.licence_problem(world.ds, eid) is None
    assert R.export_rights_problem(world.index.episode(eid), "gr00t") is not None


@pytest.mark.parametrize("res", ["no_exp0rt", "ꓠꓳ_ꓰꓫꓑꓳꓣꓔ", "no_e×port", "no_ᴇxport", "no_éxport"], ids=repr)
def test_the_live_lane_restrictions_refuse_the_grant_and_the_export(home, tmp_path, res):  # noqa: F811
    world, (eid,) = captured(home)  # licence decided: the restriction alone refuses
    _set_rights(world, eid, restrictions=(res,))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    needle = f"rights restrict exports ({res})"
    assert gcode == 1 and needle in gout, gout
    assert ecode == 1 and needle in eout and not (tmp_path / "o").exists(), eout


@pytest.mark.parametrize("lic", ["N0NE", "noné", "ɴᴏɴᴇ", "ꓠꓳꓠꓰ"], ids=repr)
def test_the_live_lane_licences_refuse_the_grant_and_the_export(home, tmp_path, lic):  # noqa: F811
    from export_helpers import pattern_specs

    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")  # no licence row: the stated licence stands
    _set_rights(world, eid, license=lic)
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    needle = f"rights are unknown (license is {lic!r})"
    assert gcode == 1 and needle in gout, gout
    assert ecode == 1 and needle in eout and not (tmp_path / "o").exists(), eout


# ---------------------------------------------------------------- F3: a shared read is stale after any rights row


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path / "w")
    ids = w.add([EpSpec(lead=2, move=4, trail=2), EpSpec(lead=2, move=4, trail=2)], name="s0")
    allow(w, ids, ("lerobot",), license="internal")
    w.rev = w.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    w.eid = w.rev.episode_ids[0]
    w.root = w.ds.episode(w.eid).derived_from
    assert w.root
    return w


def test_a_shared_read_never_allows_past_a_licence_row_with_the_same_value_written_after_it(world):
    """The Grok and live probe: a licence row past ``add_label`` naming the decided value and a member leaves the
    overlay copy equal, so 0361957 kept the shared read and allowed. The row has no recorded decision."""
    read = R.RightsRead(world.ds)
    held = R.revision_copies(world.ds, read)
    assert export_decision(world.ds, world.eid, "lerobot", read)["allowed"]
    assert R.licence_problem(world.ds, world.eid, read) is None
    assert R.export_problem(world.ds, world.eid, "lerobot", held, read) is None
    side_door_license(world.index, world.root, "internal", member_id="mem_someone")
    world.ds.refresh()
    fresh = export_decision(world.ds, world.eid, "lerobot")
    assert not fresh["allowed"] and "has no recorded decision" in fresh["reason"]
    shared = export_decision(world.ds, world.eid, "lerobot", read)
    assert shared["allowed"] is False and shared["reason"] == fresh["reason"]
    assert R.licence_problem(world.ds, world.eid, read) == R.licence_problem(world.ds, world.eid) is not None
    assert R.export_problem(world.ds, world.eid, "lerobot", held, read) is not None


@pytest.mark.parametrize("key", ["label", "outcome", "allowed_export"])
def test_any_row_of_any_kind_makes_a_shared_read_stale(world, key):
    read = R.RightsRead(world.ds)
    read.index_episode(world.root)
    assert not read.stale()
    value = {"label": "x", "outcome": "success", "allowed_export": "gr00t"}[key]
    if key == "allowed_export":  # a grant is an Admin's (R2)
        grant_export(world.index, world.platform.meta, world.root, value)
    else:
        world.index.add_label(world.root, key, value)
    assert read.stale()


def test_a_read_nobody_wrote_after_stays_one_read(world, monkeypatch):
    """No write meanwhile: the shared read is never stale and the index is read once for every episode."""
    n = {"snap": 0}
    real = Index.snapshot

    def counting(self, *a, **k):
        n["snap"] += 1
        return real(self, *a, **k)

    read = R.RightsRead(world.ds)
    monkeypatch.setattr(Index, "snapshot", counting)
    for eid in world.rev.episode_ids:
        assert R.licence_problem(world.ds, eid, read) is None
    assert n["snap"] == 1 and not read.stale()


def test_a_stale_read_decides_again_from_a_fresh_read_but_a_refusal_stands(world):
    read = R.RightsRead(world.ds)
    read.index_episode(world.root)  # the read takes its tables now
    _set_rights(world, world.root, restrictions=("no_export",))  # a new generation: the read is stale
    world.ds.refresh()
    assert R.RightsRead(world.ds).index_episode(world.root).rights.restrictions == ("no_export",)
    # the stale read still sees no restriction, but the allow is decided again from a fresh read
    assert read.index_episode(world.root).rights.restrictions == ()
    assert read.stale()
    held = R.revision_copies(world.ds)
    assert R.export_problem(world.ds, world.eid, "lerobot", held, read) is not None


def test_an_index_that_cannot_name_its_generation_is_always_stale(world):
    class NoGeneration:
        def __init__(self, idx):
            self.idx = idx

        def __getattr__(self, name):
            if name == "generation":
                raise AttributeError(name)
            return getattr(self.idx, name)

    class DS:
        index = NoGeneration(world.index)
        meta = world.ds.meta

    read = R.RightsRead(DS())
    read.index_episode(world.root)
    assert read.stale()
