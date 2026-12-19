"""CHI-1063: more spellings of "no licence" and "no export", read by the one shared rule.

After CHI-1030 these still exported on main: the restrictions ``no_export:lerobot,rlds`` (a list), ``no_export:*``,
``no_export:all``, ``no-export``, ``NO EXPORT`` and ``noexport``; the licences ``nоne`` (Cyrillic ``о``), ``n.a.``,
``tbd`` and SPDX ``NOASSERTION``. The index refused only plain-case ``unknown``, ``unspecified`` and ``undecided``
in a raw file. Now ``rplat.data.rights.rights_key`` compares every rights word (width, case, invisible characters,
look-alike letters from Cyrillic and Greek, and punctuation do not count), a licence mixing Latin with those
alphabets is unclear, and an export restriction rplat cannot read forbids every format: an unknown spelling never
allows an export.
"""

import pytest
from test_chi1017_allow_export import _set_rights, captured, run
from test_chi1030_unclear_rights import _grant_then_export, home  # noqa: F401  (home: the plain local home fixture)

from rplat.data import rights as R
from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN, SessionError, _decided, _episode_rights, clean_license
from rplat.schema import Episode, Rights
from rplat.schema.ids import new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL

FORMATS = ("lerobot", "gr00t", "rlds")

#: Licences that name no licence, spelled as the ticket found them and near them. Each refuses every export.
UNCLEAR = [
    "nоne",  # Cyrillic o
    "ΝΟΝΕ",  # Greek capitals: NONE
    "n.a.",
    "N.A.",
    "n-a",
    "n_a",
    "tbd",
    "TBD",
    " T.B.D. ",
    "tba",
    "todo",
    "pending",
    "NOASSERTION",
    "NoAssertion",
    "not applicable",
    "Not Specified",
    "no license",
    "No-Licence",
    "nil",
    "missing",
    "undefined",
    "?",
    "-",
    "...",
    "unknоwn",
    "N/А",  # look-alike letters inside a word of the set
    "MIТ",  # Latin MI with a Cyrillic T: passes for MIT
    "аpache-2.0",  # Cyrillic a: passes for apache-2.0
]
#: Licences that stay clear: real names, a name that only starts like a word of the set, one in another script.
CLEAR = [
    "MIT",
    "Apache-2.0",
    "cc-by-4.0",
    "GPL-3.0-or-later",
    "Unlicense",
    "nonexclusive",
    "other-commercial",
    "none-such",
]

#: Restrictions that forbid every format.
EVERY_FORMAT = [
    "no_export:*",
    "no_export:all",
    "no-export",
    "NO EXPORT",
    "noexport",
    "No.Export",
    "no_export:lerobot;rlds",
    "no_export:lerobot,",
    "no_export:lerobot,*",
    "no_export:lerobot,rlds,mp4",
    "no_exportlerobot",
    "export:no",
    "do_not_export",
    "not-for-export",
    "EXPORT_FORBIDDEN",
]
#: Restrictions with a letter outside ASCII: unreadable, so they forbid every format and may be a mark (round 1).
FOREIGN_RESTRICTIONS = ["nо_export", "no_expo\u0433t", "research_\u043enly"]
#: Restrictions that name formats: (restriction, the formats it forbids).
SOME_FORMATS = [
    ("no_export:lerobot,rlds", ("lerobot", "rlds")),
    ("NO-EXPORT: LeRobot , GR00T", ("gr00t", "lerobot")),
    ("no export:rlds", ("rlds",)),
    ("no_export:le robot", ("lerobot",)),
]
#: Restrictions that do not speak of exports: every format is left alone.
NOT_EXPORT = ["research_only", "no_train", "Research Only"]
#: The two B12 marks with a hyphen or a space: still marks.
MARKS = ["license-unknown", "LICENSE UNKNOWN", "License.Conflict", "licenѕe_unknown"]


def _ep(**rights) -> Episode:
    return Episode(
        workspace_id=new_id("ws"),
        session_id=new_id("ses"),
        station_id=new_id("sta"),
        index=0,
        rights=Rights(**({"license": "internal"} | rights)),
    )


# ---------------------------------------------------------------- licences


@pytest.mark.parametrize("lic", UNCLEAR, ids=repr)
def test_every_new_unclear_spelling_is_no_licence_and_refuses_every_export(lic):
    assert clean_license(lic) is None
    for fmt in FORMATS:
        assert R.export_rights_problem(_ep(license=lic), fmt) == f"rights are unknown (license is {lic!r})"


@pytest.mark.parametrize("lic", CLEAR, ids=repr)
def test_a_clear_licence_stays_clear(lic):
    assert clean_license(lic) == lic.strip()
    assert R.export_rights_problem(_ep(license=lic), "lerobot") is None


@pytest.mark.parametrize("lic", ["tbd", "NOASSERTION", "n.a.", "nоne"], ids=repr)
def test_a_person_cannot_decide_an_unclear_spelling(home, lic):  # noqa: F811
    from dataset_helpers import World
    from export_helpers import pattern_specs

    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    code, out = run("data", "license", eid, lic)
    assert code == 2 and "is not a clear licence" in out, out
    assert world.index.license_row(eid) is None


def test_a_stored_row_naming_a_look_alike_is_no_decision():
    """A licence row (any writer) naming a look-alike reads as no decision: the licence is unknown, marked."""
    ep = Episode(workspace_id=LOCAL, session_id=new_id("ses"), station_id=new_id("sta"), index=0)
    row = {
        "workspace_id": LOCAL,
        "session_id": ep.session_id,
        "episode_id": ep.id,
        "key": "license",
        "value": "nоne",
        "member_id": "mem_someone",
        "time_ns": 5,
    }
    got = _decided(ep, [row])
    assert got.rights.license is None and LICENSE_UNKNOWN in got.rights.restrictions


@pytest.mark.parametrize("who", ["provenance", "owner", "consent"])
@pytest.mark.parametrize("v", ["n/a", "none", "N.A.", "ｕｎｋｎｏｗｎ", "tbd", " ? "], ids=repr)
def test_a_provenance_owner_or_consent_naming_nothing_refuses(who, v):
    assert R.export_rights_problem(_ep(**{who: v}), "lerobot") == f"rights are unknown ({who} is {v!r})"


#: Grok self-check: wholly Cyrillic look-alikes (no Latin letter at all), with letters the first table lacked
#: (``п`` for n, ``и`` for u, ``г`` for r).
PE, I_U = "\u043f", "\u0438"
CYR_NONE = PE + "\u043e" + PE + "\u0435"  # none
CYR_NA = PE + "/\u0430"  # n/a
CYR_UNKNOWN = I_U + PE + "\u043a" + PE + "\u043e\u051d" + PE  # unknown
CYR_NO_EXPORT = PE + "\u043e\u0435\u0445\u0440\u043e\u0433\u0442"  # noexport
CYR_MARK = "\u04cf\u0456\u0441\u0435" + PE + "\u0455\u0435" + I_U + PE + "\u043a" + PE + "\u043e\u051d" + PE


@pytest.mark.parametrize(
    "lic",
    [
        CYR_NONE,
        CYR_NA,
        CYR_UNKNOWN,
        "\u041b\u0438\u0446\u0435\u043d\u0437\u0438\u044f",
        "\u0391\u0394\u0395\u0399\u0391",
    ],
    ids=repr,
)
def test_a_licence_with_a_letter_of_a_look_alike_alphabet_is_unclear(lic):
    """Not every look-alike is in the table, so a licence written in Cyrillic or Greek at all is unclear: a person
    names it in Latin letters or a script with no look-alikes."""
    assert clean_license(lic) is None
    assert R.export_rights_problem(_ep(license=lic), "lerobot") == f"rights are unknown (license is {lic!r})"


@pytest.mark.parametrize("res", [CYR_NO_EXPORT, CYR_MARK, "\u0442\u043e\u043b\u044c\u043a\u043e"], ids=repr)
def test_a_restriction_with_a_letter_of_a_look_alike_alphabet_forbids_every_format(res):
    for fmt in FORMATS:
        assert R.export_rights_problem(_ep(restrictions=(res,)), fmt) is not None, fmt


@pytest.mark.parametrize("who", ["provenance", "owner", "consent"])
@pytest.mark.parametrize("v", [CYR_NONE, CYR_NA, CYR_UNKNOWN], ids=repr)
def test_a_wholly_cyrillic_look_alike_of_nothing_refuses(who, v):
    assert R.export_rights_problem(_ep(**{who: v}), "lerobot") == f"rights are unknown ({who} is {v!r})"


def test_the_index_refuses_a_wholly_cyrillic_unknown():
    with pytest.raises(SessionError, match="license must be non-blank text"):
        _episode_rights({"license": CYR_UNKNOWN}, "sim", "sim", "ep_x")


def test_an_owner_written_in_cyrillic_is_not_refused_for_it():
    assert R.export_rights_problem(_ep(owner="\u0418\u0432\u0430\u043d"), "lerobot") is None


def test_an_owner_whose_name_mixes_alphabets_is_not_refused_for_it():
    assert R.export_rights_problem(_ep(owner="Lab \u041c\u043e\u0441\u043a\u0432\u0430"), "lerobot") is None


def test_the_capture_default_and_generated_rights_still_export():
    assert R.export_rights_problem(_ep(), "lerobot") is None  # station_capture, no owner, no consent
    assert (
        R.export_rights_problem(
            _ep(provenance="sim:twin:t:scene:s:generator:g", owner="rplat", consent="sim-generated"), "lerobot"
        )
        is None
    )


# ---------------------------------------------------------------- restrictions


@pytest.mark.parametrize("res", EVERY_FORMAT, ids=repr)
def test_an_export_restriction_rplat_cannot_read_forbids_every_format(res):
    for fmt in FORMATS:
        assert R.export_rights_problem(_ep(restrictions=(res,)), fmt) == f"rights restrict exports ({res})", fmt


@pytest.mark.parametrize("res", FOREIGN_RESTRICTIONS, ids=repr)
def test_a_restriction_with_a_letter_outside_ascii_forbids_every_format(res):
    for fmt in FORMATS:
        assert "has letters rplat cannot read" in R.export_rights_problem(_ep(restrictions=(res,)), fmt), fmt


@pytest.mark.parametrize(("res", "forbidden"), SOME_FORMATS, ids=repr)
def test_a_list_of_formats_forbids_each_of_them_and_no_other(res, forbidden):
    for fmt in FORMATS:
        why = R.export_rights_problem(_ep(restrictions=(res,)), fmt)
        assert why == (f"rights restrict exports ({res})" if fmt in forbidden else None), fmt


@pytest.mark.parametrize("res", NOT_EXPORT, ids=repr)
def test_a_restriction_about_something_else_leaves_exports_alone(res):
    for fmt in FORMATS:
        assert R.export_rights_problem(_ep(restrictions=(res,)), fmt) is None


@pytest.mark.parametrize("mark", MARKS, ids=repr)
def test_a_mark_with_a_hyphen_or_a_space_is_a_mark_and_a_decision_clears_it(mark):
    e = _ep(license="MIT", restrictions=(mark,))
    assert R.marks_problem(e) is not None and R.export_rights_problem(e, "lerobot") == R.marks_problem(e)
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
    assert decided.rights.restrictions == () and decided.rights.license == "internal"
    assert R.is_restriction(mark, LICENSE_UNKNOWN) or R.is_restriction(mark, LICENSE_CONFLICT)


# ---------------------------------------------------------------- the index reads raw files with the same key


@pytest.mark.parametrize(
    "v",
    ["UNKNOWN", " Unknown ", "Un specified", "UNDECIDED", "ｕｎｋｎｏｗｎ", "unknоwn", "un-known", "unknown​"],
    ids=repr,
)
@pytest.mark.parametrize("key", ["license", "provenance", "owner", "consent"])
def test_the_index_refuses_any_spelling_of_an_unknown_stated_right(key, v):
    with pytest.raises(SessionError, match=f"{key} must be non-blank text"):
        _episode_rights({key: v}, "sim", "sim", "ep_x")


def test_the_index_still_takes_a_clear_stated_right():
    r = _episode_rights({"license": " MIT ", "owner": "lab"}, "sim", "sim", "ep_x")
    assert r.license == "MIT" and r.owner == "lab"


# ---------------------------------------------------------------- live: the grant and the export refuse, one rule


@pytest.mark.parametrize("lic", ["nоne", "n.a.", "tbd", "NOASSERTION"], ids=repr)
def test_an_unclear_licence_refuses_the_grant_and_the_export(home, tmp_path, lic):  # noqa: F811
    from dataset_helpers import World
    from export_helpers import pattern_specs

    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license=lic)
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 1 and f"rights are unknown (license is {lic!r})" in gout, gout
    assert ecode == 1 and f"rights are unknown (license is {lic!r})" in eout and not (tmp_path / "o").exists(), eout


@pytest.mark.parametrize(
    "res", ["no_export:lerobot,rlds", "no_export:*", "no_export:all", "no-export", "NO EXPORT", "noexport"], ids=repr
)
def test_every_restriction_the_ticket_names_refuses_the_grant_and_the_export(home, tmp_path, res):  # noqa: F811
    world, (eid,) = captured(home)
    _set_rights(world, eid, restrictions=(res,))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 1 and f"rights restrict exports ({res})" in gout, gout
    assert ecode == 1 and f"rights restrict exports ({res})" in eout and not (tmp_path / "o").exists(), eout


def test_a_list_naming_other_formats_still_grants_and_exports_lerobot(home, tmp_path):  # noqa: F811
    world, (eid,) = captured(home)
    _set_rights(world, eid, restrictions=("no_export:gr00t,rlds",))
    world.ds.refresh()
    gcode, gout, ecode, eout = _grant_then_export(world, tmp_path, eid)
    assert gcode == 0 and ecode == 0 and (tmp_path / "o/meta/info.json").is_file(), (gout, eout)
