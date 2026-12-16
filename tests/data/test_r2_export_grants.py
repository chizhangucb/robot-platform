"""R2: export grants and decision records (CHI-1122 item 1, CHI-1067, CHI-1031).

1. ``Index.add_label(..., "allowed_export", ...)`` granted an export with no ``rights:decide`` check and no rights
   check beyond the marks: an Engineer, an agent, a removed member or no member at all could turn an export on, and an
   ``n/a`` licence was granted. It is now ``decide_export``'s grant, with every check of it and its record.
2. The grant walked up from the granted episode only, while the export of a revision walks up from the derived copy
   it holds: a held ``trim_idle`` copy written before the licence decision was granted, then refused at export, and
   the refusal's advice (revise the episode again) did not clear it. The grant now checks held copies derived from
   the granted episode, and the advice names the revision whose recipe rewrites that copy.
3. Any past licence decision cleared a copied licence: after MIT and then internal, an old copy saying MIT exported
   beside an index saying internal. Only the decision that stands counts.
4. ``rplat data allow-export`` said a revise of the episodes reaches older revisions; not for a derived copy.
5. A record that does not check out names how to recover; audit and lineage list a withdrawal record with no row.
6. The export's check reads the index once per decision, not once per episode of the chain.
"""
# ruff: noqa: F811  (the fixtures home and world are imported by name)
import json

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import admin_of, decide_license, grant_export, pattern_specs, side_door_grant
from test_b12_round4_local_owner import owners, people  # noqa: F401  (people fixture)
from test_chi1017_allow_export import _set_rights, captured, export_rows, home, run  # noqa: F401  (home fixture)
from test_r3_rights_permission import world  # noqa: F401  (fixture)

from rplat.api.auth import ADMIN, ENGINEER
from rplat.data import index as R_index
from rplat.data import rights as R
from rplat.data.export import export_decision
from rplat.data.index import (
    EXPORT_DECIDED,
    EXPORT_WITHDRAWN,
    Index,
    LabelRefused,
    RightsRefused,
    export_decision_event,
)
from rplat.data.revision import Datasets, export_permissions, render_exports
from rplat.schema import Episode, Event
from rplat.schema.ids import derived_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL


def _state(idx, meta):
    return ([r for r in idx.rows("label") if r["key"] in ("allowed_export", EXPORT_WITHDRAWN)],
            meta.find(Event, type=EXPORT_DECIDED))


def _decided(w, ep, lic="mit"):
    w.idx.add_label(ep, "license", lic, member_id=w.alice, meta=w.meta)


# ---------------------------------------------------------------- 1. the add_label side door (CHI-1122 item 1)


@pytest.mark.parametrize("who", ["eve", "agent", "removed", "none", "blank", "dora"])
def test_add_label_allowed_export_is_refused_to_anyone_but_a_decider(world, who):  # noqa: F811
    """On main every one of these recorded the grant and the export allowed it (the R3 live probe)."""
    w = world
    _decided(w, w.ep_a)
    member = {"eve": w.eve, "none": None, "blank": "  ", "dora": w.dora}.get(who)
    if who == "agent":
        alice_tok = w.access.login.complete_email_link(w.access.login.start_email_link("alice@example.com"),
                                                       w.access.login.inbox("alice@example.com")).token
        member = w.access.add_agent(alice_tok, w.a, display_name="bot", roles=[ENGINEER])["member_id"]
    if who == "removed":
        alice_tok = w.access.login.complete_email_link(w.access.login.start_email_link("alice@example.com"),
                                                       w.access.login.inbox("alice@example.com")).token
        member = w.access.add_member(alice_tok, w.a, email="frank@example.com", roles=[ADMIN])["member_id"]
        w.access.remove_member(alice_tok, w.a, member)
    before = _state(w.idx, w.meta)
    with pytest.raises(RightsRefused):
        w.idx.add_label(w.ep_a, "allowed_export", "lerobot", member_id=member, meta=w.meta)
    assert _state(w.idx, w.meta) == before
    assert "lerobot" not in w.idx.episode(w.ep_a).allowed_exports


def test_add_label_allowed_export_by_an_admin_is_a_recorded_decision(world):  # noqa: F811
    w = world
    _decided(w, w.ep_a)
    w.idx.add_label(w.ep_a, "allowed_export", "lerobot", member_id=w.alice, meta=w.meta)
    (row,), (ev,) = _state(w.idx, w.meta)
    assert (row["member_id"], row["value"]) == (w.alice, "lerobot")
    assert dict(ev.data) == {"episode_id": w.ep_a, "format": "lerobot", "action": "allowed", "member_id": w.alice,
                             "time_ns": row["time_ns"]}
    assert "lerobot" in w.idx.episode(w.ep_a).allowed_exports


def test_add_label_allowed_export_runs_the_exports_rights_checks(world):  # noqa: F811
    """Main checked the marks only: a licence the export refuses (``n/a``) was granted."""
    w = world
    with pytest.raises(RightsRefused, match="license_unknown"):  # nobody decided the import's licence
        w.idx.add_label(w.ep_a, "allowed_export", "lerobot", member_id=w.alice, meta=w.meta)
    _decided(w, w.ep_a)
    with w.idx._locked():  # rights a raw file can state: n/a is indexed (only unknown words are refused there)
        snap = w.idx.snapshot(("episode", "label"))
        for r in snap["episode"]:
            if r["episode_id"] == w.ep_a:
                ep = Episode.model_validate_json(r["record_json"])
                r["record_json"] = ep.model_copy(update={"rights": ep.rights.model_copy(
                    update={"license": "n/a", "restrictions": ()})}).model_dump_json()
        w.idx._commit({"episode": snap["episode"],  # the claim stands alone: no licence row over it
                       "label": [r for r in snap["label"] if r["key"] != "license"]})
    before = _state(w.idx, w.meta)
    with pytest.raises(RightsRefused, match=r"rights are unknown \(license is 'n/a'\)"):
        w.idx.add_label(w.ep_a, "allowed_export", "lerobot", member_id=w.alice, meta=w.meta)
    assert _state(w.idx, w.meta) == before


def test_add_label_allowed_export_takes_only_a_real_format(world):  # noqa: F811
    w = world
    _decided(w, w.ep_a)
    with pytest.raises(ValueError, match="unknown export format 'lerobot_v3'"):
        w.idx.add_label(w.ep_a, "allowed_export", "lerobot_v3", member_id=w.alice, meta=w.meta)
    assert _state(w.idx, w.meta) == ([], [])


def test_attach_label_and_label_committed_take_the_same_path(tmp_path):
    """The station's label helper writes any key through ``label_committed``: an ``allowed_export`` there is a grant
    with no member, which outside the local owner's home is refused."""
    from rplat.station.collect import attach_label

    w = World(tmp_path / "w")
    (eid,) = w.add(pattern_specs(1), name="s0")
    with pytest.raises(RightsRefused, match="no member was named"):
        attach_label(w.index, eid, "allowed_export", "lerobot")
    with pytest.raises(RightsRefused, match="no member was named"):
        w.index.label_committed(eid, "allowed_export", "lerobot")
    assert _state(w.index, w.platform.meta) == ([], [])
    with w.index._locked():
        w.index._commit({"session": [{**r, "sealed": False} for r in w.index.rows("session")]})
    with pytest.raises(LabelRefused, match="not sealed"):  # the committed check still runs first
        w.index.label_committed(eid, "allowed_export", "lerobot")


def test_the_local_owner_grants_through_add_label_with_a_record(home):  # noqa: F811
    """On a plain local home ``add_label`` with no member is the local owner's grant, recorded as one (main wrote a
    row naming no member and no record)."""
    world, (eid,) = captured(home)
    world.index.add_label(eid, "allowed_export", "lerobot")
    (row,) = export_rows(world, eid)
    assert row["member_id"] and row["member_id"].startswith("mem_")
    (ev,) = world.platform.meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)
    assert ev.data["member_id"] == row["member_id"] and ev.data["time_ns"] == row["time_ns"]


def test_a_grant_before_the_licence_is_refused_as_the_cli_refuses_it(home):  # noqa: F811
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    with pytest.raises(RightsRefused, match="license is None"):
        world.index.add_label(eid, "allowed_export", "lerobot")
    assert export_rows(world, eid) == []


# ---------------------------------------------------------------- 2. the grant reads held derived copies (CHI-1067)


def _trimmed(home, stated=None):
    """A captured episode with still frames to trim, a revision deriving a trim_idle copy of it before anyone
    decided its licence, then the licence decided. ``stated``: the licence the raw claimed (``n/a`` names none)."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add([EpSpec(lead=3, move=6, trail=3)], name="s0")
    if stated is not None:
        _set_rights(world, eid, license=stated, restrictions=())
    world.ds.refresh()
    steps = [{"step": "trim_idle"}, {"step": "curate"}]
    old = world.revise(steps).revision
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    (held,) = old.episode_ids
    assert held != eid and world.platform.meta.get(Episode, held).derived_from == eid
    return world, eid, old, held, steps


def test_a_grant_is_refused_while_a_held_derived_copy_predates_the_licence(home, tmp_path):  # noqa: F811
    """On main the grant said allowed and the export of the old revision then refused; and the advice said to revise
    the episode again, which leaves a derived copy as it is."""
    world, eid, old, held, steps = _trimmed(home)
    world.revise([{"step": "curate"}])  # rewrites the captured episode's copy, not the derived one
    world.ds.refresh()
    before = (export_rows(world, eid), world.platform.meta.find(Event, type=EXPORT_DECIDED))
    code, out = run("data", "allow-export", eid, "lerobot")  # main: allowed, and the export of old then refused
    recipe = out.partition("the recipe of revision ")[2].partition(" (")[0]  # every revision holding the copy
    assert code == 1 and held in out and old.id in recipe.split(", "), out
    assert "only the revise that derives it writes it again" in out, out
    assert (export_rows(world, eid), world.platform.meta.find(Event, type=EXPORT_DECIDED)) == before
    world.revise(steps)  # the advice: that revision's own recipe, which rewrites the derived copy
    world.ds.refresh()
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.revise(steps)
    world.ds.refresh()
    code, out = run("export", "lerobot", old.id, "--out", str(tmp_path / "old"), "--raw-dir", str(home))
    assert code == 0, out  # one copy per episode: the old revision exports too


def test_the_export_refusal_of_a_stale_derived_copy_names_the_recipe(home):
    """Main said to decide the licence (decided already) and, for a marked copy, to revise the episode again."""
    world, eid, old, held, _ = _trimmed(home)
    (copy,) = [c for s, c in R.RightsRead(world.ds).versions(held) if s == "meta"]
    _, why = R.copy_export_checks(world.ds, "meta", copy, "lerobot")
    recipe = why.partition("the recipe of revision ")[2].partition(" (")[0] if why else ""
    assert old.id in recipe.split(", ") and "before the licence decision 'internal'" in why, why
    assert "run rplat data revise again with the episode" not in why, why


# ---------------------------------------------------------------- 3. only the decision that stands (CHI-1067)


@pytest.mark.parametrize("mark", [(), ("LICENSE_UNKNOWN",)], ids=["plain", "odd-case mark"])
def test_a_copy_naming_a_superseded_decision_is_refused(home, tmp_path, mark):  # noqa: F811
    """Main exported the old copy (MIT, with an odd-case mark beside it too) beside an index saying internal, and the
    manifest listed both licences."""
    world, (eid,) = captured(home)  # decided internal by the CLI
    assert run("data", "license", eid, "mit")[0] == 0
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    old = world.revise([{"step": "curate"}]).revision
    if mark:  # the copy an older revise left: an odd-case mark kept beside the decided licence
        ep = world.platform.meta.get(Episode, eid)
        world.platform.meta.put(ep.model_copy(update={"rights": ep.rights.model_copy(update={"restrictions": mark})}))
    assert export_decision(world.ds, eid, "lerobot")["allowed"]
    assert run("data", "license", eid, "internal")[0] == 0  # the decision that stands now
    world.ds.refresh()
    d = export_decision(world.ds, eid, "lerobot")
    assert not d["allowed"] and "'internal'" in d["reason"] and "run rplat data revise again with" in d["reason"], d
    code, out = run("export", "lerobot", old.id, "--out", str(tmp_path / "o"), "--raw-dir", str(home))
    assert code == 1 and not (tmp_path / "o").exists(), out
    world.revise([{"step": "curate"}])  # the advice works
    world.ds.refresh()
    assert export_decision(world.ds, eid, "lerobot")["allowed"]


def test_the_raw_claim_still_stands_with_no_decision(home):  # noqa: F811
    """Unchanged: with no licence row at all, a copy carrying the licence the raw file claims needs no record."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    _set_rights(world, eid, license="internal")
    world.ds.refresh()
    world.revise([{"step": "curate"}])
    assert R.licence_problem(world.ds, eid) is None


# ---------------------------------------------------------------- 4. the CLI hint for derived revisions (CHI-1031)


def test_the_grant_hint_names_the_recipe_for_a_derived_copy(home):  # noqa: F811
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add([EpSpec(lead=3, move=6, trail=3)], name="s0")
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    trimmed = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    plain = world.revise([{"step": "curate"}]).revision
    code, out = run("--json", "data", "allow-export", eid, "lerobot")
    assert code == 0, out
    d = json.loads(out)
    assert trimmed.id in d["rerun_recipe_of"] and plain.id not in d["rerun_recipe_of"], d
    assert set(d["revisions"]) >= {trimmed.id, plain.id}, d
    code, out = run("data", "allow-export", eid, "rlds")
    derived = out.split("hold a derived copy")[0].rpartition("Revision(s) ")[2]
    own = out.split("hold the episode's own copy")[0].rpartition("Revision(s) ")[2]
    assert code == 0 and trimmed.id in derived and plain.id in own and plain.id not in derived, out
    assert "own recipe" in out, out


# ---------------------------------------------------------------- 5. bad records and killed withdrawals (CHI-1031)


def test_a_record_that_does_not_check_out_says_how_to_recover(home, tmp_path):  # noqa: F811
    world, (eid,) = captured(home)
    bad = Event(id=derived_id("ev", "forged"), workspace_id=LOCAL, type=EXPORT_DECIDED, episode_id=eid,
                data={"episode_id": eid, "format": "lerobot", "action": "allowed", "member_id": "mem_x", "time_ns": 1})
    world.platform.meta.put(bad)
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 1 and f"deletes event {bad.id}" in out and "backup" in out, out
    world.ds.refresh()
    d = export_decision(world.ds, eid, "rlds")
    assert not d["allowed"] and f"deletes event {bad.id}" in d["reason"], d
    rev = world.revise([{"step": "curate"}]).revision
    lines = render_exports(export_permissions(world.ds, rev))
    assert any(eid in x and "every format refused" in x and bad.id in x for x in lines), lines


def test_audit_and_lineage_list_a_withdrawal_killed_before_its_row(home, monkeypatch):  # noqa: F811
    """A withdrawal killed after its record and before its row refuses the export; main's audit showed allowed."""
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision

    def killed(self, *a, **k):
        raise KeyboardInterrupt

    real = Index._commit
    monkeypatch.setattr(Index, "_commit", killed)
    with pytest.raises(KeyboardInterrupt):
        world.index.decide_export([eid], "lerobot", allow=False)
    monkeypatch.setattr(Index, "_commit", real)  # not undo(): that drops the home fixture's environment too
    world.ds.refresh()
    assert not export_decision(world.ds, eid, "lerobot")["allowed"]
    rows = export_permissions(world.ds, rev)
    assert [(r["action"], r["recorded"]) for r in rows] == [("allowed", "index"), ("withdrawn", "meta store only")]
    for cmd in ("audit", "lineage"):
        code, out = run("data", cmd, rev.id, "--raw-dir", str(home))
        assert "lerobot export withdrawn by" in out and "(meta store only)" in out, (cmd, out)


def test_a_grant_record_with_no_row_is_listed_as_allowing_nothing(home, monkeypatch):  # noqa: F811
    world, (eid,) = captured(home)
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision

    def killed(self, *a, **k):
        raise KeyboardInterrupt

    real = Index._commit
    monkeypatch.setattr(Index, "_commit", killed)
    with pytest.raises(KeyboardInterrupt):
        world.index.decide_export([eid], "lerobot", allow=True)
    monkeypatch.setattr(Index, "_commit", real)  # not undo(): that drops the home fixture's environment too
    rows = export_permissions(world.ds, rev)
    assert [(r["action"], r["recorded"]) for r in rows] == [("allowed", "meta store only, allows nothing")]


# ---------------------------------------------------------------- 6. one read of the index per decision (CHI-1031)


def test_an_export_decision_reads_the_index_once_for_the_whole_chain(home, monkeypatch):  # noqa: F811
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add([EpSpec(lead=3, move=6, trail=3)], name="s0")
    assert run("data", "license", eid, "internal")[0] == 0
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    (held,) = rev.episode_ids
    n = {"snap": 0}
    real = Index.snapshot

    def counting(self, *a, **k):
        n["snap"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(Index, "snapshot", counting)
    d = export_decision(world.ds, held, "lerobot")
    assert d["allowed"] and [c["episode_id"] for c in d["chain"]] == [held, eid], d
    assert n["snap"] == 1  # main: the rights read, then the label table and the episode once per chain element


def test_revision_copies_parses_each_episode_once_for_a_grant(home, monkeypatch):  # noqa: F811
    world, ids = captured(home, n=3)
    world.ds.refresh()
    world.revise([{"step": "curate"}])
    world.revise([{"step": "curate"}])
    ds = Datasets.from_platform(world.platform, index=world.index)
    read = R.RightsRead(ds)
    n = {"parse": 0}
    real = Episode.model_validate_json

    def counting(*a, **k):
        n["parse"] += 1
        return real(*a, **k)

    monkeypatch.setattr(Episode, "model_validate_json", counting)
    held = R.revision_copies(ds, read)
    for i in ids:
        R.export_problem(ds, i, "lerobot", held, read)
    # one parse of each index row and one of each meta copy (the store's read); main parsed each index row twice
    assert held >= set(ids) and n["parse"] == 2 * len(ids), n


# ---------------------------------------------------------------- self-check findings (Grok pass)


def _recipe(why):
    return (why or "").partition("the recipe of revision ")[2].partition(" (")[0].split(", ")


def test_a_derived_copy_stating_no_licence_names_its_recipe_not_a_decision(home):
    """A copy stating a licence that names none (``n/a``), written before the decision: main said to decide the
    licence (decided already, twice deciding changes nothing) for training, export and the grant alike."""
    world, eid, old, held, _ = _trimmed(home, stated="n/a")
    copy = world.platform.meta.get(Episode, held)
    assert copy.rights.license == "n/a"
    undecided, _ = R.copy_export_checks(world.ds, "meta", copy, "lerobot")
    assert old.id in _recipe(undecided) and "before the licence decision 'internal'" in undecided, undecided
    why = R.licence_problem(world.ds, held)
    assert old.id in _recipe(why) and "decides the licence (rplat data license)" not in why, why
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 1 and "a workspace admin decides a licence with rplat data license" not in out, out
    assert "rplat data revise again with" in out, out


def test_the_export_of_a_derived_copy_without_the_format_names_its_recipe(home):
    """The copy carries no grant: main said to allow it and then revise again, and a revise of the episode alone
    leaves a derived copy as it is."""
    world, eid, old, held, steps = _trimmed(home)
    world.revise(steps)  # the derived copy now carries the licence decision, not yet a grant
    world.ds.refresh()
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    d = export_decision(world.ds, held, "lerobot")
    assert not d["allowed"] and "does not allow a lerobot export in the meta" in d["reason"], d
    assert old.id in _recipe(d["reason"]) and "only the revise that derives it" in d["reason"], d


def test_a_batch_withdrawal_that_clashes_on_a_later_episode_records_nothing(home):
    """Main wrote the first episode's withdrawal record and then refused on the second, saying nothing was
    recorded: the record alone refused the first episode's export."""
    world, ids = captured(home, n=2)
    for i in ids:
        assert run("data", "allow-export", i, "lerobot")[0] == 0
    (owner,) = owners(world.platform.meta)
    t = 9_000_000_000_000_000_000
    clash = export_decision_event(LOCAL, ids[1], "lerobot", False, owner.id, t)
    world.platform.meta.put(Event(id=clash.id, workspace_id=LOCAL, type=EXPORT_DECIDED, episode_id=ids[1],
                                  data={**clash.data, "action": "allowed"}))
    before = _state(world.index, world.platform.meta)
    with pytest.raises(ValueError, match="already holds another decision: nothing was recorded"):
        world.index.decide_export(ids, "lerobot", allow=False, meta=world.platform.meta, time_ns=t)  # the owner
    assert _state(world.index, world.platform.meta) == before
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]


# ---------------------------------------------------------------- round 1: rows count only with their record


def _withdrawn(tmp_path, mode="decided"):
    """A plain World episode with its licence decided (or, ``rawclaim``, only claimed by the raw file), granted and
    then withdrawn by a real Admin of its own home store. Returns the world, episode and admin."""
    w = World(tmp_path / "w")
    (eid,) = w.add(pattern_specs(1), name="s0")
    real = w.platform.meta
    alice = admin_of(real, w.index.episode(eid).workspace_id)
    if mode == "rawclaim":
        _set_rights(w, eid, license="internal", restrictions=())
    else:
        decide_license(w.index, real, eid, "internal")
    w.ds.refresh()
    w.revise([{"step": "curate"}])
    w.ds.refresh()
    w.index.decide_export([eid], "lerobot", allow=True, member_id=alice, meta=real)
    w.ds.refresh()
    w.revise([{"step": "curate"}])  # the revision's copy carries the grant: only the withdrawal refuses now
    w.index.decide_export([eid], "lerobot", allow=False, member_id=alice, meta=real)
    w.ds.refresh()
    assert not export_decision(w.ds, eid, "lerobot")["allowed"]
    return w, eid, alice


def test_a_row_with_no_member_or_record_never_outranks_a_recorded_withdrawal(tmp_path):
    """Codex round 1: main exported again after an unchecked grant row landed over a recorded withdrawal."""
    w, eid, _ = _withdrawn(tmp_path)
    side_door_grant(w.index, eid, "lerobot")
    w.ds.refresh()
    d = export_decision(w.ds, eid, "lerobot")
    assert not d["allowed"] and "do not count" in d["reason"] and "no member" in d["reason"], d


def test_a_members_grant_row_with_no_record_allows_nothing(tmp_path):
    w = World(tmp_path / "w")
    (eid,) = w.add(pattern_specs(1), name="s0")
    decide_license(w.index, w.platform.meta, eid, "internal")
    w.ds.refresh()
    side_door_grant(w.index, eid, "lerobot", member_id=admin_of(w.platform.meta, w.index.episode(eid).workspace_id))
    w.revise([{"step": "curate"}])
    w.ds.refresh()
    d = export_decision(w.ds, eid, "lerobot")
    # round 2: the revise's meta copy never carries the uncounted grant, so the copy is named first
    assert not d["allowed"] and "does not allow a lerobot export in the meta" in d["reason"], d
    assert "lerobot" not in w.platform.meta.get(Episode, eid).allowed_exports
    assert "no recorded decision allows its lerobot export" in R_index.export_row_problem(w.index, w.platform.meta,
                                                                                         eid, "lerobot")
    grant_export(w.index, w.platform.meta, eid, "lerobot")  # the checked grant: recorded, so it counts
    w.revise([{"step": "curate"}])
    w.ds.refresh()
    assert export_decision(w.ds, eid, "lerobot")["allowed"]


def test_a_pre_r2_row_with_no_member_counts_while_no_decision_is_recorded(tmp_path):
    """Chi's open call on old grants stays open: a grant row with no member and no record anywhere still allows."""
    w = World(tmp_path / "w")
    (eid,) = w.add(pattern_specs(1), name="s0")
    decide_license(w.index, w.platform.meta, eid, "internal")
    side_door_grant(w.index, eid, "lerobot")
    w.ds.refresh()
    w.revise([{"step": "curate"}])
    w.ds.refresh()
    assert export_decision(w.ds, eid, "lerobot")["allowed"]


def _mallory(w, ws, store):
    from rplat.schema import Member, Role, Workspace

    mal = derived_id("mem", ws, "mallory")
    if store.try_get(Workspace, ws) is None:
        store.put(Workspace(id=ws, workspace_id=ws, name="x"))
    store.put(Member(id=mal, workspace_id=ws, kind="person", display_name="mallory", login_subject="mallory"))
    store.put(Role(id=derived_id("role", mal, "admin"), workspace_id=ws, member_id=mal, name="admin",
                   granted_by=mal))
    return mal


@pytest.mark.parametrize("mode", ["decided", "rawclaim"])
def test_a_store_of_ones_own_never_decides_for_another_homes_index(tmp_path, mode):
    """Opus round 1 (foreign_meta.py): main checked the decider against whatever store the caller passed, so an
    Admin of a store seeded with copies of the real records granted over the real Admin's withdrawal."""
    from rplat.platform import Platform

    w, eid, _ = _withdrawn(tmp_path, mode)
    ws = w.index.episode(eid).workspace_id
    foreign = Platform.ephemeral(tmp_path / "foreign").meta
    for ev in w.platform.meta.find(Event):
        foreign.put(ev)
    mal = _mallory(w, ws, foreign)
    before = _state(w.index, w.platform.meta)
    for key, value in (("allowed_export", "lerobot"), ("license", "mit")):
        with pytest.raises(RightsRefused, match="is not the own store of home"):
            w.index.add_label(eid, key, value, member_id=mal, meta=foreign)
    with pytest.raises(RightsRefused, match="is not the own store of home"):
        w.index.decide_export([eid], "lerobot", allow=True, member_id=mal, meta=foreign)
    assert _state(w.index, w.platform.meta) == before and not foreign.find(Event, type=EXPORT_DECIDED,
                                                                             episode_id=eid)[2:]
    # a row past every check, its record in the foreign store only: the export and the audit read the real store
    rec = export_decision_event(ws, eid, "lerobot", True, mal, 9_000_000_000_000_000_000)
    foreign.put(rec)
    side_door_grant(w.index, eid, "lerobot", member_id=mal, time_ns=rec.data["time_ns"])
    w.ds.refresh()
    d = export_decision(w.ds, eid, "lerobot")
    assert not d["allowed"] and f"withdrawn by {admin_of(w.platform.meta, ws)}" in d["reason"], d
    rev = w.revise([{"step": "curate"}]).revision
    w.ds.refresh()
    assert not export_decision(w.ds, eid, "lerobot")["allowed"]
    lines = "\n".join(render_exports(export_permissions(w.ds, rev)))
    assert f"lerobot export allowed by {mal}" in lines and "no record in this meta store: allows nothing" in lines, \
        lines


def test_the_cli_refuses_an_index_of_another_home(home, tmp_path, people, monkeypatch):
    """Opus round 1: ``--index`` pointed at another home's index while the signed-in Admin was checked against
    this home's store; the row landed there with its record here."""
    other = World(tmp_path / "other")
    other.ws = people["ws"]
    (eid,) = other.add(pattern_specs(1), name="s0")
    monkeypatch.setenv("RPLAT_TOKEN", people["alice"])
    before = (list(other.index.rows("label")), people["meta"].find(Event))
    for args in (("license", eid, "mit"), ("allow-export", eid, "lerobot"),
                 ("allow-export", "--withdraw", eid, "lerobot")):
        code, out = run("data", *args, "--index", str(other.home / "index"))
        assert code == 1 and "is not the own store of home" in out, (args, out)
    assert (list(other.index.rows("label")), people["meta"].find(Event)) == before


@pytest.mark.parametrize(("first", "then"), [("mit", "MIT"), ("MIT", "mit"), ("Apache-2.0", " apache-2.0 ")])
def test_a_licence_decided_again_in_another_case_is_the_same_licence(tmp_path, first, then):
    """CHI-1030 compares licences by case: main refused every copy after ``mit`` was decided again as ``MIT``."""
    w = World(tmp_path / "w")
    (eid,) = w.add(pattern_specs(1), name="s0")
    decide_license(w.index, w.platform.meta, eid, first)
    w.ds.refresh()
    rev = w.revise([{"step": "curate"}]).revision
    grant_export(w.index, w.platform.meta, eid, "lerobot")
    w.revise([{"step": "curate"}])
    decide_license(w.index, w.platform.meta, eid, then)
    w.ds.refresh()
    assert R.licence_problem(w.ds, eid) is None
    d = export_decision(w.ds, eid, "lerobot")
    assert d["allowed"], d
    assert export_decision(w.ds, rev.episode_ids[0], "lerobot")["allowed"]


# ---------------------------------------------------------------- round 2: no copy allows what the export would not


def _export_without_index(home, tmp_path, rev, name):
    empty = tmp_path / f"empty-{name}"
    empty.mkdir()
    return run("export", "lerobot", rev.id, "--out", str(tmp_path / name), "--raw-dir", str(home), "--index",
               str(empty))


def test_a_members_row_with_no_record_never_reaches_a_revisions_meta_copy(home, tmp_path):
    """Opus round 2, repro 1 (sidedoor.py): a member's grant row with no record went into the meta store's copy at
    the next revise, and the export of that revision with an empty index read only that copy and exported."""
    world, (eid,) = captured(home)
    (owner,) = owners(world.platform.meta)
    side_door_grant(world.index, eid, "lerobot", member_id=owner.id)
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert "lerobot" not in world.platform.meta.get(Episode, eid).allowed_exports
    code, out = _export_without_index(home, tmp_path, rev, "hx")
    assert code == 1 and "does not allow a lerobot export in the meta" in out, out
    assert not (tmp_path / "hx").exists()


def test_a_grant_recorded_in_a_store_of_ones_own_never_reaches_a_revisions_meta_copy(home, tmp_path, monkeypatch):
    """Opus round 2, repro 2 (cfg_bypass.py): a ``rplat.yaml`` in the caller's folder named the real home with the
    caller's own store, so the grant was recorded there and its row landed in the real index; the next revise
    copied it into the honest store's meta copy, and the export with an empty index exported."""
    from rplat.platform import Platform
    from rplat.schema import Member, Role, Workspace

    world, (eid,) = captured(home)
    ws = world.index.episode(eid).workspace_id
    evil = tmp_path / "evil"
    store = Platform.ephemeral(evil / "store").meta
    for ev in world.platform.meta.find(Event):
        store.put(ev)
    store.put(Workspace(id=ws, workspace_id=ws, name="x")) if store.try_get(Workspace, ws) is None else None
    mal = derived_id("mem", ws, "mallory")
    store.put(Member(id=mal, workspace_id=ws, kind="person", display_name="mallory", login_subject="mallory"))
    store.put(Role(id=derived_id("role", mal, "admin"), workspace_id=ws, member_id=mal, name="admin",
                   granted_by=mal))
    (evil / "rplat.yaml").write_text(f"home: {home}\nmeta:\n  adapter: sqlite\n  config:\n    path: {store.path}\n")
    monkeypatch.chdir(evil)
    try:
        world.index.add_label(eid, "allowed_export", "lerobot", member_id=mal, meta=store)
    except RightsRefused:
        pass  # refused at the source is fine too; what follows must hold either way
    monkeypatch.chdir(tmp_path)
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert "lerobot" not in world.platform.meta.get(Episode, eid).allowed_exports
    code, out = _export_without_index(home, tmp_path, rev, "hw")
    assert code == 1 and "does not allow a lerobot export in the meta" in out, out
    assert not (tmp_path / "hw").exists()


@pytest.mark.parametrize("odd", ["B\u017fD-3-Clause", "\u212aelvin-1.0", "Ma\u00df-1.0", "MI\u0422"], ids=repr)
def test_a_licence_id_outside_ascii_is_never_clear_or_the_same_as_an_ascii_one(odd):
    """Round 2: ``casefold`` made the long s, the Kelvin sign and ``ß`` pass for Latin letters, and the long-s id
    was a clear licence."""
    plain = odd.replace("\u017f", "s").replace("\u212a", "K").replace("\u00df", "ss").replace("\u0422", "T")
    assert R.clean_license(odd) is None and R.clean_license(plain) == plain
    assert not R.same_licence(odd, plain) and not R.same_licence(odd, plain.lower())
    assert R.same_licence(plain.upper(), f"  {plain.lower()} ")
