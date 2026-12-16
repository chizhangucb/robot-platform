"""R3: the local owner and the index format (CHI-1009, CHI-1011, CHI-993).

- CHI-1009: the home is the real parent of the index, links followed. An alias whose ``index`` links to another
  home's index is refused by name, so a signed-out alias never decides for a signed-in home's data.
- CHI-1011: the upgrade decides "captured here" from the raw record (no ``source_import`` event), never from a
  provenance string an import can claim; a revision built before a licence decision is refused with the fix named
  (``rplat data revise``), never "no admin decided"; a looping ``login.json`` is named a loop; an unreadable home is
  refused by name, not a sqlite traceback.
- CHI-993: an index manifest of a format this build does not read is refused by name, never read as empty."""
import json
import os
import sys

import pytest
from dataset_helpers import World, record_session
from export_helpers import pattern_specs, side_door_license
from import_helpers import write_dataset
from typer.testing import CliRunner

from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.api.local_owner import LocalOwnerRefused, login_state, plain_local_home, upgrade_older_licence_rows
from rplat.cli import build_app
from rplat.data.index import IMPORT_EVENT, LICENSE_UNKNOWN, MANIFEST, Index, IndexCorrupt, RightsRefused, license_row_recorded
from rplat.data.loader import training_view
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.platform import Platform
from rplat.schema import Event, Member, new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    return h


def run(*args):
    r = CliRunner().invoke(build_app(), list(args))
    return r.exit_code, r.output


def owners(meta):
    return [m for m in meta.find(Member) if (m.login_subject or "").startswith("local:")]


def imported(home, idx, tmp_path, name, provenance=None, world=None, **kw):
    """One LeRobot episode imported into the local workspace; ``provenance`` overrides what the import claims.
    With ``world``, its datasets learn where the raw file is."""
    src = LeRobotImport(write_dataset(tmp_path / name, episodes=1, video=False, **kw))
    prov = {**src.provenance(), **({"provenance": provenance} if provenance else {})}
    written = write_sessions(src.episodes(10**6), Target(LOCAL, new_id("sta"), new_id("snap"), "ab" * 32,
                                                         home / "raw"), prov, nominal_hz=src.fps)
    assert all(r.gate_passed for r in index_and_gate_all(written, idx))
    if world is not None:
        for w in written:
            world.ds.paths[w.session_id] = w.path
        world.ds.refresh()
    return next(e.id for e in idx.episodes() if e.session_id == written[0].session_id)


# ---------------------------------------------------------------- CHI-1009: an alias of another home's index


@pytest.fixture
def alias(tmp_path, monkeypatch):
    """A signed-in home with a captured episode and a licence row an older writer left, and a signed-out alias
    home whose ``index`` is a link to it. RPLAT_HOME is the alias."""
    target = tmp_path / "target"
    plat = Platform.ephemeral(target)
    idx = Index(target / "index")
    p, (ep,) = record_session(target / "cap.mcap", pattern_specs(1), ws=LOCAL)
    idx.ingest(p)
    side_door_license(idx, ep, "internal", time_ns=10**18)
    (target / "login.json").write_text(json.dumps({"token": "a-real-sign-in"}))
    a = tmp_path / "alias"
    a.mkdir()
    (a / "index").symlink_to(target / "index")
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("RPLAT_HOME", str(a))
    monkeypatch.chdir(tmp_path)
    return {"target": target, "alias": a, "ep": ep, "target_meta": plat.meta, "alias_meta": Platform().meta}


def test_an_alias_of_another_homes_index_is_refused_by_name(alias):
    with pytest.raises(LocalOwnerRefused, match=r"is a link to .*target/index, not the index of the home it sits in"):
        plain_local_home(alias["alias"] / "index", None)
    idx = Index(alias["alias"] / "index")
    before = idx.rows("label")
    with pytest.raises(RightsRefused, match="is a link to"):  # red on main: the alias's local owner decided
        idx.add_label(alias["ep"], "license", "mit")
    assert idx.rows("label") == before
    assert owners(alias["alias_meta"]) == [] and owners(alias["target_meta"]) == []


def test_the_upgrade_through_an_alias_does_nothing(alias):
    idx = Index(alias["alias"] / "index")
    assert upgrade_older_licence_rows(idx, alias["alias_meta"]) is None  # red on main: covered the target's row
    row = idx.license_row(alias["ep"])
    assert row["member_id"] is None and not license_row_recorded(alias["alias_meta"], LOCAL, row)


def test_a_meta_store_linked_to_another_homes_is_refused_by_name(tmp_path, monkeypatch):
    """The same defect at the store: a signed-out home whose ``meta.db`` links to a signed-in home's store would
    make a local owner in that home's member store. Refused by name, nothing written there."""
    target = tmp_path / "target"
    target_meta = Platform.ephemeral(target).meta
    (target / "login.json").write_text(json.dumps({"token": "a-real-sign-in"}))
    a = tmp_path / "alias"
    a.mkdir()
    (a / "meta.db").symlink_to(target / "meta.db")
    monkeypatch.setenv("RPLAT_HOME", str(a))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    idx = Index(a / "index")
    eid = imported(a, idx, tmp_path, "src", license=None)
    with pytest.raises(RightsRefused, match=r"meta.db is a link to .*target/meta.db, outside the home"):
        idx.add_label(eid, "license", "mit")
    assert owners(target_meta) == [] and LICENSE_UNKNOWN in idx.episode(eid).rights.restrictions


def test_a_meta_store_hard_linked_to_another_homes_is_refused_by_name(tmp_path, monkeypatch):
    """Grok pass: a hard link resolves inside the home, yet it is the signed-in home's store. Refused by name."""
    target = tmp_path / "target"
    target_meta = Platform.ephemeral(target).meta
    (target / "login.json").write_text(json.dumps({"token": "a-real-sign-in"}))
    a = tmp_path / "alias"
    a.mkdir()
    os.link(target / "meta.db", a / "meta.db")
    monkeypatch.setenv("RPLAT_HOME", str(a))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    idx = Index(a / "index")
    eid = imported(a, idx, tmp_path, "src", license=None)
    with pytest.raises(RightsRefused, match=r"meta.db has 2 hard links: it may be another home's store"):
        idx.add_label(eid, "license", "mit")
    assert owners(target_meta) == [] and LICENSE_UNKNOWN in idx.episode(eid).rights.restrictions


def test_a_sign_in_that_lands_during_the_local_owner_writes_is_not_signed_out(home, tmp_path):
    """Grok pass: login state read once, then a login.json written while the local owner is made, still decided."""
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    eid = imported(home, idx, tmp_path, "src", license=None)
    real_put = plat.meta.put

    def put(record):
        (home / "login.json").write_text(json.dumps({"token": "appeared"}))
        return real_put(record)

    plat.meta.put = put
    with pytest.raises(RightsRefused, match="login state at .* changed while the local owner was being checked"):
        idx.add_label(eid, "license", "mit", meta=plat.meta)
    assert idx.license_row(eid) is None
    assert not [e for e in plat.meta.find(Event) if e.type == "license_decided"]


def test_a_home_reached_through_a_linked_folder_is_still_its_own(tmp_path, monkeypatch):
    """Not an alias: the home folder itself is reached by a link, so the index, the config and the stores are one
    home's. It still decides (control for the check above)."""
    real = tmp_path / "real"
    world = World(real)
    eid = imported(real, world.index, tmp_path, "src", license=None)
    (tmp_path / "link").symlink_to(real)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "link"))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    Index(tmp_path / "link" / "index").add_label(eid, "license", "mit")
    assert Index(real / "index").episode(eid).rights.license == "mit"


# ---------------------------------------------------------------- CHI-1011 item 1: captured here, from the raw record


@pytest.mark.parametrize("claim", ["cc-by-nc-4.0", "mit", None])
def test_an_import_claiming_station_capture_is_never_covered_by_the_upgrade(home, tmp_path, claim):
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    eid = imported(home, idx, tmp_path, "crafted", provenance="station_capture", license=claim)
    assert idx.episode(eid).rights.provenance == "station_capture"  # what the import claimed
    side_door_license(idx, eid, "mit")  # a row written past add_label
    line = upgrade_older_licence_rows(idx, plat.meta)
    assert line and "0 licence row(s)" in line and "1 not captured here (imported or derived)" in line, line
    assert not license_row_recorded(plat.meta, LOCAL, idx.license_row(eid)) and owners(plat.meta) == []


def test_a_sign_in_that_lands_during_the_upgrade_plans_nothing(home, tmp_path):
    """The same race in the upgrade: a login.json written while the local owner is made stops it before its plan."""
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    p, (cap,) = record_session(home / "cap.mcap", pattern_specs(1), ws=LOCAL)
    idx.ingest(p)
    side_door_license(idx, cap, "internal", time_ns=10**18)
    real_put = plat.meta.put

    def put(record):
        (home / "login.json").write_text(json.dumps({"token": "appeared"}))
        return real_put(record)

    plat.meta.put = put
    assert upgrade_older_licence_rows(idx, plat.meta) is None
    assert not license_row_recorded(plat.meta, LOCAL, idx.license_row(cap))
    assert not [e for e in plat.meta.find(Event) if e.type in ("license_decided", "local_licence_upgrade_plan")]


@pytest.mark.parametrize("blank", ["column", "both"])
def test_an_import_event_read_by_its_record_too(home, tmp_path, blank):
    """Grok pass: with the event's session column cleared, its record still names the import; with neither naming a
    session, no session is called captured here."""
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    eid = imported(home, idx, tmp_path, "crafted", provenance="station_capture", license="cc-by-nc-4.0")
    side_door_license(idx, eid, "mit")
    with idx._locked():
        events = []
        for row in idx.snapshot(("event",))["event"]:
            if row["type"] == IMPORT_EVENT:
                rec = json.loads(row["record_json"])
                if blank == "both":
                    rec["session_id"] = None
                row = {**row, "session_id": None, "record_json": json.dumps(rec)}
            events.append(row)
        idx._commit({"event": events})
    line = upgrade_older_licence_rows(idx, plat.meta)
    assert "0 licence row(s)" in line and "1 not captured here" in line, line
    assert not license_row_recorded(plat.meta, LOCAL, idx.license_row(eid))


def test_captured_data_is_still_covered_beside_a_crafted_import(home, tmp_path):
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    p, (cap,) = record_session(home / "cap.mcap", pattern_specs(1), ws=LOCAL)
    idx.ingest(p)
    crafted = imported(home, idx, tmp_path, "crafted", provenance="station_capture", license="cc-by-nc-4.0")
    side_door_license(idx, cap, "internal", time_ns=10**18)
    side_door_license(idx, crafted, "mit", time_ns=10**18 + 1)
    line = upgrade_older_licence_rows(idx, plat.meta)
    assert "1 licence row(s)" in line and "1 not captured here" in line, line
    (owner,) = owners(plat.meta)
    assert idx.license_row(cap)["member_id"] == owner.id and license_row_recorded(plat.meta, LOCAL,
                                                                                  idx.license_row(cap))
    assert not license_row_recorded(plat.meta, LOCAL, idx.license_row(crafted))


# ---------------------------------------------------------------- CHI-1011 item 2: a revision built before deciding


@pytest.mark.parametrize("claim", [None, "apache-2.0"], ids=["no_licence", "a_claimed_licence"])
def test_a_revision_built_before_a_decision_names_the_fix_not_no_decision(home, tmp_path, claim):
    """Both kinds of stale copy: one marked unknown (no licence claimed) and one carrying the claimed licence the
    decision replaced. Before deciding, the refusal is about nobody deciding; after, it names the decision and the
    revise, and never says to decide again."""
    world = World(home)
    eid = imported(home, world.index, tmp_path, "src", world=world, license=claim)
    rev = world.revise([{"step": "curate"}]).revision
    if claim is None:
        with pytest.raises(Exception) as before:
            list(training_view(world.ds, rev).frames())
        assert "no workspace admin has decided" in str(before.value)  # true then: nobody had
    code, out = run("data", "license", eid, "mit")
    assert code == 0, out
    world.ds.refresh()
    with pytest.raises(Exception) as after:
        list(training_view(world.ds, rev).frames())
    msg = str(after.value)
    for wrong in ("no workspace admin has decided", "until a workspace admin decides"):
        assert wrong not in msg, msg  # red on main: it still said so
    if claim is None:  # a marked copy names the decision it predates
        assert "before the licence decision 'mit' recorded for captured episode" in msg, msg
    else:  # a copy carrying another licence names the decision it lacks (Grok pass)
        assert "the latest licence decision recorded for captured episode" in msg and "is 'mit'" in msg, msg
    assert "run rplat data revise again with the episode" in msg and msg.endswith(
        ": no training or export from this copy until then"), msg
    code, out = run("data", "allow-export", eid, "lerobot")  # the grant names the same fix
    assert code == 1 and "run rplat data revise again" in out and "decides a licence with" not in out, out
    rev2 = world.revise([{"step": "curate"}]).revision  # the named fix works
    assert len(list(training_view(world.ds, rev2).frames())) > 0


# ---------------------------------------------------------------- CHI-1011 items 3: loops and unreadable homes


def test_a_looping_login_file_is_named_a_loop(home):
    home.mkdir(parents=True)
    (home / "login.json").symlink_to(home / "login.json")
    assert login_state(home, {}) == "login.json, a symlink loop"  # red on main: "a dangling symlink"
    (home / "login.json").unlink()
    (home / "login.json").symlink_to(home / "missing.json")
    assert login_state(home, {}) == "login.json, a dangling symlink"


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="permissions do not bind root")
@pytest.mark.parametrize("what", ["home", "meta.db", "index"])
@pytest.mark.parametrize("command", ["license", "allow-export"])
def test_an_unreadable_home_is_refused_by_name(home, tmp_path, what, command):
    world = World(home)
    eid = imported(home, world.index, tmp_path, "src", license=None)
    target = home if what == "home" else home / what
    mode = target.stat().st_mode
    target.chmod(0)
    try:
        code, out = run("data", command, eid, "mit" if command == "license" else "lerobot")
    finally:
        target.chmod(mode)
    assert code == 1, out  # red on main: an uncaught sqlite or OS error
    assert f"refused: home {home} cannot be used: its " in out and "cannot be read and written" in out, out
    assert "nothing was recorded" in out
    assert not [r for r in Index(home / "index").rows("label") if r["key"] in ("license", "allowed_export")]


def test_an_unreadable_meta_store_refuses_the_local_owner_by_name(home, tmp_path):
    world = World(home)
    eid = imported(home, world.index, tmp_path, "src", license=None)
    if os.geteuid() == 0:
        pytest.skip("permissions do not bind root")
    (home / "meta.db").chmod(0)
    try:
        with pytest.raises(RightsRefused, match=r"cannot be used: its meta store .*meta.db cannot be read and written"):
            Index(home / "index").add_label(eid, "license", "mit")
    finally:
        (home / "meta.db").chmod(0o644)
    assert LICENSE_UNKNOWN in Index(home / "index").episode(eid).rights.restrictions


@pytest.mark.parametrize("what", ["meta.db", "index"])
@pytest.mark.parametrize("command", ["license", "allow-export"])
def test_a_store_of_the_wrong_kind_is_refused_by_name(home, tmp_path, what, command):
    """Grok pass: a meta.db that is a folder (or an index that is a file) passed the access check, then tracebacked."""
    world = World(home)
    eid = imported(home, world.index, tmp_path, "src", license=None)
    p = home / what
    aside = home / f"{what}.aside"
    p.rename(aside)
    if what == "meta.db":
        p.mkdir()
    else:
        p.write_text("")
    try:
        code, out = run("data", command, eid, "mit" if command == "license" else "lerobot")
    finally:
        p.rmdir() if p.is_dir() else p.unlink()
        aside.rename(p)
    assert code == 1 and f"its {'meta store' if what == 'meta.db' else 'index'} {p} is not a " in out, out
    assert "nothing was recorded" in out and "Traceback" not in out, out


# ---------------------------------------------------------------- CHI-993: an index format this build cannot read


@pytest.mark.parametrize("fmt", [2, "1", None, "missing", True])
def test_a_manifest_of_another_format_is_refused_by_name(tmp_path, fmt):
    p, _ = record_session(tmp_path / "cap.mcap", pattern_specs(1), ws=LOCAL)
    idx = Index(tmp_path / "index")
    idx.ingest(p)
    assert idx.episodes()
    man = tmp_path / "index" / MANIFEST
    doc = json.loads(man.read_text())
    assert doc["format"] == 1
    if fmt == "missing":
        del doc["format"]
    else:
        doc["format"] = fmt
    man.write_text(json.dumps(doc))
    with pytest.raises(IndexCorrupt, match=r"is index format .*, and this build reads only format 1"):
        Index(tmp_path / "index").episodes()  # red on main: read as format 1 whatever it said


def test_rplat_data_license_refuses_an_index_of_another_format_by_name(home, tmp_path):
    world = World(home)
    eid = imported(home, world.index, tmp_path, "src", license=None)
    man = home / "index" / MANIFEST
    doc = json.loads(man.read_text())
    man.write_text(json.dumps({**doc, "format": 2}))
    for cmd in (("license", eid, "mit"), ("allow-export", eid, "lerobot")):
        code, out = run("data", *cmd)
        assert code == 1 and "refused: " in out and "is index format 2, and this build reads only format 1" in out
        assert "nothing was recorded" in out and "Traceback" not in out, out
    man.write_text(json.dumps(doc))
    assert not [r for r in Index(home / "index").rows("label") if r["key"] in ("license", "allowed_export")]
