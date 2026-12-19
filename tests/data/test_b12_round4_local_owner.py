"""B12 round 4 (Chi's decision, 2026-12-15): whoever owns a plain local home counts as its Admin, the local owner.

With nobody signed in, a licence decision on data in ``ws_000000000000000a`` is recorded as the local owner's, so a
plain local home can decide an imported licence, and main's own sequence for captured data (``allowed_export``, then
``license internal``) still works with no extra step. Signed in, the signed-in member decides, as before. The local
owner decides nothing in any other workspace. Licence rows an older writer left in the local workspace are recorded
as the local owner's once, by a named upgrade."""
import json
import threading
import time

import pytest
import yaml
from dataset_helpers import World, record_session
from export_helpers import admin_of, pattern_specs, side_door_license
from import_helpers import write_dataset
from typer.testing import CliRunner

from rplat.adapters.data_source.lerobot_import import LeRobotImport
from rplat.cli import build_app
from rplat.data.export import export_decision
from rplat.data.index import LICENSE_UNKNOWN, Index, RightsRefused, check_rights_decider, license_row_recorded
from rplat.data.loader import training_view
from rplat.data.revision import Datasets
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.platform import Platform
from rplat.schema import DatasetRevision, Event, Member, new_id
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


def run(*args):
    r = CliRunner().invoke(build_app(), list(args))
    return r.exit_code, r.output


def local_import(world, tmp_path, ws=LOCAL, name="source", **kw):
    """A LeRobot dataset with no licence (``license_unknown``) imported into ``ws`` of the world's index."""
    root = write_dataset(tmp_path / name, episodes=1, video=False, license=None, **kw)
    src = LeRobotImport(root)
    target = Target(ws, new_id("sta"), new_id("snap"), "ab" * 32, world.home / "raw")
    written = write_sessions(src.episodes(10**6), target, src.provenance(), nominal_hz=src.fps)
    assert all(r.gate_passed for r in index_and_gate_all(written, world.index))
    for w in written:
        world.ds.paths[w.session_id] = w.path
    world.ds.refresh()
    world.ws = ws
    return [e.id for e in world.index.episodes() if e.session_id in {w.session_id for w in written}]


def owners(meta):
    return [m for m in meta.find(Member) if (m.login_subject or "").startswith("local:")]


# ---------------------------------------------------------------- a plain local home decides


def test_a_plain_local_home_decides_an_imported_licence_and_then_exports_and_trains(home, tmp_path):
    world = World(home)
    ids = local_import(world, tmp_path)
    rev = world.revise([{"step": "curate"}]).revision
    d = export_decision(world.ds, ids[0], "lerobot")
    assert not d["allowed"] and LICENSE_UNKNOWN in d["reason"]
    world.index.add_label(ids[0], "license", "mit")  # no member, no store: the local owner (red on 10969c2)
    world.ds.refresh()
    (owner,) = owners(world.platform.meta)
    row = world.index.license_row(ids[0])
    assert row["member_id"] == owner.id and license_row_recorded(world.platform.meta, LOCAL, row)
    assert owner.workspace_id == LOCAL and owner.display_name == "local owner"
    assert owner.login_subject.startswith("local:") and str(home) not in owner.login_subject
    world.revise([{"step": "curate"}])  # the revision's copy now carries the licence: a grant is checked against it
    world.index.add_label(ids[0], "allowed_export", "lerobot", meta=world.platform.meta)  # the local owner's (R2)
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]  # the rights check passes (the fixture has no
    assert len(list(training_view(world.ds, rev).frames())) > 0      # applied action, so the live proof exports)


def test_rplat_data_license_records_the_local_owner_and_refuses_an_unclear_licence(home, tmp_path):
    world = World(home)
    ids = local_import(world, tmp_path)
    ses = world.index.episode(ids[0]).session_id
    code, out = run("data", "license", ses, "unknown")
    assert code == 2 and "not a clear licence" in out
    code, out = run("data", "license", ses, "ep_nosuchepisode0000", "mit")
    assert code == 2 and "no session or episode ep_nosuchepisode0000" in out
    code, out = run("--json", "data", "license", ses, "cc-by-4.0")
    assert code == 0, out
    got = json.loads(out)
    assert got["local_owner"] and got["episodes"] == ids and got["license"] == "cc-by-4.0"
    assert world.index.episode(ids[0]).rights.license == "cc-by-4.0"
    assert LICENSE_UNKNOWN not in world.index.episode(ids[0]).rights.restrictions


# ---------------------------------------------------------------- signed in, the signed-in member decides


@pytest.fixture
def people(home, monkeypatch):
    """Alice signed in (her home: Admin), Bob added as Engineer, both in this home's own member store. The CLI's
    login adapter is the same fake login."""
    from rplat.adapters.login.fake import FakeLogin
    from rplat.api.auth import Access
    from rplat.cli import login as login_cli

    plat = Platform()
    login = FakeLogin()
    monkeypatch.setattr(login_cli, "_login", lambda: login)
    access = Access(plat.meta, login)

    def sign_in(email):
        return login.complete_email_link(login.start_email_link(email), login.inbox(email)).token

    alice = sign_in("alice@example.com")
    ws = next(w["workspace_id"] for w in access.me(alice)["workspaces"] if w["home"])
    access.add_member(alice, ws, email="bob@example.com", roles=["engineer"])
    bob = sign_in("bob@example.com")
    access.me(bob)
    return {"alice": alice, "bob": bob, "ws": ws, "meta": plat.meta}


def test_a_signed_in_non_admin_cannot_decide_even_where_a_local_owner_exists(home, tmp_path, people, monkeypatch):
    world = World(home)
    local_ids = local_import(world, tmp_path)
    world.index.add_label(local_ids[0], "license", "mit")  # signed out: the local owner exists now
    (owner,) = owners(people["meta"])
    their_ids = local_import(world, tmp_path, ws=people["ws"], name="theirs")
    before = len(world.index.rows("label"))

    monkeypatch.setenv("RPLAT_TOKEN", people["bob"])
    code, out = run("data", "license", their_ids[0], "mit")  # bob is an Engineer in alice's workspace
    assert code == 1 and "engineer" in out and "admin" in out
    code, out = run("data", "license", local_ids[0], "apache-2.0")  # the local workspace: bob is no member there
    assert code == 1 and "not a member of workspace ws_000000000000000a" in out
    with pytest.raises(RightsRefused, match=r"signed in \(RPLAT_TOKEN\)"):
        world.index.add_label(local_ids[0], "license", "apache-2.0")  # no member named: never the local owner
    with pytest.raises(RightsRefused, match="is the local owner: the system chooses"):
        world.index.add_label(local_ids[0], "license", "apache-2.0", member_id=owner.id, meta=people["meta"])
    assert len(world.index.rows("label")) == before

    monkeypatch.setenv("RPLAT_TOKEN", people["alice"])  # the Admin there decides, as before
    code, out = run("data", "license", their_ids[0], "mit")
    assert code == 0 and "local owner" not in out, out
    code, out = run("data", "license", local_ids[0], "apache-2.0")
    assert code == 1 and "not a member of workspace ws_000000000000000a" in out


def test_a_login_file_that_cannot_be_read_is_not_signed_out(home, tmp_path):
    world = World(home)
    ids = local_import(world, tmp_path)
    (home / "login.json").write_text("{not json")
    with pytest.raises(RightsRefused, match=r"unclear \(login.json, malformed\)"):
        world.index.add_label(ids[0], "license", "mit")
    code, out = run("data", "license", ids[0], "mit")
    assert code == 1 and "login state is unclear (login.json, malformed)" in out
    assert owners(world.platform.meta) == []


# ---------------------------------------------------------------- nowhere else


def test_rplat_data_license_records_nothing_when_one_target_is_outside_the_local_workspace(home, tmp_path):
    world = World(home)
    local_ids = local_import(world, tmp_path)
    other_ids = local_import(world, tmp_path, ws=new_id("ws"), name="other")
    before = len(world.index.rows("label"))
    code, out = run("data", "license", local_ids[0], other_ids[0], "mit")
    assert code == 1 and "nothing was recorded" in out
    assert len(world.index.rows("label")) == before and owners(world.platform.meta) == []



def test_the_local_owner_has_no_power_outside_the_local_workspace(home, tmp_path):
    world = World(home)
    local_ids = local_import(world, tmp_path)
    world.index.add_label(local_ids[0], "license", "mit")
    (owner,) = owners(world.platform.meta)
    other = new_id("ws")
    other_ids = local_import(world, tmp_path, ws=other, name="other")
    with pytest.raises(RightsRefused, match="not the plain local workspace"):
        world.index.add_label(other_ids[0], "license", "mit")
    admin_of(world.platform.meta, other)  # the other workspace has members: the local owner is still none of them
    with pytest.raises(RightsRefused, match=f"not a member of workspace {other}"):
        world.index.add_label(other_ids[0], "license", "mit", member_id=owner.id, meta=world.platform.meta)
    with pytest.raises(RightsRefused, match="not a member"):
        check_rights_decider(world.platform.meta, other, owner.id)
    assert LICENSE_UNKNOWN in world.index.episode(other_ids[0]).rights.restrictions


def test_not_a_plain_local_home_means_no_local_owner(home, tmp_path, monkeypatch):
    world = World(home)
    ids = local_import(world, tmp_path)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "elsewhere"))  # this index is not the configured home's
    with pytest.raises(RightsRefused, match="config is for home"):
        world.index.add_label(ids[0], "license", "mit")
    monkeypatch.setenv("RPLAT_HOME", str(home))
    from rplat.adapters.meta.fake import FakeMetaStore

    with pytest.raises(RightsRefused, match="not the local home's own sqlite store"):
        world.index.add_label(ids[0], "license", "mit", meta=FakeMetaStore())
    (tmp_path / "rplat.yaml").write_text(yaml.safe_dump({"sync": {"adapter": "fake"}, "allow_fakes": True}))
    with pytest.raises(RightsRefused, match="shared or hosted store"):
        world.index.add_label(ids[0], "license", "mit")
    assert owners(world.platform.meta) == []


# ---------------------------------------------------------------- made once, kept


def test_two_first_uses_at_once_make_one_local_owner(home, tmp_path, monkeypatch):
    from rplat.api import local_owner as lo

    world = World(home)
    a = local_import(world, tmp_path, name="a")[0]
    b = local_import(world, tmp_path, name="b")[0]
    entered, release = threading.Event(), threading.Event()
    real = lo.home_event_id
    calls = []

    def held_open():  # the first use stops inside its check-then-create, holding the index writer lock
        calls.append(threading.current_thread().name)
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)
        return real()

    monkeypatch.setattr(lo, "home_event_id", held_open)
    errors = []

    def decide(ep, name):
        try:
            Index(home / "index").add_label(ep, "license", "mit")  # each its own Index: its own lock handle
        except Exception as e:  # pragma: no cover - reported below
            errors.append((name, e))

    t1 = threading.Thread(target=decide, args=(a, "one"), name="one")
    t2 = threading.Thread(target=decide, args=(b, "two"), name="two")
    t1.start()
    assert entered.wait(10)
    t2.start()
    time.sleep(0.3)
    assert t2.is_alive() and calls == ["one"]  # the second first use waits for the lock, not for its own check
    release.set()
    t1.join(10)
    t2.join(10)
    assert not errors
    (owner,) = owners(world.platform.meta)
    assert {Index(home / "index").license_row(e)["member_id"] for e in (a, b)} == {owner.id}
    assert len(world.platform.meta.find(Event, type="local_home")) == 1


def test_a_rebuild_keeps_the_local_owner_and_its_decisions(home, tmp_path):
    world = World(home)
    ids = local_import(world, tmp_path)
    world.index.add_label(ids[0], "license", "mit")
    world.index.add_label(ids[0], "allowed_export", "lerobot")
    (owner,) = owners(world.platform.meta)
    Index(home / "index").rebuild(home / "raw")
    world.ds.refresh()
    ep = world.index.episode(ids[0])
    assert ep.rights.license == "mit" and LICENSE_UNKNOWN not in ep.rights.restrictions
    assert export_decision(world.ds, ids[0], "lerobot")["allowed"]
    world.index.add_label(ids[0], "license", "apache-2.0")
    assert owners(world.platform.meta) == [owner]
    assert world.index.license_row(ids[0])["member_id"] == owner.id


# ---------------------------------------------------------------- captured data: as on main


def test_captured_sim6_data_on_a_plain_local_home_exports_and_trains_with_mains_own_steps(home, tmp_path,
                                                                                         monkeypatch):
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    code, out = run("--json", "run", "--station", "sim6", "--policy", "scripted", "--episodes", "2",
                    "--episode-s", "0.5")
    assert code == 0, out
    idx = Index(home / "index")
    eps = idx.episodes()
    assert eps and {e.workspace_id for e in eps} == {LOCAL}
    for e in eps:  # main's two steps through the Python API (red on 10969c2: member_id is required). From R2 the grant
        # is decide_export's and is checked: a grant before the licence is refused, as rplat data allow-export is
        with pytest.raises(RightsRefused, match="license is None"):
            idx.add_label(e.id, "allowed_export", "lerobot")
        idx.add_label(e.id, "license", "internal")
        idx.add_label(e.id, "allowed_export", "lerobot")
    raw = [str(home / idx.session(s).raw_log_key) for s in sorted({e.session_id for e in eps})]
    recipe = {"name": "sim6", "task": eps[0].task_id, "sessions": raw,
              "steps": [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}]}
    f = tmp_path / "recipe.yaml"
    f.write_text(yaml.safe_dump(recipe))
    code, out = run("--json", "data", "revise", "--recipe", str(f))
    assert code == 0, out
    rid = json.loads(out)["revision_id"]
    code, out = run("--json", "export", "lerobot", rid, "--out", str(tmp_path / "lerobot"))
    assert code == 0, out
    done = json.loads(out)
    plat = Platform()
    view = training_view(Datasets.from_platform(plat, index=Index(home / "index")),
                         plat.meta.get(DatasetRevision, rid))
    assert done["frames"] == len(list(view.frames())) > 0 and done["episodes"] == len(eps)
    (owner,) = owners(plat.meta)
    assert {idx.license_row(e.id)["member_id"] for e in eps} == {owner.id}


def test_captured_data_with_no_licence_still_trains(home, tmp_path):
    world = World(home)
    world.ws = LOCAL
    ids = world.add(pattern_specs(1), name="s0")
    rev = world.revise([{"step": "curate"}]).revision
    assert len(list(training_view(world.ds, rev).frames())) > 0  # main trains it with no licence: so does B12
    assert not export_decision(world.ds, ids[0], "lerobot")["allowed"]  # and main exports nothing without one


# ---------------------------------------------------------------- licence rows older writers left


def _old_home(home, tmp_path):
    """A home whose index an older writer labelled (rows with no member and no decision record), never opened by
    this code. Captured local, imported-unknown local and captured elsewhere, each with an old ``license`` row."""
    plat = Platform.ephemeral(home)
    idx = Index(home / "index")
    p1, (cap,) = record_session(home / "cap.mcap", pattern_specs(1), ws=LOCAL)
    p2, (other,) = record_session(home / "other.mcap", pattern_specs(1), ws=new_id("ws"))
    p3, (unclear,) = record_session(home / "unclear.mcap", pattern_specs(1), ws=LOCAL)
    for p in (p1, p2, p3):
        idx.ingest(p)
    w = World.__new__(World)
    w.home, w.platform, w.index, w.ws = home, plat, idx, LOCAL
    w.ds = Datasets(meta=plat.meta, blob=plat.blob, index=idx, home=home)  # no from_platform: nothing opened yet
    imp = local_import(w, tmp_path)[0]
    for ep in (cap, other, imp):
        side_door_license(idx, ep, "internal")  # what main's add_label wrote: member None
    side_door_license(idx, unclear, "unknown")
    return plat, idx, cap, other, imp, unclear


def test_older_licence_rows_in_the_local_workspace_count_as_the_local_owner_once(home, tmp_path, capsys):
    plat, idx, cap, other, imp, unclear = _old_home(home, tmp_path)
    ds = Datasets.from_platform(plat, index=idx)  # the first open (red on 10969c2: every row reads unknown)
    err = capsys.readouterr().err
    assert "local owner upgrade: 1 licence row(s)" in err and err.count("\n") == 1
    (owner,) = owners(plat.meta)
    row = idx.license_row(cap)
    assert row["member_id"] == owner.id and license_row_recorded(plat.meta, LOCAL, row)
    assert idx.episode(cap).rights.license == "internal" and not idx.episode(cap).rights.restrictions
    for ep in (other, imp, unclear):  # another workspace, an unknown import, an unclear value: untouched
        assert LICENSE_UNKNOWN in idx.episode(ep).rights.restrictions
        assert not export_decision(ds, ep, "lerobot")["allowed"]
    (mark,) = plat.meta.find(Event, type="local_licence_upgrade")
    assert mark.data["rows"] == 1 and mark.data["covered"][0]["was_member_id"] is None

    Datasets.from_platform(plat, index=idx)  # once: the second open does nothing
    assert capsys.readouterr().err == ""
    side_door_license(idx, cap, "mit")  # a row written past add_label after the upgrade is still no decision
    Datasets.from_platform(plat, index=idx)
    assert LICENSE_UNKNOWN in idx.episode(cap).rights.restrictions
