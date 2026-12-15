"""B12 round 5 (Codex round 5, coordinator ruling): the system decides who is deciding; the caller never does.

The local owner of a plain local home decides a licence only when every condition holds, judged against the home
that holds the data: the episode is in ``ws_000000000000000a``; the home is plain (its own index and sqlite store,
no sync, the config describes that home); there is no login state of any kind (``RPLAT_TOKEN`` set at all, even
blank, or a ``login.json`` in any form, checked with lstat). Login state that exists but cannot be used is unclear,
never "signed out". A caller that names a local owner is refused by name: the local owner is only chosen inside.
Every site (``add_label``, ``rplat data license``, the upgrade of older rows) reads login state and picks the
decider through one function each.
"""
import os

import pytest
import yaml
from dataset_helpers import World
from test_b12_round4_local_owner import _old_home, local_import, owners, run

from rplat.api.local_owner import login_state, upgrade_older_licence_rows
from rplat.data.export import export_decision
from rplat.data.index import LICENSE_UNKNOWN, RightsRefused, check_rights_decider, license_row_recorded
from rplat.data.loader import training_view
from rplat.data.revision import RevisionRefused
from rplat.schema import Event
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as LOCAL


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A plain local home: RPLAT_HOME, default config (sqlite meta, no sync), no login state at all."""
    h = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(h))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)  # no rplat.yaml
    return h


def _owner_and_unknown(world, tmp_path):
    """The local owner made by a first decision, and a second import whose licence is still unknown."""
    seed = local_import(world, tmp_path, name="seed")[0]
    world.index.add_label(seed, "license", "mit")
    (owner,) = owners(world.platform.meta)
    eid = local_import(world, tmp_path, name="forbidden")[0]
    assert LICENSE_UNKNOWN in world.index.episode(eid).rights.restrictions
    return owner, eid


def _still_unknown(world, eid):
    world.ds.refresh()
    assert LICENSE_UNKNOWN in world.index.episode(eid).rights.restrictions
    assert not export_decision(world.ds, eid, "lerobot")["allowed"]
    rev = world.revise([{"step": "curate"}]).revision
    with pytest.raises(RevisionRefused, match="rights are unknown"):
        training_view(world.ds, rev).episode_frames(eid)


# ---------------------------------------------------------------- Codex round 5: the three confirmed cases


def test_codex_another_home_an_explicit_local_owner_is_refused_by_name(home, tmp_path, monkeypatch):
    world = World(home)
    owner, eid = _owner_and_unknown(world, tmp_path)
    (home / "login.json").write_text("{invalid")  # the data's home has login state
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "different_home"))  # the process looks at another home
    with pytest.raises(RightsRefused, match=f"member {owner.id} is the local owner: the system chooses"):
        world.index.add_label(eid, "license", "mit", member_id=owner.id, meta=world.platform.meta)
    with pytest.raises(RightsRefused, match="data is in home .* config is for home"):
        world.index.add_label(eid, "license", "mit")  # and the system picks nobody: the config is another home's
    _still_unknown(world, eid)


def test_codex_sync_on_an_explicit_local_owner_is_refused_by_name(home, tmp_path):
    world = World(home)
    owner, eid = _owner_and_unknown(world, tmp_path)
    (tmp_path / "rplat.yaml").write_text("sync:\n  adapter: fake\nallow_fakes: true\n")
    with pytest.raises(RightsRefused, match=f"member {owner.id} is the local owner: the system chooses"):
        world.index.add_label(eid, "license", "mit", member_id=owner.id, meta=world.platform.meta)
    with pytest.raises(RightsRefused, match="shared or hosted store"):
        world.index.add_label(eid, "license", "mit")
    code, out = run("data", "license", eid, "mit")
    assert code == 1 and "shared or hosted store" in out, out
    _still_unknown(world, eid)


def test_codex_a_dangling_login_symlink_is_login_state(home, tmp_path):
    world = World(home)
    owner, eid = _owner_and_unknown(world, tmp_path)
    (home / "login.json").symlink_to(tmp_path / "missing_login")
    code, out = run("data", "license", eid, "mit")
    assert code == 1 and "refused" in out, out
    with pytest.raises(RightsRefused, match=r"login state .* unclear \(login.json, a dangling symlink\)"):
        world.index.add_label(eid, "license", "mit")
    _still_unknown(world, eid)


# ---------------------------------------------------------------- the caller never names the decider


def test_an_explicit_local_owner_id_is_refused_even_on_a_plain_local_home(home, tmp_path):
    world = World(home)
    owner, eid = _owner_and_unknown(world, tmp_path)  # every local-owner condition holds
    before = len(world.index.rows("label"))
    with pytest.raises(RightsRefused, match=f"member {owner.id} is the local owner: the system chooses"):
        world.index.add_label(eid, "license", "mit", member_id=owner.id, meta=world.platform.meta)
    with pytest.raises(RightsRefused, match="is the local owner: the system chooses"):
        check_rights_decider(world.platform.meta, LOCAL, owner.id)
    assert len(world.index.rows("label")) == before
    world.index.add_label(eid, "license", "mit")  # named by nobody, the system picks the same member
    assert world.index.license_row(eid)["member_id"] == owner.id


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_member_id_is_refused_not_read_as_none(home, tmp_path, blank):
    world = World(home)
    eid = local_import(world, tmp_path)[0]
    with pytest.raises(RightsRefused, match="blank"):
        world.index.add_label(eid, "license", "mit", member_id=blank, meta=world.platform.meta)
    assert owners(world.platform.meta) == []


# ---------------------------------------------------------------- any login state, in any form


def _symlink_loop(home, tmp_path):
    (home / "login.json").symlink_to(home / "login.json")


def _unreadable(home, tmp_path):
    p = home / "login.json"
    p.write_text('{"token": "t"}')
    p.chmod(0)


STATES = {
    "blank_token": None,
    "dangling_symlink": lambda h, t: (h / "login.json").symlink_to(t / "missing"),
    "symlink_loop": _symlink_loop,
    "symlink_to_a_file": lambda h, t: ((t / "real.json").write_text('{"token": "t"}'),
                                       (h / "login.json").symlink_to(t / "real.json")),
    "directory": lambda h, t: (h / "login.json").mkdir(),
    "unreadable": _unreadable,
    "empty": lambda h, t: (h / "login.json").write_text(""),
    "malformed": lambda h, t: (h / "login.json").write_text("{not json"),
    "no_token": lambda h, t: (h / "login.json").write_text("{}"),
    "not_a_mapping": lambda h, t: (h / "login.json").write_text("[]"),
}


def _set_state(state, home, tmp_path, monkeypatch):
    home.mkdir(parents=True, exist_ok=True)
    if state == "blank_token":
        monkeypatch.setenv("RPLAT_TOKEN", "")
    else:
        STATES[state](home, tmp_path)


@pytest.mark.parametrize("state", sorted(STATES))
def test_login_state_in_any_form_is_never_signed_out(home, tmp_path, monkeypatch, state):
    if state == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads any file")
    world = World(home)
    eid = local_import(world, tmp_path)[0]
    _set_state(state, home, tmp_path, monkeypatch)
    try:
        how = login_state(home)
        assert how and (how.startswith("RPLAT_TOKEN") or how.startswith("login.json")), how
        with pytest.raises(RightsRefused, match="nobody is signed in"):
            world.index.add_label(eid, "license", "mit")
        code, out = run("data", "license", eid, "mit")
        assert code == 1 and "refused" in out, out
        assert owners(world.platform.meta) == []
        assert LICENSE_UNKNOWN in world.index.episode(eid).rights.restrictions
    finally:
        if state == "unreadable":
            (home / "login.json").chmod(0o600)


def test_a_valid_token_is_signed_in_and_an_unusable_one_is_named_unclear(home, tmp_path, monkeypatch):
    home.mkdir()
    assert login_state(home) is None
    monkeypatch.setenv("RPLAT_TOKEN", "abc")
    assert login_state(home) == "RPLAT_TOKEN"
    monkeypatch.setenv("RPLAT_TOKEN", " ")
    assert login_state(home) == "RPLAT_TOKEN, set but blank"
    monkeypatch.delenv("RPLAT_TOKEN")
    (home / "login.json").write_text('{"token": "t"}')
    assert login_state(home) == "login.json"
    (home / "login.json").unlink()
    (home / "login.json").symlink_to(tmp_path / "gone")
    assert login_state(home) == "login.json, a dangling symlink"


def test_login_state_is_read_at_the_home_that_holds_the_data_not_the_process_home(home, tmp_path, monkeypatch):
    world = World(home)
    eid = local_import(world, tmp_path)[0]
    (home / "login.json").write_text('{"token": "t"}')
    other = tmp_path / "other_home"
    other.mkdir()
    (tmp_path / "rplat.yaml").write_text(yaml.safe_dump({"home": str(other)}))  # the process config: another home
    code, out = run("data", "license", "--index", str(home / "index"), eid, "mit")
    assert code == 1 and "refused" in out, out
    with pytest.raises(RightsRefused, match="config is for home"):
        world.index.add_label(eid, "license", "mit")
    assert owners(world.platform.meta) == []


# ---------------------------------------------------------------- the good path still works


def test_the_plain_local_home_with_nothing_set_still_decides_then_trains(home, tmp_path):
    world = World(home)
    a = local_import(world, tmp_path, name="a")[0]
    b = local_import(world, tmp_path, name="b")[0]
    assert login_state(home) is None
    world.index.add_label(a, "license", "mit")
    code, out = run("data", "license", b, "apache-2.0")
    assert code == 0 and "(the local owner)" in out, out
    (owner,) = owners(world.platform.meta)
    for e in (a, b):
        row = world.index.license_row(e)
        assert row["member_id"] == owner.id and license_row_recorded(world.platform.meta, LOCAL, row)
        world.index.add_label(e, "allowed_export", "lerobot")
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert all(export_decision(world.ds, e, "lerobot")["allowed"] for e in (a, b))
    assert len(training_view(world.ds, rev).episode_frames(a)) == 10


# ---------------------------------------------------------------- the upgrade of older rows: same conditions


UPGRADE_CASES = ["another_home", "sync", "remote_meta", *sorted(STATES), "valid_token"]


@pytest.mark.parametrize("case", UPGRADE_CASES)
def test_the_upgrade_does_nothing_unless_every_condition_holds(home, tmp_path, monkeypatch, case):
    if case == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads any file")
    plat, idx, cap, other, imp, unclear = _old_home(home, tmp_path)
    if case == "another_home":
        monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "different_home"))
    elif case == "sync":
        (tmp_path / "rplat.yaml").write_text(yaml.safe_dump({"sync": {"adapter": "fake"}, "allow_fakes": True}))
    elif case == "remote_meta":
        monkeypatch.setenv("RPLAT_META", "postgres")
    elif case == "valid_token":
        monkeypatch.setenv("RPLAT_TOKEN", "abc")
    else:
        _set_state(case, home, tmp_path, monkeypatch)
    try:
        assert upgrade_older_licence_rows(idx, plat.meta) is None
    finally:
        if case == "unreadable":
            (home / "login.json").chmod(0o600)
    assert not license_row_recorded(plat.meta, LOCAL, idx.license_row(cap))
    assert owners(plat.meta) == [] and not plat.meta.find(Event, type="local_licence_upgrade")


def test_the_upgrade_runs_on_the_plain_local_home(home, tmp_path):
    plat, idx, cap, other, imp, unclear = _old_home(home, tmp_path)
    line = upgrade_older_licence_rows(idx, plat.meta)
    assert line and "1 licence row(s)" in line
    (owner,) = owners(plat.meta)
    assert idx.license_row(cap)["member_id"] == owner.id


def test_the_upgrade_checks_again_under_the_lock(home, tmp_path, monkeypatch):
    """Login state that appears between the first check and the index writer lock stops the upgrade."""
    plat, idx, cap, other, imp, unclear = _old_home(home, tmp_path)
    real = idx._locked

    def sign_in_then_lock():
        (home / "login.json").write_text('{"token": "t"}')
        return real()

    monkeypatch.setattr(idx, "_locked", sign_in_then_lock)
    assert upgrade_older_licence_rows(idx, plat.meta) is None
    assert owners(plat.meta) == [] and not plat.meta.find(Event, type="local_licence_upgrade")
