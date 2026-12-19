"""CHI-1017: `rplat data allow-export` grants, and with `--withdraw` takes back, export permission for a format.

Before it, `allowed_export` could only be set by calling `Index.add_label` from Python, so someone using only the
CLI could record, licence, revise and audit data but never export it. The command goes through the same decider and
role check as `rplat data license` (ADR 0016): an Admin of the episode's workspace, or with nobody signed in on a
plain local home the local owner. Who and when is recorded on the label row and in the meta store, and both a grant
and a withdrawal show in `rplat data audit` and `rplat data lineage`. A withdrawal is a recorded row, never a delete:
the latest decision per format wins, and the next export is refused.
"""

import json
import re

import pytest
from dataset_helpers import World
from export_helpers import admin_of, pattern_specs
from test_b12_round4_local_owner import local_import, owners
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.export import export_decision
from rplat.data.index import EXPORT_DECIDED, EXPORT_WITHDRAWN, RightsRefused
from rplat.schema import Event, Member, Role, Workspace
from rplat.schema.ids import derived_id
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
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


def captured(home, n=1):
    """``n`` captured episodes in the plain local workspace, each with the licence ``internal`` decided by CLI."""
    world = World(home)
    world.ws = LOCAL
    ids = world.add(pattern_specs(n), name="s0")
    for i in ids:
        code, out = run("data", "license", i, "internal")
        assert code == 0, out
    world.ds.refresh()
    return world, ids


def export(world, tmp_path, name, fmt="lerobot"):
    rev = world.revise([{"step": "curate"}]).revision
    return run("export", fmt, rev.id, "--out", str(tmp_path / name), "--raw-dir", str(world.home))


def export_rows(world, eid):
    return [
        r
        for r in world.index.rows("label")
        if r["episode_id"] == eid and r["key"] in ("allowed_export", EXPORT_WITHDRAWN)
    ]


# ---------------------------------------------------------------- the gap: the CLI alone can now export


def test_the_cli_alone_allows_an_export_and_records_who_and_when(home, tmp_path):
    world, (eid,) = captured(home)
    code, out = export(world, tmp_path, "before")
    assert code == 1 and "does not allow a lerobot export" in out, out
    assert "allows one with rplat data allow-export)" in out, out  # the index copy: no revise needed
    code, out = run("--json", "data", "allow-export", eid, "lerobot")
    assert code == 0, out
    (owner,) = owners(world.platform.meta)
    d = json.loads(out)
    assert d == {
        "format": "lerobot",
        "action": "allowed",
        "member_id": owner.id,
        "local_owner": True,
        "episodes": [eid],
        "revise_again": [eid],
        "revisions": d["revisions"],  # the revisions made before
        "rerun_recipe_of": [],
    }  # none holds a derived copy (CHI-1031)
    assert len(d["revisions"]) == 2  # the recipe's select revision and its curate step
    (row,) = export_rows(world, eid)
    assert row["key"] == "allowed_export" and row["value"] == "lerobot" and row["member_id"] == owner.id
    assert isinstance(row["time_ns"], int) and row["time_ns"] > 0
    (ev,) = world.platform.meta.find(Event, type=EXPORT_DECIDED, episode_id=eid)
    assert dict(ev.data) == {
        "episode_id": eid,
        "format": "lerobot",
        "action": "allowed",
        "member_id": owner.id,
        "time_ns": row["time_ns"],
    }
    world.ds.refresh()
    code, out = export(world, tmp_path, "after")  # revised again, as the command said
    assert code == 0 and (tmp_path / "after/meta/info.json").is_file(), out


def test_the_grant_says_when_an_older_revision_must_be_revised_again(home, tmp_path):
    world, (eid,) = captured(home)
    code, out = run("data", "allow-export", eid, "rlds")
    assert code == 0 and "revise" not in out, out  # no revision yet: nothing to say
    old = world.revise([{"step": "curate"}]).revision
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 0 and "`rplat data revise` again with these episodes rewrites it" in out, out
    code, out = run("export", "lerobot", old.id, "--out", str(tmp_path / "old"), "--raw-dir", str(home))
    assert (
        code == 1 and "does not allow a lerobot export in the meta" in out and "then run rplat data revise again" in out
    ), out


def test_a_session_id_allows_every_episode_of_it(home):
    world, ids = captured(home, n=2)
    code, out = run("data", "allow-export", world.index.episode(ids[0]).session_id, "rlds")
    assert code == 0 and "2 episode(s)" in out, out
    assert all("rlds" in world.index.episode(i).allowed_exports for i in ids)


# ---------------------------------------------------------------- withdrawal: recorded, never a delete


def test_a_withdrawal_is_recorded_and_refuses_the_next_export(home, tmp_path):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    assert run("data", "allow-export", eid, "gr00t")[0] == 0
    world.ds.refresh()
    assert export(world, tmp_path, "ok")[0] == 0
    code, out = run("--json", "data", "allow-export", "--withdraw", eid, "lerobot")
    assert code == 0, out
    assert json.loads(out)["action"] == "withdrawn"
    rows = export_rows(world, eid)
    assert [(r["key"], r["value"]) for r in rows] == [
        ("allowed_export", "lerobot"),
        ("allowed_export", "gr00t"),
        (EXPORT_WITHDRAWN, "lerobot"),
    ]  # history kept
    world.ds.refresh()
    assert world.index.episode(eid).allowed_exports == ("gr00t",)  # only the withdrawn format goes
    code, out = run(
        "export",
        "lerobot",
        world.revise([{"step": "curate"}]).revision.id,
        "--out",
        str(tmp_path / "no"),
        "--raw-dir",
        str(home),
    )
    assert code == 1 and "lerobot export was withdrawn in the index" in out and not (tmp_path / "no").exists()
    assert export(world, tmp_path, "g", fmt="gr00t")[0] == 0  # the other format still exports


def test_a_withdrawal_refuses_an_export_of_a_revision_made_before_it(home, tmp_path):
    """The meta store keeps the copy a revision mirrored; the index copy is read fresh, the most restrictive wins."""
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert run("export", "lerobot", rev.id, "--out", str(tmp_path / "ok"), "--raw-dir", str(home))[0] == 0
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    code, out = run("export", "lerobot", rev.id, "--out", str(tmp_path / "no"), "--raw-dir", str(home))
    assert code == 1 and eid in out and "export was withdrawn" in out, out


def test_allowing_again_after_a_withdrawal_exports_again(home, tmp_path):
    world, (eid,) = captured(home)
    for args in (("lerobot",), ("--withdraw", "lerobot"), ("lerobot",)):
        assert run("data", "allow-export", eid, *args)[0] == 0
    world.ds.refresh()
    assert "lerobot" in world.index.episode(eid).allowed_exports and len(export_rows(world, eid)) == 3
    assert export(world, tmp_path, "again")[0] == 0


def _row(world, eid, key, fmt, t):
    """A label row written straight into the index, past ``decide_export``: what another writer could leave."""
    with world.index._locked():
        snap = world.index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == eid)
        world.index._commit(
            {
                "label": [
                    *snap["label"],
                    {
                        "workspace_id": row["workspace_id"],
                        "session_id": row["session_id"],
                        "episode_id": eid,
                        "key": key,
                        "value": fmt,
                        "member_id": None,
                        "time_ns": t,
                    },
                ]
            }
        )


def test_a_grant_and_a_withdrawal_at_the_same_time_read_as_withdrawn(home):
    """Two decisions with nothing to order them: fail closed."""
    world, (eid,) = captured(home)
    for first, second, fmt in (
        ("allowed_export", EXPORT_WITHDRAWN, "lerobot"),
        (EXPORT_WITHDRAWN, "allowed_export", "rlds"),
    ):
        _row(world, eid, first, fmt, 5)
        _row(world, eid, second, fmt, 5)
    assert world.index.episode(eid).allowed_exports == ()


# ---------------------------------------------------------------- Grok self-check findings


def test_grok_1_a_withdrawal_holds_when_the_index_lost_the_episode_row(home, tmp_path):
    """A rebuild from a directory without the raw file drops the episode row and keeps the labels. The meta copy
    a revision mirrored still lists the format; the withdrawal row in the index must still refuse."""
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    (tmp_path / "empty").mkdir()
    world.index.rebuild(tmp_path / "empty", meta=world.platform.meta)
    assert world.index.rows("episode") == []
    world.ds.refresh()
    d = export_decision(world.ds, eid, "lerobot")
    assert not d["allowed"] and "withdrawn" in d["reason"], d
    code, out = run("export", "lerobot", rev.id, "--out", str(tmp_path / "out"), "--raw-dir", str(home))
    assert code == 1 and "withdrawn" in out and not (tmp_path / "out").exists(), out


def test_grok_2_a_session_is_expanded_under_the_writer_lock(home, monkeypatch):
    """An episode that joins the session after the CLI listed it is withdrawn too."""
    import rplat.cli.data as cli
    from dataset_helpers import record_session

    world, (eid,) = captured(home)
    sid = world.index.episode(eid).session_id
    assert run("data", "allow-export", sid, "lerobot")[0] == 0
    checked = cli._check_decider
    late: list[str] = []

    def check_then_add(meta, eps, member):
        checked(meta, eps, member)
        path, ids = record_session(home / "late.mcap", pattern_specs(1), ws=LOCAL)
        world.index.ingest(path)
        with world.index._locked():  # the late episode joins the session being withdrawn, allowed
            snap = world.index.snapshot(("episode", "label"))
            ep = next(r for r in snap["episode"] if r["episode_id"] == ids[0])
            ep["session_id"] = sid
            world.index._commit(
                {
                    "episode": snap["episode"],
                    "label": [
                        *snap["label"],
                        {
                            "workspace_id": LOCAL,
                            "session_id": sid,
                            "episode_id": ids[0],
                            "key": "allowed_export",
                            "value": "lerobot",
                            "member_id": None,
                            "time_ns": 1,
                        },
                    ],
                }
            )
        late.append(ids[0])

    monkeypatch.setattr(cli, "_check_decider", check_then_add)
    code, out = run("--json", "data", "allow-export", "--withdraw", sid, "lerobot")
    assert code == 0, out
    assert sorted(json.loads(out)["episodes"]) == sorted([eid, *late])
    assert all("lerobot" not in world.index.episode(i).allowed_exports for i in (eid, *late))


def test_grok_3_a_grant_after_a_later_withdrawal_still_takes_effect(home, monkeypatch):
    """The clock read earlier than the latest decision: the new one is still recorded as the latest."""
    import time as clock

    world, (eid,) = captured(home)
    world.index.decide_export([eid], "lerobot", allow=True, time_ns=100)
    world.index.decide_export([eid], "lerobot", allow=False, time_ns=200)
    monkeypatch.setattr(clock, "time_ns", lambda: 150)
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 0 and "allowed" in out, out
    assert "lerobot" in world.index.episode(eid).allowed_exports
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0  # and again, the clock still at 150
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    assert "lerobot" in world.index.episode(eid).allowed_exports
    times = [r["time_ns"] for r in export_rows(world, eid)]
    assert times == sorted(times) and len(set(times)) == len(times), times


def test_grok_3_an_explicit_time_that_is_not_the_latest_is_refused(home):
    world, (eid,) = captured(home)
    world.index.decide_export([eid], "lerobot", allow=False, time_ns=200)
    for t in (150, 200):
        with pytest.raises(ValueError, match="not later than"):
            world.index.decide_export([eid], "lerobot", allow=True, time_ns=t)
    assert len(export_rows(world, eid)) == 1


def test_grok_4_a_batch_stopped_after_some_records_can_be_run_again(home, monkeypatch):
    world, ids = captured(home, n=2)
    meta = world.platform.meta
    put, calls = meta.put, []

    def fail_second(record):
        if isinstance(record, Event) and record.type == EXPORT_DECIDED:
            calls.append(record.id)
            if len(calls) == 2:
                raise OSError("disk full on second export_decided")
        return put(record)

    monkeypatch.setattr(meta, "put", fail_second)
    with pytest.raises(OSError, match="disk full"):
        world.index.decide_export(ids, "lerobot", allow=True, meta=meta, time_ns=9)
    assert all(export_rows(world, i) == [] for i in ids)  # no row: nothing allowed
    monkeypatch.setattr(meta, "put", put)
    world.index.decide_export(ids, "lerobot", allow=True, meta=meta, time_ns=9)  # the same decision, run again
    assert all("lerobot" in world.index.episode(i).allowed_exports for i in ids)
    assert len(meta.find(Event, type=EXPORT_DECIDED)) == 2


def test_a_withdrawal_takes_back_a_grant_made_through_add_label_too(home):
    world, (eid,) = captured(home)
    world.index.add_label(eid, "allowed_export", "lerobot")  # the Python path main has
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    world.ds.refresh()
    assert not export_decision(world.ds, eid, "lerobot")["allowed"]


# ---------------------------------------------------------------- refused by name, nothing recorded


def test_an_unknown_format_is_refused_by_name(home):
    world, (eid,) = captured(home)
    before = len(world.index.rows("label"))
    code, out = run("data", "allow-export", eid, "parquet")
    assert code == 2 and "parquet" in out and "lerobot" in out and "rlds" in out, out
    with pytest.raises(ValueError, match="unknown export format 'parquet'"):
        world.index.decide_export([eid], "parquet", allow=True)
    assert len(world.index.rows("label")) == before


@pytest.mark.parametrize("ref", ["ep_000000000000000000000000", "ses_000000000000000000000000", "nonsense"])
def test_an_unknown_ref_is_refused_by_name(home, ref):
    world, (eid,) = captured(home)
    before = len(world.index.rows("label"))
    code, out = run("data", "allow-export", eid, ref, "lerobot")
    assert code == 2 and ref in out, out
    with pytest.raises(KeyError, match="ep_000000000000000000000000"):
        world.index.decide_export([eid, "ep_000000000000000000000000"], "lerobot", allow=True)
    assert len(world.index.rows("label")) == before


def test_an_unknown_licence_refuses_the_grant_for_every_target(home, tmp_path):
    """All or nothing: one blocked episode and nothing is recorded, for it or the clear one beside it."""
    world, (clear,) = captured(home)
    blocked = local_import(world, tmp_path)[0]
    before = len(world.index.rows("label"))
    code, out = run("data", "allow-export", clear, blocked, "lerobot")
    assert code == 1 and "refused" in out and blocked in out and "rights are unknown (license_unknown" in out, out
    assert len(world.index.rows("label")) == before
    assert world.platform.meta.find(Event, type=EXPORT_DECIDED) == []


def test_a_withdrawal_needs_no_clear_licence(home, tmp_path):
    world = World(home)
    blocked = local_import(world, tmp_path)[0]
    code, out = run("data", "allow-export", "--withdraw", blocked, "lerobot")
    assert code == 0, out


def test_unclear_login_state_is_refused_as_license_is(home):
    world, (eid,) = captured(home)
    (home / "login.json").write_text("{invalid")
    before = len(world.index.rows("label"))
    for args in ((eid, "lerobot"), ("--withdraw", eid, "lerobot")):
        code, out = run("data", "allow-export", *args)
        assert code == 1 and "refused" in out, out
    assert len(world.index.rows("label")) == before


# ---------------------------------------------------------------- the same role check as a licence


def _engineer(meta, ws):
    mem = derived_id("mem", ws, "test-engineer")
    if meta.try_get(Workspace, ws) is None:
        meta.put(Workspace(id=ws, workspace_id=ws, name="test workspace"))
    meta.put(
        Member(id=mem, workspace_id=ws, kind="person", display_name="eng@example.com", login_subject="test-engineer")
    )
    meta.put(
        Role(id=derived_id("role", mem, "engineer"), workspace_id=ws, member_id=mem, name="engineer", granted_by=mem)
    )
    return mem


@pytest.mark.parametrize("allow", [True, False])
def test_only_an_admin_decides_exports_in_a_workspace(home, allow):
    world = World(home)
    ids = world.add(pattern_specs(1), name="s0")  # a workspace of its own: the local owner decides nothing there
    meta, ws = world.platform.meta, world.ws
    admin = admin_of(meta, ws)
    world.index.add_label(ids[0], "license", "internal", member_id=admin, meta=meta)
    with pytest.raises(RightsRefused, match="holds \\['engineer'\\]"):
        world.index.decide_export(ids, "lerobot", allow=allow, member_id=_engineer(meta, ws), meta=meta)
    with pytest.raises(RightsRefused, match="not the plain local workspace"):
        world.index.decide_export(ids, "lerobot", allow=allow)  # no member named, not the local workspace
    assert export_rows(world, ids[0]) == []
    assert world.index.decide_export(ids, "lerobot", allow=allow, member_id=admin, meta=meta) == (admin, ids)
    assert export_rows(world, ids[0])[0]["member_id"] == admin


def test_the_cli_refuses_another_workspace_with_nobody_signed_in(home):
    world = World(home)
    ids = world.add(pattern_specs(1), name="s0")
    code, out = run("data", "allow-export", ids[0], "lerobot")
    assert code == 1 and "local owner decides only in" in out, out


# ---------------------------------------------------------------- shown in audit and lineage


def test_audit_and_lineage_show_the_grant_and_the_withdrawal(home):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    (owner,) = owners(world.platform.meta)
    world.ds.refresh()
    rid = world.revise([{"step": "curate"}]).revision.id
    for cmd in ("audit", "lineage"):
        code, out = run("--json", "data", cmd, rid, "--raw-dir", str(home))
        assert code == 0, out
        got = [(x["episode_id"], x["format"], x["action"], x["member_id"]) for x in json.loads(out)["exports"]]
        assert got == [(eid, "lerobot", "allowed", owner.id), (eid, "lerobot", "withdrawn", owner.id)], (cmd, out)
        code, out = run("data", cmd, rid, "--raw-dir", str(home))
        assert "lerobot export allowed by" in out and "lerobot export withdrawn by" in out, (cmd, out)


# ---------------------------------------------------------------- check then act


def test_a_licence_that_turns_unknown_after_the_cli_checks_still_refuses_the_grant(home, monkeypatch):
    """The licence is read again under the index writer lock, in the same step as the write."""
    from export_helpers import side_door_license

    import rplat.cli.data as cli

    world, (eid,) = captured(home)
    checked = cli._check_decider

    def check_then_change(meta, eps, member):
        checked(meta, eps, member)
        side_door_license(world.index, eid, "unknown")  # lands between the CLI's checks and the write

    monkeypatch.setattr(cli, "_check_decider", check_then_change)
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 1 and "rights are unknown" in out, out
    assert export_rows(world, eid) == [] and world.platform.meta.find(Event, type=EXPORT_DECIDED) == []


# ---------------------------------------------------------------- round 1 review findings


def _grant_revise_withdraw(home):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    world.ds.refresh()
    rev = world.revise([{"step": "curate"}]).revision  # its meta copy lists lerobot
    return world, eid, rev


def test_r1_1_a_withdrawal_holds_when_the_export_reads_an_empty_index(home, tmp_path):
    """Codex P1: the withdrawal was read from the index alone, and ``--index`` can point anywhere. The meta store's
    ``export_decided`` record is the durable one, so it refuses whatever index the export reads."""
    world, eid, rev = _grant_revise_withdraw(home)
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    (tmp_path / "empty-index").mkdir()
    code, out = run(
        "export",
        "lerobot",
        rev.id,
        "--out",
        str(tmp_path / "out"),
        "--raw-dir",
        str(home),
        "--index",
        str(tmp_path / "empty-index"),
    )
    assert code == 1 and eid in out and "withdrawn" in out and "meta store" in out, out
    assert not (tmp_path / "out").exists()


def test_r1_1_a_withdrawal_holds_when_the_export_reads_an_index_copied_before_it(home, tmp_path):
    import shutil

    world, eid, rev = _grant_revise_withdraw(home)
    shutil.copytree(world.index.root, tmp_path / "old-index")  # still says allowed
    assert run("data", "allow-export", "--withdraw", eid, "lerobot")[0] == 0
    code, out = run(
        "export",
        "lerobot",
        rev.id,
        "--out",
        str(tmp_path / "out"),
        "--raw-dir",
        str(home),
        "--index",
        str(tmp_path / "old-index"),
    )
    assert code == 1 and "withdrawn" in out and not (tmp_path / "out").exists(), out


def test_r1_1_a_grant_after_a_recorded_withdrawal_with_no_row_still_stands(home, monkeypatch):
    """A withdrawal record left in the meta store with no row (a stopped run) now refuses exports, so a later grant
    must be timed after it, or the command would report an allowed export that does not stand."""
    import time as clock

    from rplat.data.index import export_decision_event

    world, (eid,) = captured(home)
    (owner,) = owners(world.platform.meta)
    world.platform.meta.put(export_decision_event(LOCAL, eid, "lerobot", False, owner.id, 500))  # no label row
    world.ds.refresh()
    assert not export_decision(world.ds, eid, "lerobot")["allowed"]
    monkeypatch.setattr(clock, "time_ns", lambda: 400)  # the clock reads behind that record
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 0, out
    (row,) = export_rows(world, eid)
    assert row["time_ns"] == 501
    with pytest.raises(ValueError, match="not later than"):
        world.index.decide_export([eid], "rlds", allow=True, time_ns=500)


def test_r1_1_an_export_decision_record_that_does_not_check_out_refuses_by_name(home):
    world, (eid,) = captured(home)
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    forged = derived_id("ev", "forged")  # an id its content does not derive: no record decide_export wrote
    world.platform.meta.put(
        Event(
            id=forged,
            workspace_id=LOCAL,
            type=EXPORT_DECIDED,
            episode_id=eid,
            data={"episode_id": eid, "format": "lerobot", "action": "allowed"},
        )
    )
    world.ds.refresh()
    d = export_decision(world.ds, eid, "lerobot")
    assert not d["allowed"] and forged in d["reason"], d


def _set_rights(world, eid, **rights):
    """Rights written straight onto the index's episode row, as an import or a rebuild could leave them."""
    from rplat.schema import Episode

    with world.index._locked():
        snap = world.index.snapshot(("episode",))
        for row in snap["episode"]:
            if row["episode_id"] == eid:
                ep = Episode.model_validate_json(row["record_json"])
                row["record_json"] = ep.model_copy(
                    update={"rights": ep.rights.model_copy(update=rights)}
                ).model_dump_json()
        world.index._commit({"episode": snap["episode"]})


@pytest.mark.parametrize(
    ("rights", "fmt", "why"),
    [
        ({"restrictions": ("no_export",)}, "rlds", "rights restrict exports (no_export)"),
        ({"restrictions": ("no_export:lerobot",)}, "lerobot", "rights restrict exports (no_export:lerobot)"),
        ({"provenance": "unknown"}, "lerobot", "rights are unknown (provenance is 'unknown')"),
    ],
)
def test_r1_2_a_grant_is_refused_by_the_exporters_own_rights_rule(home, rights, fmt, why):
    world, (eid,) = captured(home)
    _set_rights(world, eid, **rights)
    code, out = run("data", "allow-export", eid, fmt)
    assert code == 1 and "refused" in out and eid in out and why in out, out
    assert export_rows(world, eid) == [] and world.platform.meta.find(Event, type=EXPORT_DECIDED) == []
    from rplat.data.rights import export_rights_problem

    assert export_rights_problem(world.index.episode(eid), fmt) == why  # the export's own rule, word for word


def test_r1_2_a_restriction_on_one_format_leaves_the_others(home):
    world, (eid,) = captured(home)
    _set_rights(world, eid, restrictions=("no_export:rlds",))
    assert run("data", "allow-export", eid, "lerobot")[0] == 0
    assert run("data", "allow-export", eid, "rlds")[0] == 1


def test_r1_2_a_grant_on_a_capture_with_no_licence_is_refused_and_a_later_licence_turns_nothing_on(home, tmp_path):
    """Live lane: every `rplat run` capture has no licence. The grant said allowed, the export refused, and a later
    `rplat data license` switched the earlier grant on with no export decision."""
    world = World(home)
    world.ws = LOCAL
    (eid,) = world.add(pattern_specs(1), name="s0")
    assert world.index.episode(eid).rights.license is None
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 1 and "rights are unknown (license is None)" in out and "rplat data license" in out, out
    assert export_rows(world, eid) == [] and world.platform.meta.find(Event, type=EXPORT_DECIDED) == []
    assert run("data", "license", eid, "internal")[0] == 0
    world.ds.refresh()
    assert "lerobot" not in world.index.episode(eid).allowed_exports
    code, out = export(world, tmp_path, "o")
    assert code == 1 and "does not allow a lerobot export" in out, out


def test_r1_3_no_revise_hint_when_no_revision_holds_the_episodes(home):
    """`rplat run` puts each captured episode into the meta store before any revision exists: that copy is no
    revision, so there is nothing to revise again."""
    world, (eid,) = captured(home)
    world.ds.mirror([world.index.episode(eid)])  # what a capture leaves
    code, out = run("--json", "data", "allow-export", eid, "lerobot")
    assert code == 0 and json.loads(out)["revise_again"] == [], out
    code, out = run("data", "allow-export", eid, "rlds")
    assert code == 0 and "revise" not in out, out


def test_r1_3_the_hint_says_a_new_revise_reaches_older_revisions_too(home, tmp_path):
    """Revisions share the meta store's one copy of each episode, which the latest revise writes: after the grant,
    one new revise lets the older revision export too. The hint says that, and names the revision."""
    world, (eid,) = captured(home)
    old = world.revise([{"step": "curate"}]).revision
    code, out = run("--json", "data", "allow-export", eid, "lerobot")
    assert code == 0 and json.loads(out)["revise_again"] == [eid] and old.id in json.loads(out)["revisions"], out
    code, out = run("data", "allow-export", eid, "lerobot")
    assert code == 0 and old.id in out and "keeps its own copy" not in out, out
    assert "older revisions" in out, out
    code, out = run("export", "lerobot", old.id, "--out", str(tmp_path / "o1"), "--raw-dir", str(home))
    assert code == 1 and "then run rplat data revise" in out, out
    world.ds.refresh()
    world.revise([{"step": "curate"}])
    code, out = run("export", "lerobot", old.id, "--out", str(tmp_path / "o2"), "--raw-dir", str(home))
    assert code == 0, out  # what the hint said
