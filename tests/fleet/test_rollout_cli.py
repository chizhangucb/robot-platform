"""`rplat rollout` end to end: who acts is the signed-in member or the local owner, never a typed id; real regression
checks through run_sim_session on fleet stations; exit codes say done, held, rolled back or refused."""
from __future__ import annotations

import json
import re

from rollout_kit import WS, seeded
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.improve import promote as pm
from rplat.improve.promote import history
from rplat.schema import Event, Rollout, Station

PLAIN = {"FORCE_COLOR": None, "NO_COLOR": "1", "COLUMNS": "200"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def cli(*args):
    r = CliRunner().invoke(build_app(), [str(a) for a in args], env=PLAIN)
    r.plain = ANSI.sub("", r.output)
    return r


def rule(home, pairs=1, episode_s=1.0):
    (home / "improve.yaml").write_text(f"regression: {{metric: success_rate, max_drop: 0.1, pairs: {pairs}, "
                                       f"episode_s: {episode_s}}}\n")


def runs(p, name):
    st = next(s for s in p.meta.find(Station, name=name) if s.workspace_id == WS)
    return history(p.meta, WS, st.id).runnable(name)[0]


def test_the_local_owner_rolls_a_checkpoint_out_with_real_checks(fleet, home, monkeypatch):
    p, f = fleet
    for k in ("RPLAT_TOKEN", "RPLAT_LOGIN"):
        monkeypatch.delenv(k, raising=False)
    rule(home)
    r = cli("rollout", "start", f.good2, "-t", "t", "--station", "t-01", "--station", "t-02", "--json")
    assert r.exit_code == 0, r.plain
    d = json.loads(r.stdout)
    assert d["status"] == "done" and d["timing"]["seconds"] > 0 and len(d["timing"]["load_before"]) == 3
    checked = [s for stage in d["stages"] for s in stage]
    assert [(s["station"], s["state"], s["runs"]) for s in checked] == [("t-01", "passed", f.good2),
                                                                         ("t-02", "passed", f.good2)]
    for s in checked:  # a real comparison: trials that ran on the station, through System 0
        c = p.meta.get(Event, s["check_event_id"])
        assert c.data["comparison_id"] == s["comparison_id"] and c.data["pairs"] == 1
    owner = p.meta.get(Rollout, d["rollout_id"])
    started = p.meta.get(Event, d["events"][0]["id"])
    assert started.data["started_by"].startswith("mem_") and started.data["started_by"] != f.alice
    assert owner.status == "done" and runs(p, "t-03") == f.good  # not in the rollout: untouched
    text = cli("rollout", "status", d["rollout_id"])
    assert text.exit_code == 0 and "DONE" in text.plain and "t-02" in text.plain and "comparison cmp_" in text.plain
    listed = json.loads(cli("rollout", "status", "--json").stdout)
    assert [x["rollout_id"] for x in listed["rollouts"]] == [d["rollout_id"]]


def test_a_regression_at_the_canary_exits_3_and_only_the_canary_changed(fleet, home, monkeypatch):
    p, f = fleet
    for k in ("RPLAT_TOKEN", "RPLAT_LOGIN"):
        monkeypatch.delenv(k, raising=False)
    rule(home, pairs=3)
    canary = next(s for s in p.meta.find(Station, name="t-01") if s.workspace_id == WS)
    monkeypatch.setattr(pm, "run_plan", lambda platform, plan, **kw: seeded(regress={canary.id})(platform, plan))
    r = cli("rollout", "start", f.worse, "-t", "t")
    assert r.exit_code == 3, r.plain
    assert "ROLLED_BACK" in r.plain and "t-01" in r.plain
    assert runs(p, "t-01") == f.good
    for n in f.names[1:]:
        st = next(s for s in p.meta.find(Station, name=n) if s.workspace_id == WS)
        assert [x.checkpoint_id for x in history(p.meta, WS, st.id).rows] == [f.good]


def test_a_signed_in_operator_is_refused_and_nothing_is_recorded(fleet, home, monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improve"))
    from a11_kit import sign_in

    from rplat.adapters.login.fake import FakeLogin
    from rplat.cli import login as login_cli

    p, f = fleet
    rule(home)
    login = FakeLogin()
    monkeypatch.setattr(login_cli, "_login", lambda: login)
    monkeypatch.setenv("RPLAT_TOKEN", sign_in(login, "oscar@example.com"))
    r = cli("rollout", "start", f.good2, "-t", "t")
    assert r.exit_code == 2 and "holds ['operator']; a rollout needs admin" in r.plain, r.plain
    assert p.meta.find(Rollout) == []
    monkeypatch.setenv("RPLAT_TOKEN", sign_in(login, "alice@example.com"))  # an Admin, signed in: allowed
    r = cli("rollout", "start", f.good2, "-t", "t", "--station", "t-01", "--json")
    assert r.exit_code == 0, r.plain
    assert p.meta.get(Event, json.loads(r.stdout)["events"][0]["id"]).data["started_by"] == f.alice


def test_refusals_before_anything_changes(fleet, home, monkeypatch):
    p, f = fleet
    for k in ("RPLAT_TOKEN", "RPLAT_LOGIN"):
        monkeypatch.delenv(k, raising=False)
    r = cli("rollout", "start", f.good2, "-t", "t")  # no regression rule anywhere
    assert r.exit_code == 2 and "no improve settings file" in r.plain, r.plain
    rule(home)
    r = cli("rollout", "start", f.good2, "-t", "t", "--stages", "1,x")
    assert r.exit_code == 2 and "stage sizes" in r.plain
    r = cli("rollout", "start", f.good2, "-t", "nope")
    assert r.exit_code == 2 and "no template named 'nope'" in r.plain
    (home / "login.json").write_text("not json")  # unclear login state never means nobody is signed in
    r = cli("rollout", "start", f.good2, "-t", "t")
    assert r.exit_code == 2 and "login state is unclear" in r.plain, r.plain
    (home / "login.json").unlink()
    assert p.meta.find(Rollout) == []
    r = cli("rollout", "status", "ro_0000000000000000")
    assert r.exit_code == 1 and "no rollout" in r.plain


def test_a_held_rollout_exits_1_resumes_and_aborts(fleet, home, monkeypatch):
    p, f = fleet
    for k in ("RPLAT_TOKEN", "RPLAT_LOGIN"):
        monkeypatch.delenv(k, raising=False)
    rule(home, pairs=2)
    st2 = next(s for s in p.meta.find(Station, name="t-02") if s.workspace_id == WS)
    monkeypatch.setattr(pm, "run_plan", lambda platform, plan, **kw: seeded(incomplete={st2.id})(platform, plan))
    r = cli("rollout", "start", f.good2, "-t", "t", "--json")
    assert r.exit_code == 1, r.plain
    d = json.loads(r.stdout)
    assert d["status"] == "halted" and any("t-02" in x for x in d["reasons"])
    r = cli("rollout", "resume", d["rollout_id"])  # still incomplete: still held
    assert r.exit_code == 1 and "HALTED" in r.plain
    r = cli("rollout", "abort", d["rollout_id"], "--reason", "t-02 cannot be judged")
    assert r.exit_code == 3, r.plain  # rolled back, as resume says it
    assert p.meta.get(Rollout, d["rollout_id"]).status == "rolled_back"
    assert {runs(p, n) for n in f.names} == {f.good}
    r = cli("rollout", "resume", d["rollout_id"], "--json")  # finished: reads back, changes nothing
    assert r.exit_code == 3 and json.loads(r.stdout)["status"] == "rolled_back"
