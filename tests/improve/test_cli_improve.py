"""A11 commands: ladder, recipe, preflight, queue, ledger, advise, promote, promotion."""
from __future__ import annotations

import json

import pytest
import yaml
from a10_kit import WS
from a11_kit import better, people
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.improve.ladder import RUNGS
from rplat.schema import Event, Promotion


@pytest.fixture
def cli(pair, monkeypatch):
    p, pr = pair
    monkeypatch.setenv("RPLAT_HOME", str(pr.home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN", "RPLAT_ALLOW_FAKE_LOGIN"):
        monkeypatch.delenv(k, raising=False)

    def run(*args, code=0):
        r = CliRunner().invoke(build_app(), [str(a) for a in args])
        assert r.exit_code == code, r.output
        return r

    run.p, run.pr = p, pr
    return run


def js(r):
    return json.loads(r.stdout)


def recipe_file(tmp_path, rung=0, **train):
    d = dict(RUNGS[rung].default_recipe)
    d["train"] = {**d["train"], "steps": 20, **train}
    path = tmp_path / f"r{rung}.yaml"
    path.write_text(yaml.safe_dump(d))
    return path


def settings(tmp_path, text):
    path = tmp_path / "improve.yaml"
    path.write_text(text)
    return path


def test_ladder_and_recipes(cli, tmp_path):
    out = js(cli("ladder", "--json"))
    assert [r["number"] for r in out["rungs"]] == [1, 2, 3, 4, 5, 6] and out["planned"]
    f = recipe_file(tmp_path)
    a = js(cli("recipe", "add", f, "--json"))
    assert a["made"] and a["version"] == 1
    assert js(cli("recipe", "add", f, "--json"))["made"] is False
    assert [r["version"] for r in js(cli("recipe", "list", "--json"))] == [1]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({**RUNGS[0].default_recipe, "rung": 7}))
    assert "no rung" in cli("recipe", "add", bad, code=2).output


def test_preflight_passes_and_fails_by_name(cli, tmp_path):
    f = recipe_file(tmp_path)
    out = js(cli("preflight", "--recipe", f, "--revision", cli.pr.revision, "--json"))
    assert out["ok"] and out["estimate"]["amount"] == "0.00"
    r = cli("preflight", "--recipe", f, "--revision", "ds_0000000000000001", code=2)
    assert "preflight FAILED" in r.output and "no dataset revision" in r.output


def test_queue_runs_a_free_job_and_the_ledger_shows_it(cli, tmp_path):
    f = recipe_file(tmp_path)
    out = js(cli("queue", "run", "--recipe", f, "--revision", cli.pr.revision, "--member", cli.pr.member, "--json"))
    assert out["status"] == "succeeded" and out["actual"] == "0.00" and out["checkpoint_id"]
    led = cli("ledger")
    assert "total cap 0.00 USD  ask above 5.00 USD" in led.output
    assert "spent 0.00 of 0.00 USD" in led.output and "#1 actual" in led.output
    s = js(cli("ledger", "--json"))
    assert s["ok"] and [r["kind"] for r in s["rows"]] == ["estimate", "actual"]


def test_ledger_approve_without_a_login_is_refused_by_name(cli, monkeypatch):
    from rplat.improve.ledger import request_approval
    from a11_kit import estimate

    req = request_approval(cli.p.meta, WS, estimate("7.50"), requested_by=cli.pr.member)
    monkeypatch.setenv("RPLAT_APPROVE", "1")  # never a yes
    r = cli("ledger", "approve", req.id, code=2)
    assert "no_signed_in_member" in r.output and "B12" in r.output
    assert cli.p.meta.find(Event, type="spend_approved") == []
    assert "no_such_request" in cli("ledger", "approve", "ev_0000000000000001", code=2).output


def test_ledger_approve_by_a_signed_in_person_and_not_by_an_agent(cli, monkeypatch):
    from rplat.cli import login as login_cli
    from rplat.improve.ledger import request_approval
    from a11_kit import estimate

    ppl = people(cli.p.meta, WS)
    monkeypatch.setattr(login_cli, "_login", lambda: ppl.login)
    req = request_approval(cli.p.meta, WS, estimate("7.50"), requested_by=cli.pr.member)
    monkeypatch.setenv("RPLAT_TOKEN", ppl.agent)
    assert "agent_cannot_approve" in cli("ledger", "approve", req.id, code=2).output
    monkeypatch.setenv("RPLAT_TOKEN", ppl.alice)
    out = js(cli("ledger", "approve", req.id, "--json"))
    assert out["member_id"] == ppl.alice_member and out["amount"] == "7.50"
    reqs = js(cli("ledger", "requests", "--json"))
    assert reqs[0]["approvals"] == [out["approval_id"]]


def test_ledger_approve_when_the_login_service_cannot_be_asked_is_refused_by_name(cli, monkeypatch):
    """Supabase down or rate limiting: a named refusal on one line, never a traceback, and no yes written."""
    from rplat.cli import login as login_cli
    from rplat.improve.ledger import request_approval
    from rplat.slots.base import LoginUnavailable
    from a11_kit import estimate

    ppl = people(cli.p.meta, WS)

    def down(token):
        raise LoginUnavailable("supabase GET /auth/v1/user: HTTP 429", rate_limited=True)

    monkeypatch.setattr(ppl.login, "verify_fresh", down, raising=False)
    monkeypatch.setattr(ppl.login, "verify", down)
    monkeypatch.setattr(login_cli, "_login", lambda: ppl.login)
    req = request_approval(cli.p.meta, WS, estimate("7.50"), requested_by=cli.pr.member)
    monkeypatch.setenv("RPLAT_TOKEN", ppl.alice)
    r = cli("ledger", "approve", req.id, code=2)
    assert "login_unavailable" in r.output and "Traceback" not in r.output and r.exception is not None
    assert not isinstance(r.exception, LoginUnavailable)
    assert cli.p.meta.find(Event, type="spend_approved") == []


def test_a_broken_settings_file_shows_on_the_ledger(cli, tmp_path):
    s = settings(tmp_path, 'spend: {total_cap: 50.5, ask_above: "5"}\n')
    r = cli("ledger", "--settings", s)
    assert "settings problem (paid jobs refused)" in r.output and "string" in r.output


def test_advise_prints_a_recommendation_only(cli):
    b = better(meta=cli.p.meta, ws=WS)
    out = js(cli("advise", b.c.id, "--rung", "1", "--json"))
    assert out["verdict"] == "continue" and out["recommendation_only"] is True
    assert "nothing was started" in cli("advise", b.c.id, "--rung", "2").output
    assert "no rung" in cli("advise", b.c.id, "--rung", "7", code=2).output


def test_promote_check_and_history(cli, tmp_path):
    pr = cli.pr
    out = js(cli("promote", pr.good, "--station", "sim6", "--member", pr.member, "--json"))
    assert out["action"] == "promote" and out["previous_checkpoint_id"] is None
    r = cli("promote", pr.worse, "--station", "sim6", "--member", pr.member)
    assert f"baseline (last good) {pr.good}" in r.output
    r = cli("promotion", "check", "--station", "sim6", "--member", pr.member, code=2)
    assert "no improve settings file" in r.output
    s = settings(tmp_path, "regression: {metric: success_rate, max_drop: 0.5, pairs: 1, episode_s: 0.5}\n")
    r = CliRunner().invoke(build_app(), ["promotion", "check", "--station", "sim6", "--member", pr.member,
                                         "--settings", str(s), "--json"])
    assert r.exit_code in (0, 3), r.output  # 0 passed, 3 regressed and restored: one real trial pair decides
    out = json.loads(r.stdout)
    assert out["status"] in ("passed", "regressed") and "load average" in out["load_before"]
    h = js(cli("promotion", "history", "--station", "sim6", "--json"))
    assert [x["action"] for x in h["rows"]][:2] == ["promote", "promote"]
    assert len(cli.p.meta.find(Promotion)) == len(h["rows"])


def test_promote_refuses_an_unknown_station_and_a_mismatched_config(cli, tmp_path):
    pr = cli.pr
    assert "unknown station" in cli("promote", pr.good, "--station", "so101", "--member", pr.member,
                                    code=2).output
    c = tmp_path / "st.yaml"
    c.write_text("station: sim7\n")
    r = CliRunner().invoke(build_app(), ["promote", pr.good, "--station", "sim6", "--member", pr.member,
                                         "--config", str(c)])
    assert r.exit_code == 2 and cli.p.meta.find(Promotion) == []


def test_promote_refuses_fakes_when_not_allowed(cli, monkeypatch):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    r = cli("promote", cli.pr.good, "--station", "sim6", "--member", cli.pr.member, code=2)
    assert "fake" in r.output.lower()
    assert cli.p.meta.find(Promotion) == []
