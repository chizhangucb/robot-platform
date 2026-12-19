"""`rplat judge validate`, `rplat judge list`, and `rplat eval compare` refusing a judge that does not count."""

from __future__ import annotations

import json

import pytest
from _helpers.judge_kit import record_verdicts, write_session
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.index import Index
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import Comparison, InitialCondition, Judge, Trial, new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

runner = CliRunner()
MIXED = ["success", "failure"] * 25


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return Platform()


def cli(*args):
    return runner.invoke(build_app(), list(args))


def test_validate_rule_against_sim_truth_reports_agreement_with_its_interval(plat):
    sid, _ = write_session(plat, MIXED)
    r = cli("judge", "validate", "rule", "--against", "sim_truth", "--session", sid)
    assert r.exit_code == 0, r.output
    assert "agrees on 50 of 50" in r.output and "95% interval [0.929, 1.000]" in r.output
    assert "VALIDATED" in r.output
    (rec,) = plat.meta.find(Judge, adapter="rule")
    assert rec.validated and rec.kind == "rule"


def test_validate_json_and_a_second_run_reuses_the_judge(plat):
    sid, _ = write_session(plat, MIXED)
    first = json.loads(cli("--json", "judge", "validate", "rule", "--against", "sim_truth", "--session", sid).output)
    second = json.loads(cli("--json", "judge", "validate", "rule", "--against", "sim_truth", "--session", sid).output)
    assert first["judge_id"] == second["judge_id"] and first["passed"] and first["n_agree"] == 50
    assert first["event_id"] != second["event_id"] and len(plat.meta.find(Judge)) == 1


def test_not_validated_exits_1_with_the_reason(plat):
    sid, _ = write_session(plat, ["success", "failure"] * 5)
    r = cli("judge", "validate", "rule", "--against", "sim_truth", "--session", sid)
    assert r.exit_code == 1 and "NOT VALIDATED" in r.output and "lower end" in r.output


@pytest.mark.parametrize(
    "args,want",
    [
        (["nope", "--against", "sim_truth"], "no judge adapter 'nope'"),
        (["rule", "--against", "nope"], "no judge adapter 'nope'"),
        (["jdg_0000000000000000", "--against", "sim_truth"], "no judge jdg_0000000000000000"),
        (["fake", "--against", "sim_truth"], "is a fake"),
    ],
)
def test_unknown_judges_and_fakes_exit_2(plat, args, want):
    sid, _ = write_session(plat, MIXED)
    r = cli("judge", "validate", *args, "--session", sid)
    assert r.exit_code == 2 and want in r.output


def test_an_unknown_session_exits_2_and_writes_nothing(plat):
    r = cli("judge", "validate", "rule", "--against", "sim_truth", "--session", "ses_0000000000000000")
    assert r.exit_code == 2 and "no session" in r.output and plat.meta.find(Judge) == []


def test_a_reference_that_is_not_a_reference_is_refused(plat):
    sid, _ = write_session(plat, MIXED)
    r = cli("judge", "validate", "value", "--against", "rule", "--session", sid)
    assert r.exit_code == 1 and "a reference is" in r.output
    assert plat.meta.find(Judge) == []  # a judge made for a refused validation is never stored


def plan_with_trials(plat, judge_id, ep_ids):
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(len(ep_ids) // 2)],
            checkpoint_ids=[a, b],
            judge_id=judge_id,
        )
    )
    trials = [
        plat.meta.put(
            Trial(
                workspace_id=WS,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=s.contender == b,
                judge_id=judge_id,
                episode_id=ep_ids[s.index],
            )
        )
        for s in plan.trials
    ]
    record_verdicts(plat, Index(plat.home / "index"), judge_id, trials)  # the judge's verdicts, in the index
    return plan, a, b


def test_compare_refuses_an_unvalidated_judge_then_accepts_it_once_validated_apart(plat):
    rec = plat.meta.put(Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule"))
    _, eps = write_session(plat, ["success"] * 8)
    plan, a, b = plan_with_trials(plat, rec.id, eps)
    r = cli("eval", "compare", a, b, "--plan", plan.id, "--save")
    assert r.exit_code == 1 and "does not count" in r.output and "not validated" in r.output
    assert plat.meta.find(Comparison) == []
    vsid, _ = write_session(plat, MIXED)
    assert cli("judge", "validate", rec.id, "--against", "sim_truth", "--session", vsid).exit_code == 0
    r = cli("eval", "compare", a, b, "--plan", plan.id, "--save")
    assert r.exit_code == 0, r.output
    assert f"judge {rec.id}: validated" in r.output and len(plat.meta.find(Comparison)) == 1


def test_validation_refuses_a_session_the_judge_scored(plat):
    rec = plat.meta.put(Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule"))
    sid, eps = write_session(plat, MIXED)
    plan_with_trials(plat, rec.id, eps[:8])
    r = cli("judge", "validate", rec.id, "--against", "sim_truth", "--session", sid)
    assert r.exit_code == 1 and "separate sessions" in r.output
    assert plat.meta.get(Judge, rec.id).validated is False


def test_list_shows_which_judges_count(plat):
    sid, _ = write_session(plat, MIXED)
    cli("judge", "validate", "rule", "--against", "sim_truth", "--session", sid)
    plat.meta.put(Judge(workspace_id=WS, name="value", kind="model", adapter="value"))
    data = json.loads(cli("--json", "judge", "list").output)
    by = {j["adapter"]: j for j in data["judges"]}
    assert by["rule"]["counts"] and by["rule"]["validated_on"] == [sid] and by["rule"]["agreement"] == 1.0
    assert not by["value"]["counts"] and "not validated" in by["value"]["why"]
