"""`rplat agent key/calls/serve/compare`, and switching planner as a planner config plus a comparison."""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app

runner = CliRunner()


def run(*args):
    return runner.invoke(build_app(), list(args))


@pytest.fixture(autouse=True)
def _fakes(monkeypatch):
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")  # sim6 is a simulated (fake) robot


def test_keys_from_the_cli_are_shown_once_listed_without_secrets_and_revoked(platform):
    from rplat.schema import Event

    r = run("agent", "key", "add", "--station", "sim6", "--level", "R1", "--name", "bot", "--json")
    assert r.exit_code == 0, r.output
    made = json.loads(r.output)
    assert made["key"].startswith("rplat_ak_") and made["level"] == "R1"
    listed = run("agent", "key", "list", "--json")
    assert made["key"] not in listed.output and made["key_id"] in listed.output
    assert run("agent", "key", "revoke", made["key_id"]).exit_code == 0
    assert json.loads(run("agent", "key", "list", "--json").output)[0]["revoked_ns"]
    assert run("agent", "key", "revoke", "nope").exit_code == 1
    issued = platform.meta.find(Event, type="agent_key_issued")
    assert issued and made["key"].split(".", 1)[1] not in repr(issued[0].data)
    assert platform.meta.find(Event, type="agent_key_revoked")


def test_key_add_refuses_unknown_levels_and_stations(platform):
    assert run("agent", "key", "add", "--station", "sim6", "--level", "R3").exit_code == 2
    assert run("agent", "key", "add", "--station", "so101", "--level", "R0").exit_code == 2


def test_serve_refuses_a_non_loopback_host_and_unknown_station(platform):
    r = run("agent", "serve", "--station", "sim6", "--transport", "http", "--host", "0.0.0.0", "--port", "20301")
    assert r.exit_code == 2 and "loopback" in r.output
    assert run("agent", "serve", "--station", "so101").exit_code == 2
    assert run("agent", "serve", "--station", "sim6", "--transport", "smoke").exit_code == 2


def test_serve_refuses_a_planner_that_cannot_run_here_naming_its_key(platform, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = run("agent", "serve", "--station", "sim6", "--planner", "frontier", "--transport", "http", "--port", "20302")
    assert r.exit_code == 2 and "ANTHROPIC_API_KEY" in r.output


def test_calls_lists_the_log(server, issue):
    k = issue("R0")
    server.call(k, "cell_status_v1")
    r = run("agent", "calls", "--json")
    assert r.exit_code == 0, r.output
    rows = json.loads(r.output)
    assert [x["type"] for x in rows] == ["agent_call", "agent_call_end"] and rows[1]["outcome"] == "ok"


def test_switching_planner_is_a_config_and_a_comparison(platform):
    """rule plans sweep then retract; none plans every skill, which the cell refuses (move_to needs a target), so
    none fails the task: judged False, not left out."""
    from rplat.schema import Comparison, Episode, PlannerConfig, Trial, TrialPlan

    r = run(
        "agent",
        "compare",
        "--station",
        "sim6",
        "--baseline",
        "none",
        "--candidate",
        "rule",
        "--pairs",
        "1",
        "--episode-s",
        "10",
        "--json",
    )
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["p_baseline"] == 0.0 and out["p_candidate"] == 1.0 and out["pairs_judged"] == 1
    plan = platform.meta.get(TrialPlan, out["plan_id"])
    assert (
        set(plan.planner_config_ids) == {out["baseline"]["planner_config_id"], out["candidate"]["planner_config_id"]}
        and not plan.checkpoint_ids
    )
    trials = {t.planner_config_id: t for t in platform.meta.find(Trial, plan_id=plan.id)}
    ran = trials[out["candidate"]["planner_config_id"]]
    ep = platform.meta.get(Episode, ran.episode_id)
    assert ep.planner_config_id == ran.planner_config_id and ep.trial_plan_id == plan.id
    assert trials[out["baseline"]["planner_config_id"]].episode_id is None
    assert platform.meta.get(Comparison, out["comparison_id"])
    assert platform.meta.get(PlannerConfig, out["candidate"]["planner_config_id"]).adapter == "rule"


def test_a_refused_plan_counts_from_its_refusal_record(platform):
    """CHI-1176: the none planner's plan is refused, so its trial has no episode; the comparison counts it as a
    failure from the cell's planner_refusal record (ADR 0021), and the stored comparison stands on it."""
    from rplat.data.index import Index
    from rplat.eval.compare import ResultError, comparison_standing, compare
    from rplat.eval.provenance import REFUSAL_EVENT, refusal_event_id
    from rplat.schema import Comparison, Event, Trial, TrialPlan

    r = run(
        "agent",
        "compare",
        "--station",
        "sim6",
        "--baseline",
        "none",
        "--candidate",
        "rule",
        "--pairs",
        "1",
        "--episode-s",
        "10",
        "--json",
    )
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    plan = platform.meta.get(TrialPlan, out["plan_id"])
    trials = sorted(platform.meta.find(Trial, plan_id=plan.id), key=lambda t: t.index)
    refused = next(t for t in trials if t.planner_config_id == out["baseline"]["planner_config_id"])
    ev = platform.meta.get(Event, refusal_event_id(plan.id, refused.index))
    assert ev.type == REFUSAL_EVENT and ev.data["trial_id"] == refused.id and ev.data["outcome"] == "failure"
    assert refused.success is False and refused.episode_id is None and refused.judge_id is None
    idx = Index(platform.home / "index")
    c = platform.meta.get(Comparison, out["comparison_id"])
    assert comparison_standing(platform.meta, idx, c)["counts"]
    a, b = out["baseline"]["planner_config_id"], out["candidate"]["planner_config_id"]
    forged = [t.model_copy(update={"success": True}) if t.id == refused.id else t for t in trials]
    with pytest.raises(ResultError, match="its planner's refusal is recorded"):
        compare(plan, forged, a, b, meta=platform.meta, index=idx)


def test_a_recorded_refusal_cannot_be_pointed_at_another_episode_or_a_judge(platform):
    """Grok self-check probe: a refused trial re-pointed at the candidate's successful episode (or a reference judge)
    and saying success counted p_baseline 1.0. A recorded refusal binds its trial."""
    from rplat.data.index import Index
    from rplat.eval.compare import ResultError, compare
    from rplat.schema import Judge, Trial, TrialPlan

    out = json.loads(
        run(
            "agent",
            "compare",
            "--station",
            "sim6",
            "--baseline",
            "none",
            "--candidate",
            "rule",
            "--pairs",
            "1",
            "--episode-s",
            "10",
            "--json",
        ).output
    )
    plan = platform.meta.get(TrialPlan, out["plan_id"])
    a, b = out["baseline"]["planner_config_id"], out["candidate"]["planner_config_id"]
    trials = {t.planner_config_id: t for t in platform.meta.find(Trial, plan_id=plan.id)}
    idx = Index(platform.home / "index")
    ref = platform.meta.put(
        Judge(workspace_id=plan.workspace_id, name="sim_truth", kind="ground_truth", adapter="sim_truth")
    )
    for change in (
        {"success": True, "episode_id": trials[b].episode_id},
        {"success": True, "judge_id": ref.id},
        {"success": None},
    ):
        moved = trials[a].model_copy(update=change)
        with pytest.raises(ResultError, match="its planner's refusal is recorded"):
            compare(plan, [moved, trials[b]], a, b, meta=platform.meta, index=idx)


def _compare_with(platform, monkeypatch, plan_error):
    """compare_planners on sim6 where the baseline's planner raises ``plan_error``."""
    from rplat.agent import cell as cell_mod
    from rplat.agent.trials import compare_planners
    from rplat.station.discovery import SimWiring
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    real = cell_mod.Cell.plan

    def plan(self, instruction):
        if self.planner_name == "none":
            raise plan_error
        return real(self, instruction)

    monkeypatch.setattr(cell_mod.Cell, "plan", plan)
    return compare_planners(
        platform,
        SimWiring(),
        workspace_id=LOCAL_WORKSPACE_ID,
        baseline=("none", None),
        candidate=("rule", None),
        instruction="sweep the ball into the tray, then retract",
        pairs=1,
        allow_fakes=True,
        episode_s=10.0,
    )


def test_a_planning_error_that_is_not_a_refusal_stays_unjudged(platform, monkeypatch):
    from rplat.schema import Event

    out = _compare_with(platform, monkeypatch, RuntimeError("network down"))
    base = next(t for t in out["trials"] if t["planner_config_id"] == out["baseline"]["planner_config_id"])
    assert base["success"] is None and out["pairs_judged"] == 0
    assert not platform.meta.find(Event, type="planner_refusal")


def test_a_refusal_that_cannot_be_recorded_stays_unjudged(platform, monkeypatch):
    """No record, no verdict: a failed record write leaves the trial unjudged, never a failure on its word."""
    from rplat.agent.cell import PlanRefused
    from rplat.eval import provenance

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(provenance, "record_refusal", broken)
    out = _compare_with(platform, monkeypatch, PlanRefused("no plan"))
    base = next(t for t in out["trials"] if t["planner_config_id"] == out["baseline"]["planner_config_id"])
    assert base["success"] is None and out["pairs_judged"] == 0
