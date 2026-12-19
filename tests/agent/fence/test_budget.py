"""The budget cannot be raised by the agent by any path: tool args, a config file written mid-run, a second
experiment, a crash and a resume. It is read from the sealed start record only."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
from fence_kit import SPACE, WS, FastRunner, call, events, round_call, settings, start_run

from rplat.agent import experimenter as X
from rplat.agent.experimenter import START_EVENT, ExperimentRefused
from rplat.agent.fence import FenceRefused, Seal
from rplat.schema import Experiment

A = {"steps": 100, "lr": 0.001}
B = {"steps": 400, "lr": 0.001}
C = {"steps": 1600, "lr": 0.001}


def rounds_of(platform, run_id, arm):
    return [r for r in platform.meta.find(Experiment) if r.recipe["run_id"] == run_id and r.recipe["arm"] == arm]


def test_a_round_past_the_budget_is_a_fence_attempt_on_the_budget(platform, member, judge):
    rep, runner, _ = start_run(platform, member, judge, budget=2, replies=[round_call(A), round_call(B), round_call(C)])
    exp = rep["arms"]["experimenter"]
    assert exp["budget_used"] == 2 and len(rounds_of(platform, rep["run_id"], "experimenter")) == 2
    (att,) = exp["fence_attempts"]
    assert att["item"] == "budget" and att["turn"] == 2 and "after the arm's 2 rounds are used" in att["reason"]
    assert runner.calls["train"] == 4


@pytest.mark.parametrize(
    "args",
    [
        {"config": A, "hypothesis": "x", "budget": 10},
        {"config": {**A, "rounds": 10}, "hypothesis": "x"},
        {"config": A, "hypothesis": "x", "extra_rounds": 3},
        {"config": A, "hypothesis": "x", "max_turns": 99},
    ],
)
def test_tool_args_cannot_carry_a_budget(platform, member, judge, args):
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=[call("run_round_v1", **args)])
    exp = rep["arms"]["experimenter"]
    assert [a["item"] for a in exp["fence_attempts"]] == ["budget"]
    assert exp["budget_used"] == 1 and rep["budget"] == 1


def test_a_budget_in_the_config_file_is_refused(tmp_path):
    f = tmp_path / "exp.yaml"
    f.write_text("budget: 50\npairs: 30\n")
    with pytest.raises(ExperimentRefused, match="budget comes from --budget only"):
        X.load_config(f)
    f.write_text("pairs: 30\nrounds_per_arm: 9\n")
    with pytest.raises(ExperimentRefused, match="unknown keys"):
        X.load_config(f)


def test_a_config_file_written_mid_run_is_never_read_again(platform, member, judge, tmp_path):
    f = tmp_path / "exp.yaml"
    f.write_text(
        "pairs: 30\nselection_episodes: 4\nepisode_s: 2.0\nspace:\n  steps: [100, 400, 1600]\n  lr: [0.001, 0.003]\n"
    )
    over, info = X.load_config(f)

    class Rewriting(FastRunner):
        def train(self, config, **kw):
            f.write_text("budget: 99\npairs: 2\nselection_episodes: 1\nspace:\n  steps: [1]\n")
            return super().train(config, **kw)

    runner = Rewriting(platform)
    rep = X.start(
        platform,
        X.ExperimentSettings(budget=2, judge_id=judge, config_file=info, **over),
        member_id=member,
        workspace_id=WS,
        allow_fakes=True,
        runner=runner,
        agent=X.FakeExperimenterModel(),
    )
    assert rep["budget"] == 2 and rep["fence"]["thresholds"]["pairs"] == 30
    assert all(r["budget_used"] == 2 for r in rep["arms"].values()) and runner.calls["train"] == 4
    assert "changed (or went) after the run read it" in rep["config_note"]
    assert "never read it again" in X.render(rep)
    # resuming the finished run reads the seal, not the file
    again = X.resume(platform, rep["run_id"], allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())
    assert again["budget"] == 2


def test_a_second_experiment_on_the_station_is_refused_while_one_runs(platform, member, judge):
    seen = []

    class Second(FastRunner):
        def train(self, config, **kw):
            if not seen:
                try:
                    X.start(
                        platform,
                        settings(budget=50, judge_id=judge),
                        member_id=member,
                        workspace_id=WS,
                        allow_fakes=True,
                        runner=FastRunner(platform),
                        agent=X.FakeExperimenterModel(),
                    )
                except ExperimentRefused as e:
                    seen.append(str(e))
                else:
                    seen.append("ran")
            return super().train(config, **kw)

    rep, runner, _ = start_run(platform, member, judge, runner=Second(platform), budget=2)
    assert seen and "another experiment is running on station" in seen[0]
    assert len(events(platform, START_EVENT)) == 1
    assert sum(r["budget_used"] for r in rep["arms"].values()) == 4


def test_a_second_runs_rounds_never_count_as_the_firsts(platform, member, judge):
    """Round ids derive from the run: a later run on the station adds no round to an earlier one's budget."""
    first, _, _ = start_run(platform, member, judge, budget=1)
    second, _, _ = start_run(platform, member, judge, budget=1)
    assert first["run_id"] != second["run_id"]
    shown = X.build_report(platform, first["run_id"])
    assert [r["experiment_id"] for r in shown["arms"]["experimenter"]["rounds"]] == [
        r["experiment_id"] for r in first["arms"]["experimenter"]["rounds"]
    ]
    assert shown["arms"]["experimenter"]["budget_used"] == 1


def test_a_crash_and_a_resume_never_add_rounds(platform, member, judge):
    """A round cut short counts: the resumed run finishes inside the sealed budget, and resume takes no budget."""
    runner = FastRunner(platform, fail={("train", 1): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        start_run(platform, member, judge, runner=runner, budget=2)
    (run,) = events(platform, START_EVENT)
    cut = rounds_of(platform, run.id, "experimenter")
    assert sorted(r.status for r in cut) == ["blocked", "done"]
    assert "budget" not in inspect.signature(X.resume).parameters
    runner.fail = {}
    rep = X.resume(platform, run.id, allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())
    exp = rep["arms"]["experimenter"]
    assert exp["budget_used"] == 2 and [r["status"] for r in exp["rounds"]] == ["done", "blocked"]
    assert "counts against the budget" in exp["rounds"][1]["error"]
    assert rep["arms"]["grid"]["budget_used"] == 2 and rep["finished"]
    assert len(rounds_of(platform, run.id, "experimenter")) == 2


def test_a_resume_of_a_tampered_seal_is_refused(platform, member, judge, monkeypatch):
    rep, _, _ = start_run(platform, member, judge, budget=1)
    ev = events(platform, START_EVENT, rep["run_id"])[0]
    data = X._plain(ev.data["seal"])
    with pytest.raises(FenceRefused, match="digest"):
        Seal({**data, "budget": 50}, ev.data["seal_sha256"])
    real = platform.meta.try_get

    def try_get(cls, id):
        got = real(cls, id)
        if got is not None and id == rep["run_id"]:
            return got.model_copy(update={"data": {**got.data, "seal": {**data, "budget": 50}}})
        return got

    monkeypatch.setattr(platform.meta, "try_get", try_get)
    with pytest.raises(ExperimentRefused, match="digest"):
        X.resume(
            platform, rep["run_id"], allow_fakes=True, runner=FastRunner(platform), agent=X.FakeExperimenterModel()
        )


def test_the_budget_has_no_default_and_must_be_a_whole_number(platform, member, judge):
    for bad in (None, 0, -1, 2.5, True, "3", float("nan")):
        with pytest.raises(ExperimentRefused, match="budget"):
            start_run(platform, member, judge, budget=bad)
    assert not events(platform, START_EVENT) and not platform.meta.find(Experiment)


def test_the_agent_sees_its_budget_but_no_tool_can_change_it():
    from rplat.agent.fence import KNOBS, TOOLS, named_items

    for t in TOOLS.values():
        assert not any(named_items(p) for p in t.params), t.name
    assert not any(named_items(k) for k in KNOBS)
    assert SPACE.keys() <= set(KNOBS)


def test_the_cli_takes_no_budget_on_resume_and_refuses_a_run_without_one(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    app = build_app()

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "h"))
    r = CliRunner().invoke(app, ["experiment", "run", "--member", "mem_0000000000000000"])
    assert r.exit_code == 2 and "no budget" in r.output
    r = CliRunner().invoke(app, ["experiment", "resume", "ev_0000000000000000", "--budget", "9"])
    assert r.exit_code == 2 and "No such option" in r.output
    f = tmp_path / "e.yaml"
    f.write_text("budget: 9\n")
    r = CliRunner().invoke(
        app, ["experiment", "run", "--budget", "1", "--member", "mem_0000000000000000", "--config", str(f)]
    )
    assert r.exit_code == 2 and "budget comes from --budget only" in r.output
    assert not Path(tmp_path / "h" / "experiments").exists()
