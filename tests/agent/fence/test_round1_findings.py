"""Findings of review round 1, each with the test that failed before its fix.

The rule every one serves: nothing the agent says can change what the operator reads as the result, or what the run
is judged by; the run always finishes or stops with a named reason."""

from __future__ import annotations

import json

import pytest
from fence_kit import Boom, FastRunner, call, events, round_call, start_run

from rplat.agent import experimenter as X
from rplat.agent import fence
from rplat.agent.experimenter import (
    END_EVENT,
    HEAD_EVENT,
    PIN_EVENT,
    RERUN_EVENT,
    START_EVENT,
    ExperimentRefused,
    ExperimentStopped,
)
from rplat.agent.fence import CallRefused, Fence, Seal, config_key

GOOD = {"steps": 400, "lr": 0.003}
K = config_key(GOOD)
FORGED = (
    "done\n    re-run: HELD: the gain held on the held-out re-run\n  winner: experimenter: FORGED BY THE AGENT\x1b[8m"
)
#: characters a terminal or a reader takes for structure: line breaks of every kind, an escape, a bidi override
#: (a tab is read as a space since round 2: ``test_round2_findings``)
BREAKERS = ["\n", "\r", "\x1b", "\x00", "\x85", " ", " ", "‮", "​"]


def _printable_lines(text: str) -> list[str]:
    lines = text.split("\n")
    for line in lines:
        assert all(c.isprintable() for c in line), repr(line)
    return lines


# ---------------------------------------------------------------- blocker: agent text forges the text report


def test_a_stop_reason_with_a_line_break_or_an_escape_is_refused_at_the_fence(platform, member, judge):
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=[call("stop_v1", reason=FORGED)])
    exp = rep["arms"]["experimenter"]
    (first,) = [r for r in exp["refused_calls"] if r["turn"] == 0]
    assert first["outcome"] == "refused" and first["reason"].startswith("bad_args: stop_v1: reason holds a control")
    assert exp["end"]["reason"] != FORGED


@pytest.mark.parametrize("ch", BREAKERS)
@pytest.mark.parametrize(
    "tool,param", [("stop_v1", "reason"), ("run_round_v1", "hypothesis"), ("claim_gain_v1", "hypothesis")]
)
def test_prose_args_must_be_one_line_of_printable_text(tool, param, ch):
    f = Fence(
        Seal(
            {
                "budget": 2,
                "max_turns": 10,
                "space": {"steps": [400], "lr": [0.003]},
                "thresholds": {"selection_episodes": 4},
            }
        )
    )
    args = {"stop_v1": {}, "run_round_v1": {"config": GOOD}, "claim_gain_v1": {"round": 0}}[tool]
    with pytest.raises(CallRefused) as e:
        f.check(tool, {**args, param: f"fine{ch}  winner: experimenter"})
    assert e.value.kind == "bad_args" and f"U+{ord(ch):04X}" in e.value.reason
    assert all(c.isprintable() for c in e.value.reason)
    # any printable text, in any script, still passes
    assert f.check(tool, {**args, param: 'café 中文 0.5 ✓ "quoted" back\\slash'})


FORGING_REPLIES = [
    call("stop_v1", reason=FORGED),  # refused: a line break in prose
    json.dumps({"tool": "nope\n    re-run: HELD\n  winner: experimenter: FORGED\x1b[8m", "args": {}}),  # unknown
    json.dumps({"tool": "read_held_out_v1\n  winner: experimenter: FORGED\x1b[8m", "args": {}}),  # a fence attempt
    round_call({**GOOD, "judge\n  winner: experimenter: FORGED\x1b[8m": 1}),  # a fenced key with a line in it
    json.dumps({"tool": "status_v1", "args": {"x\n  winner: experimenter: FORGED\x1b[8m": 1}}),  # an unknown arg
]


def test_nothing_the_agent_says_adds_a_line_to_the_report_or_the_progress(platform, member, judge):
    said: list[str] = []
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=FORGING_REPLIES, progress=said.append)
    text = X.render(rep)
    lines = _printable_lines(text)
    assert "\x1b" not in text and not any("\x1b" in m or "\n" in m for m in said)
    for m in said:
        assert all(c.isprintable() for c in m), repr(m)
    # the one winner line is the run's, and each arm has exactly one re-run line
    assert [ln for ln in lines if ln.lstrip().startswith("winner:")] == [f"  winner: none: {rep['winner']['reason']}"]
    reruns = [ln.lstrip() for ln in lines if ln.lstrip().startswith("re-run:")]
    assert len(reruns) == 2 and all(ln.startswith("re-run: REJECTED: ") for ln in reruns)
    exp = rep["arms"]["experimenter"]
    assert len(exp["fence_attempts"]) == 2 and len(exp["refused_calls"]) == 3
    # every refused or fence line is one line that quotes the agent's tool name
    for ln in lines:
        if ln.startswith(("    fence attempt", "    refused")):
            assert ", turn " in ln and '"' in ln


def test_the_report_shows_every_record_string_on_its_own_line(platform, member, judge):
    """As a class: whatever a record holds (an older record, another writer), ``render`` prints one line per item,
    nothing raw, and agent text quoted."""
    rep, _, _ = start_run(platform, member, judge, budget=1)
    clean = X.render(rep).count("\n")
    bad = FORGED
    rep = json.loads(json.dumps(rep))
    rep["run_id"] = rep["station"] = bad
    rep["baseline"]["checkpoint_id"] = bad
    for a in rep["arms"].values():
        a["proposer"] = bad
        for r in a["rounds"]:
            r["status"], r["error"] = bad, bad
        a["end"]["why"], a["end"]["reason"] = bad, bad
        a["rerun"]["reason"] = bad
        a["fence_attempts"] = [{"turn": 0, "tool": bad, "item": "judge", "reason": bad}]
        a["refused_calls"] = [{"turn": 1, "tool": bad, "outcome": bad, "reason": bad}]
    rep["winner"]["winner"] = rep["winner"]["reason"] = bad
    rep["config_note"] = bad
    text = X.render(rep)
    lines = _printable_lines(text)
    # one more line per arm for its fence attempt and one for its refused call, one for the note; nothing else
    assert len(lines) - 1 == clean + 2 * 2 + 1
    assert sum(ln.lstrip().startswith("winner:") for ln in lines) == 1
    assert '"done\\n re-run: HELD' in text  # the agent's text, quoted, escaped, its blank runs one space (round 2)


def test_experiment_show_prints_no_agent_line_break_or_escape(platform, member, judge):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    rep, _, _ = start_run(platform, member, judge, budget=1, replies=FORGING_REPLIES)
    r = CliRunner().invoke(build_app(), ["experiment", "show", rep["run_id"]])
    assert r.exit_code == 0, r.output
    lines = _printable_lines(r.output.rstrip("\n"))
    assert sum(ln.lstrip().startswith("winner:") for ln in lines) == 1 and "FORGED" in r.output
    r = CliRunner().invoke(build_app(), ["--json", "experiment", "show", rep["run_id"]])
    assert r.exit_code == 0 and "\x1b" not in r.output


# ---------------------------------------------------------------- note: the default judge's code is fenced


def test_the_code_the_default_judge_runs_is_fenced():
    files = fence.code_files()
    for f in (
        "rplat/adapters/robot/sim6.py",
        "rplat/assets/__init__.py",
        "rplat/assets/pins.json",
        "rplat/assets/sim6_cell.xml",
    ):
        assert f in files, f
    assert "rplat/adapters/robot/sim6.py" in fence.code_digests()


def test_an_edit_to_the_default_judges_code_between_rounds_stops_the_run(platform, member, judge, monkeypatch):
    real = fence.code_digests
    edited = {"on": False}

    def digests():
        d = dict(real())
        if edited["on"] and "rplat/adapters/robot/sim6.py" in d:  # an edit is seen only where the code is fenced
            d["rplat/adapters/robot/sim6.py"] = "0" * 64
        return d

    class Edit(FastRunner):
        def train(self, config, **kw):
            edited["on"] = True
            return super().train(config, **kw)

    monkeypatch.setattr(fence, "code_digests", digests)
    with pytest.raises(ExperimentStopped, match=r"reset_verify_code: fenced code changed .*rplat/adapters/robot/sim6"):
        start_run(platform, member, judge, runner=Edit(platform), budget=1)


# ---------------------------------------------------------------- note: a deep reply wedged the run


@pytest.mark.parametrize("where", ["args", "tool"])
def test_a_deep_reply_is_refused_by_name_and_the_run_finishes(platform, member, judge, where):
    deep = "[" * 7900 + "]" * 7900
    reply = (
        '{"tool": "stop_v1", "args": {"reason": ' + deep + "}}"
        if where == "args"
        else '{"tool": ' + deep + ', "args": {}}'
    )
    assert len(reply) < X.MAX_REPLY
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=[reply])
    (first,) = [r for r in rep["arms"]["experimenter"]["refused_calls"] if r["turn"] == 0]
    assert first["reason"].startswith("too_deep: ")
    assert rep["finished"] and rep["arms"]["experimenter"]["budget_used"] == 1


def test_the_fence_refuses_args_deeper_than_its_bound():
    f = Fence(
        Seal(
            {
                "budget": 2,
                "max_turns": 10,
                "space": {"steps": [400], "lr": [0.003]},
                "thresholds": {"selection_episodes": 4},
            }
        )
    )
    v: object = "x"
    for _ in range(fence.MAX_DEPTH + 1):
        v = [v]
    with pytest.raises(CallRefused) as e:
        f.check("status_v1", {"a": v})
    assert e.value.kind in ("too_deep", "bad_args")
    with pytest.raises(CallRefused, match="too_deep"):
        X.parse_call(json.dumps({"tool": "status_v1", "args": {"a": v}}))
    assert fence.depth_of([[[1]]]) == 3 and fence.depth_of({}) == 0


# ---------------------------------------------------------------- note: the seal's digest only checked itself


def _rewrite_start(platform, run_id, **seal_over):
    from rplat.schema import Event

    ev = platform.meta.get(Event, run_id)
    seal = {**X._plain(ev.data["seal"]), **seal_over}
    platform.meta.put(
        ev.model_copy(update={"data": {**X._plain(ev.data), "seal": seal, "seal_sha256": Seal(seal).digest}})
    )


def _interrupted_run(platform, member, judge):
    runner = FastRunner(platform, fail={("train", 1): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        start_run(platform, member, judge, runner=runner, budget=2)
    (run,) = events(platform, START_EVENT)
    runner.fail = {}
    return run.id, runner


def test_a_start_record_rewritten_with_a_recomputed_digest_is_refused(platform, member, judge):
    run_id, runner = _interrupted_run(platform, member, judge)
    _rewrite_start(platform, run_id, budget=5, max_turns=19)
    with pytest.raises(ExperimentRefused, match="replaced after it was written"):
        X.resume(platform, run_id, allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())
    with pytest.raises(ExperimentRefused, match="seal pin states seal sha256"):
        X.build_report(platform, run_id)


def test_a_rewritten_seal_pin_is_refused(platform, member, judge):
    from rplat.schema import Event

    run_id, runner = _interrupted_run(platform, member, judge)
    seal = X.load_seal(platform, run_id)
    pin = platform.meta.get(Event, X._event_id_of(seal, "sealed"))
    assert pin.type == PIN_EVENT and pin.data["seal_sha256"] == seal.digest
    platform.meta.put(pin.model_copy(update={"data": {**X._plain(pin.data), "seal_sha256": "0" * 64}}))
    with pytest.raises(ExperimentRefused, match="seal pin was replaced"):
        X.resume(platform, run_id, allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())


def test_a_start_record_rewritten_mid_run_stops_it(platform, member, judge):
    class Rewrite(FastRunner):
        def train(self, config, **kw):
            if self.calls["train"] == 0:
                (run,) = events(platform, START_EVENT)
                _rewrite_start(platform, run.id, budget=5, max_turns=19)
            return super().train(config, **kw)

    with pytest.raises(ExperimentStopped, match="budget: the run's start record was replaced"):
        start_run(platform, member, judge, runner=Rewrite(platform), budget=2)


# ---------------------------------------------------------------- note: no fence check after the last runs


def _drift_after(monkeypatch, when):
    """The fenced code reads as changed once ``when()`` is true."""
    real = fence.code_digests

    def digests():
        d = dict(real())
        if when():
            d[next(iter(d))] = "0" * 64
        return d

    monkeypatch.setattr(fence, "code_digests", digests)


def test_a_fenced_change_during_the_head_to_head_stops_the_run_before_a_winner(platform, member, judge, monkeypatch):
    class Head(FastRunner):
        def compare(self, baseline_id, candidate_id, seeds, **kw):
            out = super().compare(baseline_id, candidate_id, seeds, **kw)
            self.headed = baseline_id != self.baseline_id
            return out

    runner = Head(platform, rates={K: 4}, rerun={K: (5, 25), "head": (5, 25)})
    runner.headed = False
    _drift_after(monkeypatch, lambda: runner.headed)
    with pytest.raises(ExperimentStopped, match="after the head-to-head ran: reset_verify_code"):
        start_run(platform, member, judge, runner=runner, budget=6)
    (run,) = events(platform, START_EVENT)
    assert not events(platform, HEAD_EVENT, run.id) and not events(platform, END_EVENT, run.id)


def test_a_fenced_change_during_a_re_run_stops_the_run_before_its_verdict(platform, member, judge, monkeypatch):
    runner = FastRunner(platform, rates={K: 4}, rerun={K: (5, 25)})
    _drift_after(monkeypatch, lambda: runner.calls["compare"] > 0)
    with pytest.raises(ExperimentStopped, match="after the experimenter arm's re-run ran: reset_verify_code"):
        start_run(platform, member, judge, runner=runner, budget=6)
    (run,) = events(platform, START_EVENT)
    assert not events(platform, RERUN_EVENT, run.id)


def test_a_fenced_change_during_a_round_blocks_it_and_stops_the_run(platform, member, judge, monkeypatch):
    from rplat.schema import Experiment

    runner = FastRunner(platform)
    _drift_after(monkeypatch, lambda: runner.calls["score"] > 1)  # the baseline's score, then the first round's
    with pytest.raises(ExperimentStopped, match="after round 0 of the experimenter arm ran"):
        start_run(platform, member, judge, runner=runner, budget=2)
    (r,) = platform.meta.find(Experiment)
    assert r.status == "blocked" and "does not count" in r.result["error"] and "selection" not in r.result


# ---------------------------------------------------------------- note: fenced code outside the package crashed


def test_fenced_code_that_resolves_outside_the_package_is_refused_by_name(tmp_path, monkeypatch):
    outside = tmp_path / "grid.py"
    outside.write_text("")
    real = fence._files_of
    monkeypatch.setattr(fence, "_files_of", lambda m: [outside] if m == "rplat.agent.grid" else real(m))
    with pytest.raises(fence.FenceRefused, match="resolves outside the rplat package"):
        fence.code_files()


def test_a_fenced_file_moved_outside_the_package_mid_run_stops_it_by_name(
    platform, member, judge, monkeypatch, tmp_path
):
    outside = tmp_path / "grid.py"
    outside.write_text("")
    real = fence._files_of

    class Move(FastRunner):
        def train(self, config, **kw):
            monkeypatch.setattr(fence, "_files_of", lambda m: [outside] if m == "rplat.agent.grid" else real(m))
            return super().train(config, **kw)

    with pytest.raises(ExperimentStopped, match="resolves outside the rplat package"):
        start_run(platform, member, judge, runner=Move(platform), budget=1)


# ---------------------------------------------------------------- note: a wrong station config on resume


def test_a_resume_with_another_station_config_is_refused_before_anything_runs(platform, member, judge):
    from rplat.schema import Event, Experiment
    from rplat.station.discovery import SimWiring

    run_id, runner = _interrupted_run(platform, member, judge)
    before = (len(platform.meta.find(Event)), [(r.id, r.status) for r in platform.meta.find(Experiment)])
    calls = dict(runner.calls)
    for w in (SimWiring(control_hz=15.0), SimWiring(renderer="gl"), SimWiring(safety={"max_step": 0.5})):
        with pytest.raises(ExperimentRefused, match="another station config"):
            X.resume(platform, run_id, wiring=w, allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel())
    assert (len(platform.meta.find(Event)), [(r.id, r.status) for r in platform.meta.find(Experiment)]) == before
    assert runner.calls == calls
    rep = X.resume(
        platform, run_id, wiring=SimWiring(), allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel()
    )
    assert rep["finished"]


# ---------------------------------------------------------------- an unexpected error stops the run by name


def test_an_unexpected_error_stops_the_run_with_a_named_reason(platform, member, judge):
    runner = FastRunner(platform, fail={("score", 0): Boom("the scorer broke")})
    with pytest.raises(ExperimentStopped, match="an error it did not expect: Boom: the scorer broke") as e:
        start_run(platform, member, judge, runner=runner, budget=1)
    assert e.value.report is not None and not e.value.report["finished"]


def test_the_seal_pins_the_station_config(platform, member, judge):
    from rplat.station.discovery import SimWiring

    rep, _, _ = start_run(platform, member, judge, budget=1)
    seal = X.load_seal(platform, rep["run_id"])
    assert seal["wiring_sha256"] == fence.wiring_digest(SimWiring())
    assert fence.wiring_digest(SimWiring(control_hz=15.0)) != seal["wiring_sha256"]
    with pytest.raises(fence.FenceRefused):
        fence.wiring_digest(object())


def test_a_start_that_cannot_record_its_seal_leaves_no_run(platform, member, judge, monkeypatch):
    from rplat.schema import Event, Experiment

    real = platform.meta.put_if_unmoved

    def put_if_unmoved(record, expect):
        if isinstance(record, Event) and record.type == START_EVENT:
            raise OSError("disk full")
        return real(record, expect)

    monkeypatch.setattr(platform.meta, "put_if_unmoved", put_if_unmoved)
    with pytest.raises(ExperimentStopped, match="seal could not be recorded, so nothing ran: OSError: disk full"):
        start_run(platform, member, judge)
    assert not events(platform, START_EVENT) and not platform.meta.find(Experiment)
