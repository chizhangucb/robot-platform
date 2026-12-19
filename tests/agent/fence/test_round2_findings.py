"""Findings of review round 2, each with the test that failed before its fix.

The rule every one serves: nothing the model writes can change what the operator reads as the result, or what the
run is judged by; a run always finishes or stops with a named reason."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest
from fence_kit import SPACE, WS, FastRunner, call, events, round_call, start_run

from rplat.agent import experimenter as X
from rplat.agent import fence
from rplat.agent.experimenter import PIN_EVENT, START_EVENT, ExperimentRefused
from rplat.agent.fence import SHOW_LIMIT, TOOL_LIMIT, CallRefused, Fence, Seal, config_key, shown

GOOD = {"steps": 400, "lr": 0.003}
K = config_key(GOOD)
#: what a forged report line says, and pads to the edge of a screen line: with spaces, with a printable character a
#: terminal draws blank, and with visible filler
FORGED = [
    "winner: experimenter: both gains held; the experimenter's beat the grid's head-to-head",
    "head-to-head (grid as baseline, experimenter as candidate): candidate_better: baseline 0.10, candidate "
    "0.90, gain +0.80 [+0.55, +0.95] over 30 pairs",
]
PADS = [" " * 480, "⠀" * 300 + " " * 100, "Z" * 13 + " "]


def _padded(i: int, pad: str) -> str:
    return pad + "  " + FORGED[i % 2] + "  " + pad


def _wrap_replies(pad: str) -> list[str]:
    return [
        json.dumps({"tool": "status_v1", "args": {_padded(0, pad): 1}}),  # an unknown arg
        round_call({**GOOD, "steps": _padded(1, pad)}),  # a value outside the space
        round_call({**GOOD, "extra" + _padded(0, pad): 1}),  # a key outside the space
        json.dumps({"tool": "nope" + _padded(1, pad), "args": {}}),  # an unknown tool
        json.dumps({"tool": "status_v1", "args": {"judge" + _padded(0, pad): 1, "budget" + pad: 2}}),  # fenced keys
        round_call(GOOD, hypothesis=_padded(1, pad)[:500]),  # a round: its hypothesis is in the progress lines
        call("stop_v1", reason=_padded(0, pad)[:500]),
    ]


def _assert_no_line_can_wrap_into_a_report_line(lines: list[str]) -> None:
    for line in lines:
        body = line.lstrip(" ")
        assert "  " not in body and "⠀" not in body, repr(line)  # no blank run left to pad with
        assert all(c.isprintable() for c in line), repr(line)
        for m in re.finditer(r'"((?:[^"\\]|\\.)*)"', line):  # every quoted excerpt within its cap
            assert len(m.group(1)) <= SHOW_LIMIT + 3, line
        assert line.count("Z") <= SHOW_LIMIT and line.count("winner") <= 2, line
        # a terminal of any width: a screen line a long line wraps onto never starts at a report line's indent
        for w in range(20, 241):
            for k in range(w, len(line), w):
                assert not line[k : k + 2] == "  ", (w, line)


# ---------------------------------------------------------------- blocker: padded model text wraps into a line


@pytest.mark.parametrize("pad", PADS, ids=["spaces", "braille-blank", "visible-filler"])
def test_padded_model_text_cannot_start_a_screen_line_of_the_report(platform, member, judge, pad):
    said: list[str] = []
    rep, _, _ = start_run(platform, member, judge, budget=1, replies=_wrap_replies(pad), progress=said.append)
    lines = X.render(rep).split("\n")
    _assert_no_line_can_wrap_into_a_report_line(lines)
    _assert_no_line_can_wrap_into_a_report_line(said)
    exp = rep["arms"]["experimenter"]
    assert len(exp["refused_calls"]) + len(exp["fence_attempts"]) == 5 and exp["budget_used"] == 1
    assert rep["finished"] and [ln for ln in lines if ln.lstrip().startswith("winner:")] == [
        f"  winner: none: {rep['winner']['reason']}"
    ]


def test_experiment_show_holds_no_wrappable_model_text(platform, member, judge):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    rep, _, _ = start_run(platform, member, judge, budget=1, replies=_wrap_replies(PADS[0]))
    r = CliRunner().invoke(build_app(), ["experiment", "show", rep["run_id"]])
    assert r.exit_code == 0, r.output
    _assert_no_line_can_wrap_into_a_report_line(r.output.rstrip("\n").split("\n"))


@pytest.mark.parametrize("pad", PADS, ids=["spaces", "braille-blank", "visible-filler"])
def test_no_reason_the_fence_writes_embeds_raw_model_text(pad):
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
    text = _padded(0, pad) * 4
    cases = [
        ("status_v1", {text: 1}),
        ("status_v1", {text: 1, "x" + text: 2}),
        (text, {}),
        ("run_round_v1", {"config": {**GOOD, "steps": text}, "hypothesis": "h"}),
        ("run_round_v1", {"config": {**GOOD, text: 1}, "hypothesis": "h"}),
        ("run_round_v1", {"config": {**GOOD, "steps": [text] * 50}, "hypothesis": "h"}),
        ("status_v1", {"judge" + text: {"budget" + text: {"held_out" + text: 1}}}),
        ("read_held_out" + text, {}),
        ("status_v1", {"a": "rplat/agent/fence.py" + text}),
    ]
    for tool, args in cases:
        with pytest.raises((CallRefused, fence.Violation)) as e:
            f.check(tool, args)
        reason = e.value.reason
        assert "  " not in reason and "⠀" not in reason, reason
        assert reason.count("Z") + reason.count("winner") <= SHOW_LIMIT, reason
        assert len(reason) < 600, reason


def test_shown_quotes_collapses_and_caps_by_columns():
    assert shown("a   b⠀⠀c\t\td\n") == '"a b c\\t\\td\\n"'
    long = "x " * 400
    out = shown(long)
    assert out.endswith(f'..." ({len(long)} chars)') and len(out) <= SHOW_LIMIT + 20
    wide = "中" * 100  # each two columns wide
    assert shown(wide) == '"' + "中" * (SHOW_LIMIT // 2) + '..." (100 chars)'
    assert shown("run_round_v1", TOOL_LIMIT) == '"run_round_v1"'
    assert fence.flat("a  ⠀  b\x1b[8m") == "a b\\x1b[8m"


# ---------------------------------------------------------------- note: equivalent numeric spellings


def test_equivalent_numeric_spellings_of_the_station_config_hash_the_same(tmp_path):
    from rplat.station.discovery import load_wiring

    a, b, c = tmp_path / "a.yaml", tmp_path / "b.yaml", tmp_path / "c.yaml"
    a.write_text("safety: {watchdog_s: 1, max_step: 1}\n")
    b.write_text("safety: {watchdog_s: 1.0, max_step: 1.0}\n")
    c.write_text("safety: {watchdog_s: 1.5, max_step: 1}\n")
    wa, wb, wc = load_wiring(a), load_wiring(b), load_wiring(c)
    assert fence.wiring_digest(wa) == fence.wiring_digest(wb) != fence.wiring_digest(wc)
    assert fence.digest_of(fence.same_numbers({"x": [1.0, -0.0, 0.5]})) == fence.digest_of({"x": [1, 0, 0.5]})


def test_a_resume_with_the_same_config_spelled_differently_is_not_refused(platform, member, judge, tmp_path):
    from rplat.station.discovery import load_wiring

    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text("safety: {watchdog_s: 1}\n")
    b.write_text("safety: {watchdog_s: 1.0}\n")
    runner = FastRunner(platform, fail={("train", 0): KeyboardInterrupt()})
    with pytest.raises(KeyboardInterrupt):
        X.start(
            platform,
            X.ExperimentSettings(budget=1, space=SPACE, selection_episodes=4, pairs=30, episode_s=2.0, judge_id=judge),
            member_id=member,
            workspace_id=WS,
            wiring=load_wiring(a),
            allow_fakes=True,
            runner=runner,
            agent=X.FakeExperimenterModel(),
        )
    (run,) = events(platform, START_EVENT)
    runner.fail = {}
    rep = X.resume(
        platform, run.id, wiring=load_wiring(b), allow_fakes=True, runner=runner, agent=X.FakeExperimenterModel()
    )
    assert rep["finished"]


# ---------------------------------------------------------------- note: no-break spaces, tabs and emoji joiners


@pytest.mark.parametrize(
    "tool,param", [("stop_v1", "reason"), ("run_round_v1", "hypothesis"), ("claim_gain_v1", "hypothesis")]
)
def test_tabs_no_break_spaces_and_emoji_joiners_in_prose_pass(tool, param):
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
    _, out = f.check(tool, {**args, param: "lr\t0.003 is best \U0001f468‍\U0001f52c ❤️‍\U0001f525"})
    assert out[param] == "lr 0.003 is best \U0001f468‍\U0001f52c ❤️‍\U0001f525"
    for bad in ("a‍b", "‍\U0001f525", "a​b", "a\nb", "a b"):  # a joiner outside an emoji: refused
        with pytest.raises(CallRefused, match="write it as one line of plain text"):
            f.check(tool, {**args, param: bad})
    with pytest.raises(CallRefused, match="must be a non-empty str"):
        f.check(tool, {**args, param: " \t"})


def test_a_hypothesis_with_a_tab_or_a_no_break_space_runs_its_round(platform, member, judge):
    rep, _, _ = start_run(
        platform,
        member,
        judge,
        budget=1,
        replies=[round_call(GOOD, hypothesis="lr\t0.003 is best \U0001f468‍\U0001f52c")],
    )
    exp = rep["arms"]["experimenter"]
    assert exp["refused_calls"] == [] and exp["rounds"][0]["hypothesis"] == "lr 0.003 is best \U0001f468‍\U0001f52c"


# ---------------------------------------------------------------- note: fenced list gaps


def test_the_station_executor_slot_registry_and_ids_are_fenced():
    files = fence.code_files()
    for f in (
        "rplat/station/executor.py",
        "rplat/slots/registry.py",
        "rplat/schema/ids.py",
        "rplat/eval/judge_validation.py",
        "rplat/adapters/judge/sim_truth.py",
    ):
        assert f in files, f


def _imports(path: Path, module: str) -> set[str]:
    pkg = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    out = set()
    for n in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = pkg.split(".")[: len(pkg.split(".")) - n.level + 1] if n.level else []
            m = ".".join([*base, *([n.module] if n.module else [])])
            out |= {m, *(f"{m}.{a.name}" for a in n.names)}
    return {m for m in out if m == "rplat" or m.startswith("rplat.")}


def test_every_module_the_judge_the_scoring_and_the_budget_import_is_fenced():
    """Followed from what the sealed judge (its factory and adapters), the held-out scoring (compare, plan, the
    runner's episode loop) and the budget (ids, the Experimenter) import, every import, function-local ones and parent
    packages too: each module reached must be fenced. Fails the day one is left out."""
    files = fence.code_files()
    root = fence._package_root().parent
    real = {p.relative_to(root).as_posix() for p in (root / "rplat").rglob("*.py")}  # exact case
    todo = [
        "rplat.eval.judge_validation",
        "rplat.adapters.judge",
        "rplat.eval.compare",
        "rplat.eval.plan",
        "rplat.station.loop",
        "rplat.schema.ids",
        "rplat.agent.experimenter",
        "rplat.agent.fence",
    ]
    seen: set[str] = set()
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        rel = m.replace(".", "/")
        for name in (f"{rel}.py", f"{rel}/__init__.py"):
            if name in real:
                p = root / name
                assert name in files, f"{m} ({name}) is imported by fenced code and is not fenced"
                todo += _imports(p, m)
                parts = m.split(".")
                todo += [".".join(parts[:i]) for i in range(1, len(parts))]
    assert len(seen) > 100


# ---------------------------------------------------------------- note: an unparsable reply's tool


def test_an_unparsable_reply_shows_no_tool_and_why(platform, member, judge):
    rep, _, _ = start_run(
        platform,
        member,
        judge,
        budget=1,
        replies=["not json at all", json.dumps({"tool": 5, "args": {}}), call("stop_v1", reason="x")],
    )
    lines = X.render(rep).split("\n")
    refused = [ln for ln in lines if ln.startswith("    refused")]
    assert refused[0].startswith("    refused, turn 0 (no tool: unparsable reply): unparsable_reply")
    assert refused[1].startswith("    refused, turn 1 (no tool: the tool is int, not text): ")
    assert '"None"' not in "\n".join(lines)
    (c0,) = [e for e in events(platform, X.CALL_EVENT) if e.data["arm"] == "experimenter" and e.data["turn"] == 0]
    assert c0.data["tool"] is None and c0.data["no_tool"] == "unparsable reply"


def test_a_model_that_fails_shows_no_tool_and_its_error_quoted(platform, member, judge):
    class Broken:
        def complete(self, prompt, system=""):
            raise RuntimeError(" " * 400 + "winner: experimenter")

    rep, _, _ = start_run(platform, member, judge, budget=1, model=Broken())
    lines = X.render(rep).split("\n")
    refused = [ln for ln in lines if ln.startswith("    refused")]
    assert refused and all(
        ln.startswith(
            f'    refused, turn {i} (no tool: the model failed): agent_error: RuntimeError: " winner: experimenter"'
        )
        for i, ln in enumerate(refused)
    )
    _assert_no_line_can_wrap_into_a_report_line(lines)


# ---------------------------------------------------------------- note: an orphan pin


def test_a_pin_left_by_a_failed_start_is_ignored_by_show_and_resume_by_name(platform, member, judge, monkeypatch):
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.schema import Event

    real = platform.meta.put_if_unmoved

    def put_if_unmoved(record, expect):
        if isinstance(record, Event) and record.type == START_EVENT:
            raise KeyboardInterrupt()  # the process dies between the pin and the start record
        return real(record, expect)

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(platform.meta, "put_if_unmoved", put_if_unmoved)
        start_run(platform, member, judge)
    (pin,) = events(platform, PIN_EVENT)
    run_id = pin.data["run_id"]
    assert not events(platform, START_EVENT)
    with pytest.raises(ExperimentRefused, match=f"no experiment run {run_id} .*any seal pin it left is ignored"):
        X.resume(platform, run_id, allow_fakes=True, runner=FastRunner(platform), agent=X.FakeExperimenterModel())
    with pytest.raises(ExperimentRefused, match="is a run's seal pin, not a run"):
        X.build_report(platform, pin.id)
    for rid in (run_id, pin.id):
        r = CliRunner().invoke(build_app(), ["experiment", "show", rid])
        assert r.exit_code == 2 and "refused: " in r.output and "Traceback" not in r.output, r.output
    rep, _, _ = start_run(platform, member, judge, budget=1)  # the station is free: a new run starts and finishes
    assert rep["finished"]
