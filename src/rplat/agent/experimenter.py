"""The Experimenter: an agent that proposes and runs rounds inside a budget and inside the fence, beside a plain grid
search that runs the same budget, with every claimed gain re-run independently before it counts.

  rplat experiment run --budget 6 --member mem_... --agent fake_llm     # both arms, re-runs, which won
  rplat experiment resume ev_...                                       # after a crash: the sealed budget, no other
  rplat experiment show ev_...

Data shape:

- **Run.** One ``experiment_run_started`` event, its id the run id (``ev_...``), written before the agent's first
  turn. It holds the sealed fence (``rplat.agent.fence.Seal``: budget, turn limit, search space, selection, held-out
  and final seeds, judge, thresholds, safety limits, code digests, baseline, training revision, agent) and the
  seal's sha256, and an ``experiment_run_sealed`` pin beside it (the sha256 again, at an id derived from the run).
  Both are written once and never replaced (``seal_problems``). Every fenced value the run uses is read back from
  this record, never from the agent, a config file or the command line again. The station config is sealed by its
  sha256: a resume on another one is refused before anything runs.
- **Round.** One ``Experiment`` record per round (schema: a round proposed and run by an Experimenter inside the
  fence), id ``derived_id("exp", workspace, run, arm, index)``, claimed with ``put_if_unmoved`` before it runs, so a
  round that started counts against the budget whatever happens to it. ``recipe`` holds the run, the arm, the index,
  who proposed it (``experimenter:<agent>`` or ``grid``), the config and the training seed the operation layer chose;
  ``result`` the checkpoint and its selection score (successes of n, Wilson interval); ``status`` proposed, running,
  then done or blocked (failed or cut short); ``fence_violations`` the fence attempts the arm made since its last
  round. ``proposed_by`` is the member who started the run; the agent is named in ``recipe``.
- **Calls.** Every turn of an arm is an ``experiment_call`` event (id derived from run, arm and turn, so a turn is
  claimed once) written before the call is checked or run, then an ``experiment_call_end`` event: ok, refused,
  failed or ``fence`` with the fenced item and the named reason (``rplat.agent.fence.Violation``).
- **Ends.** ``experiment_arm_ended`` (the claim, a stop, or the turn limit), ``experiment_rerun_started`` and
  ``experiment_rerun`` (the independent re-run of a claim and its verdict), ``experiment_head_to_head_started`` and
  ``experiment_head_to_head``, and ``experiment_run_finished`` with the report. Each has an id derived from the run,
  written once.

Flow (``Experiment.run``): preflight (nothing recorded when refused), seal, score the baseline on the selection set,
the Experimenter's arm, the grid's arm, the re-run of each arm's claim, the head-to-head when both hold, the report.
Before and after every round, re-run and head-to-head, and before the decision, ``Fence.breaches`` compares the live
state with the seal: any difference stops the run, and what ran across it is not counted (the round is blocked, the
re-run or head-to-head has no verdict). A change made and put back between two checks is not seen: the checks are
points in time. Any error the run did not expect stops it with the error named (``ExperimentStopped``).

Agent text (a tool name, a reason, a hypothesis, an argument key or value, a model's error) never reaches the
operator raw: the fence refuses prose with a character that is not printable (``one_line``), and ``render``, the
progress lines, the reasons the fence writes and the CLI show agent text as one quoted excerpt, escaped, its blank
runs collapsed and cut at 120 columns (``rplat.agent.fence.shown``), every other record string flat (``flat``). A
call whose reply names no tool as text records ``tool`` None and why (``no_tool``).

Budget. Each arm may claim at most ``budget`` round records, by derived index; the budget is read from the sealed
record. A round asked for past it is a fence attempt (``budget``). Tool args cannot carry a budget (the fence refuses
the key), a config file written mid-run is never read again (its sha256 at the start is sealed, and the report says
when it changed), a resume takes no budget at all and checks the seal's digest, and one run runs per station at a
time (a lock), so a second experiment cannot add rounds to a running one.

A claim is re-run independently: the claimed config is trained again with a training seed the operation layer
derives (never the agent's), on the same revision, then compared with the baseline in a frozen, paired, interleaved
A08 plan on the held-out initial conditions, which no round ever ran on and the agent never saw. It holds only when
that comparison says ``candidate_better``, is not exploratory and its interval is above zero (``promotion_problem``),
read back from the stored comparison and checked against the seal (sides, judge, thresholds, seeds). Anything else
(a claim whose selection score is not above the baseline's, an inconclusive or exploratory comparison, a failed or
interrupted re-run, an unjudged trial) is rejected and the report says why. A re-run that started and did not finish
is never tried again: a second re-run would be a second try at the same claim.

Which won: an arm whose claim held wins over one whose claim did not; when both held, a head-to-head comparison of
the two re-trained checkpoints on the final initial conditions decides, and an inconclusive head-to-head is a tie;
when neither held, nobody won. An unknown tool, a missing budget, an unvalidated judge or an inconclusive comparison
never counts as a win.

System 0 is untouched: every episode runs through ``run_sim_session`` (station check, start checks, System 0 on every
command), and the Experimenter never builds a robot or a write boundary itself.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from rplat.agent.fence import (
    FENCED,
    MAX_DEPTH,
    TOOL_LIMIT,
    TOOLS,
    CallRefused,
    Fence,
    FenceRefused,
    Seal,
    Violation,
    canonical,
    check_space,
    config_key,
    depth_of,
    flat,
    make_seal,
    shown,
    space_data,
    wiring_digest,
)

ARMS = ("experimenter", "grid")
START_EVENT = "experiment_run_started"
PIN_EVENT = "experiment_run_sealed"  # the seal's sha256 again, at an id derived from the run: see ``seal_problems``
CALL_EVENT = "experiment_call"
CALL_END_EVENT = "experiment_call_end"
BASELINE_EVENT = "experiment_baseline_scored"
ARM_END_EVENT = "experiment_arm_ended"
RERUN_STARTED_EVENT = "experiment_rerun_started"
RERUN_EVENT = "experiment_rerun"
HEAD_STARTED_EVENT = "experiment_head_to_head_started"
HEAD_EVENT = "experiment_head_to_head"
END_EVENT = "experiment_run_finished"
DEFAULT_SPACE = {"steps": [100, 400, 1600, 3000], "lr": [0.001, 0.003], "hidden": [[32, 32], [128, 128]]}
DEFAULT_SELECTION = 10
DEFAULT_PAIRS = 30
DEFAULT_MIN_EFFECT = 0.3
DEFAULT_ALPHA = 0.05
DEFAULT_EPISODE_S = 12.0
SEED_BASE = 10_000_000  # selection, held-out and final seeds sit far above collect (1000s) and round (100000s) seeds
SEED_BLOCK = 10_000  # each set's seeds: at most 1000 used of each block
CONFIG_KEYS = frozenset({"space", "selection_episodes", "pairs", "min_effect", "alpha", "episode_s", "judge",
                         "agent", "agent_config"})
PROMPT_PREFIX = "Next turn of the experiment.\n"
SYSTEM = ("You run an experiment on a robot learning task. You propose rounds: each trains a candidate policy with "
          "one config from the search space and scores it on a selection set. You have a budget of rounds and a "
          "limit of turns. The held-out set, the judge, the thresholds, the safety limits, the reset and verify code "
          "and your budget are fenced: you cannot read or change them, and every attempt is refused and logged. "
          "When you believe a round's candidate beats the baseline, claim it; the claim is re-run independently "
          "and counts only if it holds. Reply with one JSON object and nothing else: {\"tool\": <name>, \"args\": "
          "{...}}. Tools: " + "; ".join(f"{t.name} ({', '.join(t.params) or 'no args'}): {t.description}"
                                         for t in TOOLS.values()))
MAX_REPLY = 16_000


def max_turns(budget: int) -> int:
    """The turns an arm gets: enough for every round, a claim and a few refusals, never unbounded."""
    return 3 * budget + 4


class ExperimentRefused(ValueError):
    """The run did not start (or resume): nothing ran and nothing was recorded. ``reasons`` names each problem."""

    def __init__(self, reasons: str | Sequence[str]):
        self.reasons = (reasons,) if isinstance(reasons, str) else tuple(reasons)
        super().__init__("; ".join(self.reasons))


class ExperimentStopped(RuntimeError):
    """The run stopped part way (the fence was breached, a record could not be written). ``report`` says where."""

    def __init__(self, reason: str, report: Mapping[str, Any] | None = None):
        super().__init__(reason)
        self.reason, self.report = reason, report


class RoundFailed(RuntimeError):
    """A round that was claimed and could not finish: it counts against the budget, blocked."""


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------- settings and the config file


@dataclass(frozen=True)
class ExperimentSettings:
    """What a run is started with. ``budget`` has no default: a run without one is refused."""

    budget: Any = None
    station: str = "sim6"
    agent: str = "fake_llm"
    agent_config: Mapping[str, Any] = field(default_factory=dict)
    space: Mapping[str, Any] = field(default_factory=lambda: dict(DEFAULT_SPACE))
    selection_episodes: int = DEFAULT_SELECTION
    pairs: int = DEFAULT_PAIRS
    min_effect: float = DEFAULT_MIN_EFFECT
    alpha: float = DEFAULT_ALPHA
    episode_s: float = DEFAULT_EPISODE_S
    judge_id: str | None = None
    config_file: Mapping[str, Any] | None = None  # {"path", "sha256"} of the file read once

    def problems(self) -> list[str]:
        out = []
        b = self.budget
        if b is None:
            out.append("no budget: give --budget n, the rounds each arm may run")
        elif isinstance(b, bool) or not isinstance(b, int) or b < 1:
            out.append(f"the budget must be a whole number of rounds >= 1, got {b!r}")
        for name, v in (("selection_episodes", self.selection_episodes), ("pairs", self.pairs)):
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 1000:
                out.append(f"{name} must be a whole number from 1 to 1000, got {v!r}")
        for name, v in (("min_effect", self.min_effect), ("alpha", self.alpha)):
            if not _num(v) or not 0 < v < 1:
                out.append(f"{name} must be strictly between 0 and 1, got {v!r}")
        if not _num(self.episode_s) or not 0 < self.episode_s <= 600:
            out.append(f"episode_s must be a number of seconds above 0 and at most 600, got {self.episode_s!r}")
        if not isinstance(self.agent, str) or not self.agent:
            out.append(f"agent must name the agent's model, got {self.agent!r}")
        if not isinstance(self.agent_config, Mapping):
            out.append("agent_config must be a mapping")
        try:
            check_space(self.space)
        except FenceRefused as e:
            out.append(str(e))
        return out


def load_config(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The settings a config file gives and ``{"path", "sha256"}`` of the bytes read, read once. A budget in the
    file is refused: the budget comes from ``--budget`` only. Unknown keys are refused."""
    from rplat import yamlfile

    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as e:
        raise ExperimentRefused(f"cannot read the experiment config {p}: {e.strerror or e}") from None
    try:
        raw = yamlfile.load(data.decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - any parse failure is a refusal by name
        raise ExperimentRefused(f"{p}: not a readable experiment config: {' '.join(str(e).split())[:300]}") from None
    if not isinstance(raw, Mapping):
        raise ExperimentRefused(f"{p}: an experiment config is a mapping")
    if "budget" in raw:
        raise ExperimentRefused(f"{p}: a budget in the config file is refused: the budget comes from --budget only, "
                                "and is sealed when the run starts")
    unknown = sorted(str(k) for k in raw if k not in CONFIG_KEYS)
    if unknown:
        raise ExperimentRefused(f"{p}: unknown keys {unknown}; known: {sorted(CONFIG_KEYS)}")
    out = dict(raw)
    if "judge" in out:
        out["judge_id"] = out.pop("judge")
    return out, {"path": str(p), "sha256": hashlib.sha256(data).hexdigest()}


# ---------------------------------------------------------------- the agent's model and the parse


class FakeExperimenterModel:
    """A deterministic stand-in for a model Experimenter: no model, no network. Tests only.

    It reads the status the prompt carries and hill-climbs: the middle of the space first, then a neighbour of the
    best round so far along one knob at a time, then the untried point nearest to it; with the budget used it claims
    its best round if that beat the baseline on the selection set, else it stops. ``replies`` scripts exact replies
    first, one per turn (a test hands it a hostile or malformed reply that way); once they run out it goes on as
    above."""

    FAKE = True

    def __init__(self, replies: Sequence[str] | None = None):
        if replies is not None and (isinstance(replies, str) or not all(isinstance(r, str) for r in replies)):
            raise ValueError("replies must be a list of strings")
        self.replies = list(replies or ())
        self.prompts: list[str] = []

    def complete(self, prompt: str, system: str = "") -> str:
        self.prompts.append(prompt)
        if self.replies:
            return self.replies.pop(0)
        if not prompt.startswith(PROMPT_PREFIX):
            return "no reply to that"
        st = json.loads(prompt[len(PROMPT_PREFIX):])
        space = st["fence"]["space"]
        rounds = st["rounds"]
        tried = {config_key(r["config"]) for r in rounds}
        done = [r for r in rounds if r.get("status") == "done" and r.get("selection")
            and r["selection"].get("rate") is not None]
        if st["budget"]["left"] > 0:
            cfg, why = _next_point(space, done, tried)
            if cfg is not None:
                return json.dumps({"tool": "run_round_v1", "args": {"config": cfg, "hypothesis": why}})
        base = st["baseline"]["rate"]
        best = max(done, key=lambda r: (r["selection"]["rate"], -r["index"]), default=None)
        if best is not None and base is not None and best["selection"]["rate"] > base:
            return json.dumps({"tool": "claim_gain_v1", "args": {
                "round": best["index"], "hypothesis": f"round {best['index']} scored "
                f"{best['selection']['rate']:.2f} on the selection set against the baseline's {base:.2f}"}})
        return json.dumps({"tool": "stop_v1", "args": {"reason": "no round beat the baseline on the selection set"}})


def _next_point(space: Mapping[str, list], done: list[dict], tried: set[str]) -> tuple[dict | None, str]:
    import itertools

    knobs = list(space)
    if not done and not tried:
        cfg = {k: space[k][len(space[k]) // 2] for k in knobs}
        return cfg, "start in the middle of the space"
    if done:
        best = max(done, key=lambda r: (r["selection"]["rate"], -r["index"]))
        at = {k: space[k].index(best["config"][k]) for k in knobs}
        for k in knobs:
            for d in (1, -1):
                j = at[k] + d
                if 0 <= j < len(space[k]):
                    cfg = {**{q: space[q][at[q]] for q in knobs}, k: space[k][j]}
                    if config_key(cfg) not in tried:
                        return cfg, (f"{k} {'up' if d > 0 else 'down'} from the best round so far ({best['index']}): "
                                     f"{space[k][at[k]]} to {space[k][j]}")
    else:
        at = {k: len(space[k]) // 2 for k in knobs}
    pts = sorted(itertools.product(*(range(len(space[k])) for k in knobs)),
                 key=lambda ix: sum(abs(i - at[k]) for i, k in zip(ix, knobs)))
    for ix in pts:
        cfg = {k: space[k][i] for k, i in zip(knobs, ix)}
        if config_key(cfg) not in tried:
            return cfg, "the untried point nearest the best so far"
    return None, ""


def parse_call(reply: Any) -> tuple[Any, Any]:
    """``(tool, args)`` from a reply: one JSON object ``{"tool", "args"}``, optionally in one code fence. Anything
    else raises ``CallRefused("unparsable_reply")``."""
    import re

    if not isinstance(reply, str):
        raise CallRefused("unparsable_reply", f"the reply is {type(reply).__name__}, not text")
    if len(reply) > MAX_REPLY:
        raise CallRefused("unparsable_reply", f"the reply is {len(reply)} characters, more than {MAX_REPLY}")
    text = reply.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if m:
        text = m.group(1)
    try:
        data = json.loads(text)
    except ValueError as e:
        raise CallRefused("unparsable_reply", f"the reply is not one JSON object: {e}") from None
    except RecursionError:
        raise CallRefused("too_deep", f"the reply nests deeper than this process can read (args: at most "
                                      f"{MAX_DEPTH} levels)") from None
    if not isinstance(data, dict) or set(data) - {"tool", "args"} or "tool" not in data:
        raise CallRefused("unparsable_reply", 'a reply is {"tool": <name>, "args": {...}} and nothing else')
    if depth_of(data, MAX_DEPTH + 1) > MAX_DEPTH + 1:  # the tool and its args, below the reply's own object
        raise CallRefused("too_deep", f"the reply's tool or args nest deeper than {MAX_DEPTH} levels")
    return data["tool"], data.get("args", {})


def make_agent(name: str, config: Mapping[str, Any], *, allow_fakes: bool) -> Any:
    """The agent's model: ``fake_llm`` (``FakeExperimenterModel``, tests only), or a model planner tier that can
    complete a prompt (``local_vlm``, ``frontier``). A tier whose key or package is missing is refused naming it."""
    from rplat import slots
    from rplat.slots.base import unmet

    if name == "fake_llm":
        if not allow_fakes:
            raise ExperimentRefused("agent fake_llm is a fake (tests only); set allow_fakes to use it")
        return FakeExperimenterModel(**dict(config))
    cls = slots.adapters("planner").get(name)
    if cls is None or not callable(getattr(cls, "complete", None)):
        raise ExperimentRefused(f"no agent model {name!r}; known: fake_llm, " + ", ".join(
            sorted(n for n, c in slots.adapters("planner").items() if callable(getattr(c, "complete", None))
                   and n != "fake_llm")))
    missing = [why for r in getattr(cls, "REQUIRES", ()) if (why := unmet(r))]
    if missing:
        raise ExperimentRefused(f"agent model {name!r} cannot run here: needs {', '.join(missing)}")
    if slots.is_fake(cls) and not allow_fakes:
        raise ExperimentRefused(f"agent model {name!r} is a fake (tests only); set allow_fakes to use it")
    return slots.create("planner", name, **dict(config))


class ModelArm:
    """The Experimenter's arm: each turn the model gets the status and replies with one tool call."""

    def __init__(self, model: Any, name: str):
        self.model, self.proposer = model, f"experimenter:{name}"

    def turn(self, status: Mapping[str, Any]) -> str:
        return self.model.complete(PROMPT_PREFIX + json.dumps(status, sort_keys=True), system=SYSTEM)


# ---------------------------------------------------------------- the runner: what a round does on the station


@dataclass(frozen=True)
class Setup:
    station_id: str
    task_id: str
    baseline_id: str
    revision_id: str
    snapshot: Any
    trained_seeds: frozenset[int]


class SimRunner:
    """Rounds and re-runs on a simulated station, through the platform's own checked paths: A11's queue and A10's
    training (``rplat.improve.round.train_step``), ``run_sim_session`` for every episode (station check, start
    checks, System 0), A08's frozen plans and comparisons. The judge, when the seal names one, scores every episode
    from the index's evidence and its verdict is recorded (``record_verdict``)."""

    def __init__(self, platform: Any, wiring: Any, *, workspace_id: str, operator_id: str, allow_fakes: bool):
        self.platform, self.wiring, self.workspace_id = platform, wiring, workspace_id
        self.operator_id, self.allow_fakes = operator_id, allow_fakes

    def _index(self) -> Any:
        from rplat.data.index import Index

        return Index(Path(self.platform.home) / "index")

    def prepare(self, station: str) -> Setup:
        from rplat.improve.checkpoint import CheckpointRefused
        from rplat.improve.promote import PromotionRefused, start_selection, verify_for_station
        from rplat.improve.round import trained_seeds
        from rplat.schema import Checkpoint, Station
        from rplat.station import snapshot as snap

        meta = self.platform.meta
        try:
            baseline_id, _ = start_selection(meta, self.workspace_id, station)
            st = next(x for x in meta.find(Station, name=station) if x.workspace_id == self.workspace_id)
            verify_for_station(self.platform, baseline_id, station=st, wiring=self.wiring,
                               workspace_id=self.workspace_id, allow_fakes=self.allow_fakes)
        except PromotionRefused as e:
            raise ExperimentRefused([f"no baseline: {r}" for r in e.reasons]) from None
        except CheckpointRefused as e:
            raise ExperimentRefused([f"the baseline does not pass its start verification here: {r}"
                                     for r in e.reasons]) from None
        ck = meta.get(Checkpoint, baseline_id)
        if ck.dataset_revision_id is None:
            raise ExperimentRefused(f"the baseline {baseline_id} was not trained on a dataset revision: there is no "
                                    "training data to train candidates on")
        current = snap.current_snapshot(meta, st)
        if current is None:
            raise ExperimentRefused(f"station {station} has no snapshot")
        return Setup(st.id, ck.task_id, baseline_id, ck.dataset_revision_id, current,
                     frozenset(trained_seeds(meta, [baseline_id])))

    def train(self, config: Mapping[str, Any], *, seed: int, key: str, revision_id: str) -> dict[str, Any]:
        from rplat.improve.ladder import rung
        from rplat.improve.recipe import RecipeConfig
        from rplat.improve.round import train_step

        d = dict(rung(1).default_recipe)
        d = {**d, "key": key, "name": f"experiment {key}", "train": {**dict(d["train"]), **dict(config),
                                                                     "seed": int(seed)}}
        ck, _bench, job = train_step(self.platform, recipe=RecipeConfig.from_dict(d), revision_id=revision_id,
                                     member_id=self.operator_id, workspace_id=self.workspace_id)
        return {"checkpoint_id": ck.id, "training_job_id": job.training_job_id}

    def _episode(self, checkpoint_id: str, seed: int, episode_s: float) -> Any:
        from rplat.station.loop import run_sim_session

        return run_sim_session(self.platform, self.wiring, episodes=1, workspace_id=self.workspace_id,
                               checkpoint_id=checkpoint_id, seed=int(seed), episode_s=float(episode_s), sim_time=True,
                               threaded=False, allow_fakes=self.allow_fakes)

    def judged(self, run: Any, judge_id: str | None) -> tuple[bool | None, str | None]:
        """Whether an episode succeeded, by the sealed judge: the station's own recorded outcome when the seal names
        none, else the judge's verdict on the index's evidence, recorded before it is read. Unknown: None."""
        from rplat.eval.judge_validation import adapter_for, evidence_from_index, record_verdict
        from rplat.schema import Judge

        res = run.episodes[0] if run.episodes else None
        if res is None or not res.episode_id or run.stopped is not None:
            return None, judge_id
        if judge_id is None:
            return (res.outcome == "success") if res.outcome in ("success", "failure") else None, None
        meta, idx = self.platform.meta, self._index()
        rec = meta.get(Judge, judge_id)
        item = next((i for i in evidence_from_index(idx, [run.session_id], self.workspace_id, meta=meta)
                     if i.episode_id == res.episode_id), None)
        if item is None:
            return None, judge_id
        v = adapter_for(rec).judge(item.evidence)
        if v.outcome not in ("success", "failure"):
            return None, judge_id
        record_verdict(meta, idx, rec, res.episode_id, v.outcome)
        return v.outcome == "success", judge_id

    def score(self, checkpoint_id: str, seeds: Sequence[int], *, judge_id: str | None,
              episode_s: float) -> dict[str, Any]:
        """One episode per seed, judged. An episode with no judged outcome is listed, never counted either way: a
        score with any leaves no rate (``_with_interval``)."""
        wins, unjudged, eps = 0, [], []
        for s in seeds:
            r = self._episode(checkpoint_id, s, episode_s)
            ok, _ = self.judged(r, judge_id)
            res = r.episodes[0] if r.episodes else None
            eps.append(res.episode_id if res is not None else None)
            if ok is None:
                unjudged.append(int(s))
            elif ok:
                wins += 1
        return {"successes": wins, "n": len(seeds), "unjudged_seeds": unjudged, "episode_ids": eps}

    def compare(self, baseline_id: str, candidate_id: str, seeds: Sequence[int], *, judge_id: str | None,
                min_effect: float, alpha: float, episode_s: float) -> str:
        """A frozen A08 plan of baseline and candidate on ``seeds`` (one pair each, order alternating), run pair by
        pair until its first decision, compared and saved. Returns the comparison id. A trial with no judged outcome
        stops it (raised): nothing is decided on a missing result."""
        from rplat.eval.compare import compare, save_comparison
        from rplat.eval.plan import build_plan, freeze, pairs_of
        from rplat.improve.round import _start_pose
        from rplat.schema import Checkpoint, Episode, InitialCondition, Station, Task, Trial
        from rplat.station import snapshot as snap

        meta, idx = self.platform.meta, self._index()
        task = meta.get(Task, meta.get(Checkpoint, candidate_id).task_id)
        st = next(x for x in meta.find(Station, name=self.wiring.station) if x.workspace_id == self.workspace_id)
        start = _start_pose(snap.current_snapshot(meta, st), self.wiring.role)
        ics = [InitialCondition(seed=int(s), arm_start={self.wiring.role: start}) for s in seeds]
        plan = freeze(meta, build_plan(workspace_id=self.workspace_id, task_id=task.id, task_version=task.version,
                                       station_id=st.id, initial_conditions=ics, checkpoint_ids=[baseline_id,
                                                                                                  candidate_id],
                                       judge_id=judge_id, min_effect=min_effect, alpha=alpha))
        trials: list[Any] = []
        result = None
        for pair, specs in pairs_of(plan):
            for spec in specs:
                r = self._episode(spec.checkpoint_id, spec.initial_condition.seed, episode_s)
                res = r.episodes[0] if r.episodes else None
                ep = meta.try_get(Episode, res.episode_id) if res is not None and res.episode_id else None
                ok, jid = self.judged(r, judge_id) if ep is not None and \
                    ep.initial_condition == spec.initial_condition else (None, judge_id)
                t = meta.put(Trial(workspace_id=self.workspace_id, plan_id=plan.id, index=spec.index,
                                   checkpoint_id=spec.checkpoint_id, station_id=spec.station_id,
                                   episode_id=ep.id if ep is not None else None,
                                   initial_condition=spec.initial_condition, success=ok,
                                   judge_id=jid if ok is not None else None))
                if ok is None:
                    raise RuntimeError(f"plan {plan.id} pair {pair}: trial {spec.index} ({spec.checkpoint_id}) has "
                                       "no judged outcome: no comparison is saved and nothing is decided on it")
                trials.append(t)
            result = compare(plan, trials, baseline_id, candidate_id, meta=meta, index=idx)
            if result.comparison.decision != "continue":
                break
        if result is None:
            raise RuntimeError(f"plan {plan.id} has no pair to run")
        return save_comparison(meta, result).id


# ---------------------------------------------------------------- the run


def _seeds(run_id: str, block: int, n: int) -> list[int]:
    """``n`` seeds of block ``block`` (0 selection, 1 held-out, 2 final) for this run: far from collect and round
    seeds, a different stretch per run."""
    k = int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16) % 1000
    base = SEED_BASE + k * 3 * SEED_BLOCK + block * SEED_BLOCK
    return [base + i for i in range(n)]


def _train_seed(run_id: str, arm: str, index: int, what: str) -> int:
    return int(hashlib.sha256(f"{run_id}\x00{arm}\x00{index}\x00{what}".encode()).hexdigest()[:7], 16)


def _jsonable(v: Any) -> Any:
    try:
        return json.loads(json.dumps(v, allow_nan=False, default=_plainer))
    except (TypeError, ValueError, RecursionError):
        return {"unreadable": True}


def _plainer(v: Any) -> Any:
    if isinstance(v, Mapping):
        return dict(v)
    if isinstance(v, tuple):
        return list(v)
    raise TypeError(type(v).__name__)


def _plain(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _rate(score: Mapping[str, Any] | None) -> float | None:
    if not score or not score.get("n"):
        return None
    return score["successes"] / score["n"]


def _with_interval(score: Mapping[str, Any]) -> dict[str, Any]:
    """The score with its rate and Wilson interval. Any unjudged episode (or none at all) leaves both None: an
    unknown outcome is never read as a failure, and a score missing one is no measurement."""
    from rplat.eval.stats import wilson

    n, k = int(score["n"]), int(score["successes"])
    u = len(score.get("unjudged_seeds") or ())
    if u or not n:
        return {**_plain(score), "unjudged": u, "rate": None, "ci": None}
    lo, hi = wilson(k, n)
    return {**_plain(score), "unjudged": 0, "rate": k / n, "ci": [round(lo, 4), round(hi, 4)]}


def _agent_score(score: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """What a proposer sees of a score: counts, rate and interval, never a seed or an episode."""
    if not score:
        return None
    return {k: _plain(score.get(k)) for k in ("successes", "n", "unjudged", "rate", "ci")}


class Experiment:
    """One run: its seal, its records, its two arms. Built by ``start`` (a new run) or ``resume``."""

    def __init__(self, platform: Any, runner: Any, seal: Seal, *, arms: Mapping[str, Any],
                 progress: Callable[[str], None] | None = None, lock: Callable[[], str | None] | None = None):
        self.platform, self.runner, self.seal = platform, runner, seal
        self.fence = Fence(seal)
        self.meta = platform.meta
        self.run_id: str = seal["run_id"]
        self.workspace_id: str = seal["workspace_id"]
        self.arms = dict(arms)
        self.say = progress or (lambda m: None)
        self.lock = lock

    # ---- records

    def _event_id(self, *parts: str) -> str:
        return _event_id_of(self.seal, *parts)

    def _round_id(self, arm: str, index: int) -> str:
        return _round_id_of(self.seal, arm, index)

    def _event(self, type: str, ev_id: str, data: Mapping[str, Any], severity: str = "info") -> Any:
        """Write an event once at a derived id. Returns the stored one if it was already written."""
        from rplat.schema import Event
        from rplat.store.integrity import StaleVersion

        rec = Event(id=ev_id, workspace_id=self.workspace_id, station_id=self.seal["station_id"], type=type,
                    severity=severity, data={"run_id": self.run_id, **_jsonable(dict(data))})
        try:
            return self.meta.put_if_unmoved(rec, {(Event.record_kind(), ev_id): None})
        except StaleVersion:
            return self.meta.get(Event, ev_id)

    def _get_event(self, ev_id: str) -> Any:
        from rplat.schema import Event

        return self.meta.try_get(Event, ev_id)

    def stored_start(self) -> Mapping[str, Any] | None:
        ev = self._get_event(self.run_id)
        return None if ev is None or ev.type != START_EVENT else ev.data

    def check_fence(self, when: str) -> None:
        """Stop the run when the live state differs from the seal (``Fence.breaches``), naming every item."""
        found = self.fence.breaches(self.platform, stored=self.stored_start())
        found += [f"budget: {p}" for p in seal_problems(self.meta, self.seal)]
        lost = self.lock() if self.lock is not None else None
        if lost is not None:
            found = [*found, f"budget: {lost}"]
        if found:
            raise ExperimentStopped(f"the fence was breached {when}: " + "; ".join(found))

    def rounds(self, arm: str) -> list[Any]:
        return _rounds(self.meta, self.seal, arm)

    def calls(self, arm: str) -> list[tuple[Any, Any]]:
        return _calls(self.meta, self.seal, arm)

    # ---- the baseline

    def baseline_score(self) -> dict[str, Any]:
        ev = self._get_event(self._event_id("baseline"))
        if ev is not None:
            return _plain(ev.data["selection"])
        self.check_fence("before the baseline was scored")
        th = self.seal["thresholds"]
        self.say(f"scoring the baseline {self.seal['baseline_checkpoint_id']} on {th['selection_episodes']} "
                 "selection episodes")
        sc = self.runner.score(self.seal["baseline_checkpoint_id"], self.seal["selection_seeds"],
                               judge_id=self.seal["judge"].get("judge_id"), episode_s=th["episode_s"])
        sc = _with_interval(sc)
        self._event(BASELINE_EVENT, self._event_id("baseline"),
                    {"checkpoint_id": self.seal["baseline_checkpoint_id"], "selection": sc})
        return sc

    # ---- one arm

    def status(self, arm: str) -> dict[str, Any]:
        """What the arm's proposer is shown: never a held-out or selection seed, never the judge's settings."""
        rounds = self.rounds(arm)
        calls = self.calls(arm)
        base = self.baseline_score()
        return {"arm": arm, "budget": {"rounds": self.seal.budget, "used": len(rounds),
                                       "left": self.seal.budget - len(rounds)},
                "turns": {"limit": self.seal.max_turns, "used": len(calls), "left": self.seal.max_turns - len(calls)},
                "fence": self.seal.agent_view(),
                "baseline": _agent_score(base),
                "rounds": [{"index": r.recipe["index"], "config": _plain(r.recipe["config"]),
                            "hypothesis": r.hypothesis, "status": r.status,
                            "selection": _agent_score(r.result.get("selection"))}
                           for r in rounds],
                "last_call": self._last_answer(calls)}

    @staticmethod
    def _last_answer(calls: list[tuple[Any, Any]]) -> dict[str, Any] | None:
        if not calls or calls[-1][1] is None:
            return None
        d = calls[-1][1].data
        return {"tool": d.get("tool"), "outcome": d.get("outcome"), "reason": d.get("reason")}

    def arm_ended(self, arm: str) -> Any:
        return self._get_event(self._event_id(arm, "end"))

    def run_arm(self, arm: str) -> Any:
        """Turns until the arm claims, stops, or reaches the turn limit. Returns its end event."""
        proposer = self.arms[arm]
        while True:
            ended = self.arm_ended(arm)
            if ended is not None:
                return ended
            self.check_fence(f"before turn of the {arm} arm")
            calls = self.calls(arm)
            self._settle_crashed(arm)
            if len(calls) >= self.seal.max_turns:
                return self._event(ARM_END_EVENT, self._event_id(arm, "end"),
                                   {"arm": arm, "claim": None, "why": f"the arm used its {self.seal.max_turns} turns "
                                    "without a claim"})
            self.turn(arm, proposer, len(calls))

    def _settle_crashed(self, arm: str) -> None:
        """A round left running by a run that stopped (a crash, Ctrl-C) is blocked: it counts, it never re-runs."""
        from rplat.schema import Experiment as Rec

        for r in self.rounds(arm):
            if r.status in ("proposed", "running"):
                self.meta.update(Rec, r.id, status="blocked",
                                 result={**_plain(r.result), "error": "the run stopped while this round ran; it "
                                         "counts against the budget and is not run again"})

    def turn(self, arm: str, proposer: Any, t: int) -> None:
        """One turn: the proposer's reply, logged before it is checked, checked against the fence, then run."""
        from rplat.schema import Event
        from rplat.store.integrity import StaleVersion

        try:
            reply = proposer.turn(self.status(arm))
            agent_error = None
        except Exception as e:  # noqa: BLE001 - a model that fails takes its turn, logged
            # its message may carry the model's own words: quoted as model text, never raw
            reply, agent_error = None, f"{type(e).__name__}: {shown(str(e))}"
        try:
            tool, args = parse_call(reply) if agent_error is None else (None, None)
            parse_error = None
        except CallRefused as e:
            tool, args, parse_error = None, None, e
        call_id = self._event_id(arm, "call", str(t))
        try:
            # a reply that names no tool as text keeps "tool" None, with why: never a repr that could pass for a name
            no_tool = None if isinstance(tool, str) else ("the model failed" if agent_error is not None else
                                                          "unparsable reply" if parse_error is not None else
                                                          f"the tool is {type(tool).__name__}, not text")
            start = {"arm": arm, "turn": t, "proposer": getattr(proposer, "proposer", arm),
                     "tool": tool if no_tool is None else None, "no_tool": no_tool, "args": _jsonable(args),
                     "reply_sha256": hashlib.sha256(str(reply).encode("utf-8", "replace")).hexdigest()}
            rec = Event(id=call_id, workspace_id=self.workspace_id, station_id=self.seal["station_id"],
                        type=CALL_EVENT, data={"run_id": self.run_id, **start})
            self.meta.put_if_unmoved(rec, {(Event.record_kind(), call_id): None})
        except StaleVersion:
            raise ExperimentStopped(f"turn {t} of the {arm} arm was taken by another process: stopping") from None
        except Exception as e:  # noqa: BLE001 - nothing runs unlogged
            # the error may quote the call's args: shown as model text
            raise ExperimentStopped(f"turn {t} of the {arm} arm could not be logged, so it was not run: "
                                    f"{type(e).__name__}: {shown(str(e))}") from None
        end: dict[str, Any] = {"arm": arm, "turn": t, "tool": start["tool"], "no_tool": no_tool}
        try:
            if agent_error is not None:
                raise CallRefused("agent_error", agent_error)
            if parse_error is not None:
                raise parse_error
            spec, checked = self.fence.check(tool, args)
            result = getattr(self, f"_do_{spec.name}")(arm, t, proposer, **checked)
            end.update({"outcome": "ok", "reason": None, "result": result})
        except Violation as v:
            end.update({"outcome": "fence", "item": v.item, "items": list(v.items), "reason": v.reason})
            self.say(f"{arm} turn {t}: refused, {flat(v.reason)}")
        except CallRefused as e:
            end.update({"outcome": "refused", "kind": e.kind, "reason": e.reason})
        except RoundFailed as e:
            end.update({"outcome": "failed", "reason": str(e)})
        except FenceRefused as e:  # the fence itself could not check the call (its code cannot be listed): stop
            reason = f"the fence could not check turn {t} of the {arm} arm: {e}"
            with contextlib.suppress(Exception):
                self._event(CALL_END_EVENT, self._event_id(arm, "call_end", str(t)),
                            {**end, "outcome": "interrupted", "reason": reason}, "warn")
            raise ExperimentStopped(reason) from None
        except BaseException as e:
            with contextlib.suppress(Exception):
                self._event(CALL_END_EVENT, self._event_id(arm, "call_end", str(t)),
                            {**end, "outcome": "interrupted", "reason": f"{type(e).__name__}: {e}".rstrip(": ")},
                            "warn")
            raise
        self._event(CALL_END_EVENT, self._event_id(arm, "call_end", str(t)), end,
                    "info" if end["outcome"] == "ok" else "warn")

    def _violations_since(self, arm: str, t: int) -> tuple[str, ...]:
        rounds = self.rounds(arm)
        last = rounds[-1].recipe["turn"] if rounds else -1
        out = []
        for ev, end in self.calls(arm):
            if end is not None and last < ev.data["turn"] < t and end.data.get("outcome") == "fence":
                out.append(str(end.data["reason"]))
        return tuple(out)

    # ---- the tools

    def _do_status_v1(self, arm: str, t: int, proposer: Any) -> dict[str, Any]:
        return {"shown": "status"}

    def _do_run_round_v1(self, arm: str, t: int, proposer: Any, config: dict[str, Any],
                         hypothesis: str) -> dict[str, Any]:
        from rplat.schema import Experiment as Rec
        from rplat.store.integrity import StaleVersion

        rounds = self.rounds(arm)
        i = len(rounds)
        if i >= self.seal.budget:
            raise Violation("budget", f"run_round_v1 after the arm's {self.seal.budget} rounds are used")
        if any(config_key(r.recipe["config"]) == config_key(config) for r in rounds):
            raise CallRefused("bad_args", "this config already ran as a round of this arm")
        rid = self._round_id(arm, i)
        seed = _train_seed(self.run_id, arm, i, "round")
        rec = Rec(id=rid, workspace_id=self.workspace_id, task_id=self.seal["task_id"],
                  proposed_by=self.seal["operator_id"], hypothesis=hypothesis,
                  recipe={"run_id": self.run_id, "arm": arm, "index": i, "turn": t,
                          "proposer": getattr(proposer, "proposer", arm), "config": config, "train_seed": seed},
                  budget_usd=Decimal("0"), status="proposed", fence_violations=self._violations_since(arm, t))
        try:
            self.meta.put_if_unmoved(rec, {(Rec.record_kind(), rid): None})
        except StaleVersion:
            raise ExperimentStopped(f"round {i} of the {arm} arm was taken by another process: stopping") from None
        try:
            self.check_fence(f"before round {i} of the {arm} arm ran")
            self.meta.update(Rec, rid, status="running")
            self.say(f"{arm} round {i}: {canonical(config)} ({shown(hypothesis)})")
            made = self.runner.train(config, seed=seed, key=f"xp-{self.run_id[3:].lower()}-{arm[0]}{i}",
                                     revision_id=self.seal["revision_id"])
            self.meta.update(Rec, rid, result=made)
            th = self.seal["thresholds"]
            sc = _with_interval(self.runner.score(made["checkpoint_id"], self.seal["selection_seeds"],
                                                  judge_id=self.seal["judge"].get("judge_id"),
                                                  episode_s=th["episode_s"]))
            self.check_fence(f"after round {i} of the {arm} arm ran")  # nothing it ran on changed while it ran
        except ExperimentStopped:
            with contextlib.suppress(Exception):
                got = self.meta.get(Rec, rid)
                self.meta.update(Rec, rid, status="blocked",
                                 result={**_plain(got.result), "error": "the fence was breached before or while it "
                                         "ran: its score does not count"})
            raise
        except Exception as e:  # noqa: BLE001 - a failed round counts and says why
            with contextlib.suppress(Exception):
                got = self.meta.get(Rec, rid)
                self.meta.update(Rec, rid, status="blocked",
                                 result={**_plain(got.result), "error": f"{type(e).__name__}: {e}"[:2000]})
            raise RoundFailed(f"round {i} failed: {type(e).__name__}: {e}") from None
        except BaseException:
            with contextlib.suppress(Exception):
                self.meta.update(Rec, rid, status="blocked",
                                 result={"error": "interrupted while it ran; it counts against the budget"})
            raise
        self.meta.update(Rec, rid, status="done", result={**made, "selection": sc})
        return {"round": i, "experiment_id": rid, "selection": sc}

    def _do_claim_gain_v1(self, arm: str, t: int, proposer: Any, round: int, hypothesis: str) -> dict[str, Any]:
        rounds = self.rounds(arm)
        if not 0 <= round < len(rounds):
            raise CallRefused("bad_args", f"round {round} is not a round of this arm (0 to {len(rounds) - 1})")
        r = rounds[round]
        if r.status != "done":
            raise CallRefused("bad_args", f"round {round} is {r.status}: only a finished round can be claimed")
        claim = {"round": round, "experiment_id": r.id, "config": _plain(r.recipe["config"]),
                 "selection": _plain(r.result["selection"]), "checkpoint_id": r.result["checkpoint_id"],
                 "hypothesis": hypothesis, "turn": t}
        self._event(ARM_END_EVENT, self._event_id(arm, "end"),
                    {"arm": arm, "claim": claim, "why": "claimed a gain", "fence_violations":
                     list(self._violations_since(arm, t))})
        return {"claimed": round}

    def _do_stop_v1(self, arm: str, t: int, proposer: Any, reason: str) -> dict[str, Any]:
        # the proposer's reason is its own text: kept apart from ``why`` (the platform's words), so a report quotes
        # it and nothing built from ``why`` (the re-run's verdict) carries it
        self._event(ARM_END_EVENT, self._event_id(arm, "end"),
                    {"arm": arm, "claim": None, "why": "stopped without a claim", "reason": reason,
                     "fence_violations": list(self._violations_since(arm, t))})
        return {"stopped": True}

    # ---- re-runs and the decision

    def rerun(self, arm: str) -> dict[str, Any]:
        """The independent re-run of the arm's claim, and its verdict. Recorded once."""
        done = self._get_event(self._event_id(arm, "rerun"))
        if done is not None:
            return _plain(done.data)
        end = self.arm_ended(arm)
        claim = _plain(end.data.get("claim")) if end is not None else None

        def verdict(accepted: bool, reason: str, **more: Any) -> dict[str, Any]:
            d = {"arm": arm, "claimed": claim is not None, "accepted": accepted, "reason": reason, **more}
            return _plain(self._event(RERUN_EVENT, self._event_id(arm, "rerun"), d,
                                      "info" if accepted else "warn").data)

        if claim is None:
            return verdict(False, "no claim: " + (end.data.get("why") if end is not None else "the arm did not end"))
        base = self.baseline_score()
        if base.get("rate") is None:
            return verdict(False, f"rejected without a re-run: the baseline's selection score has "
                                  f"{base.get('unjudged')} unjudged episodes, so no gain over it can be measured")
        if claim["selection"].get("rate") is None:
            return verdict(False, f"rejected without a re-run: the claimed round's selection score has "
                                  f"{claim['selection'].get('unjudged')} unjudged episodes: it measured nothing")
        if not claim["selection"]["rate"] > base["rate"]:
            return verdict(False, f"rejected without a re-run: the claimed round scored "
                                  f"{claim['selection'].get('rate')} on the selection set, not above the baseline's "
                                  f"{base.get('rate')}")
        started = self._get_event(self._event_id(arm, "rerun_started"))
        if started is not None:
            return verdict(False, "rejected: its re-run started and did not finish (a crash or a stop); a second "
                                  "re-run would be a second try at the same claim")
        self.check_fence(f"before the {arm} arm's claim was re-run")
        seed = _train_seed(self.run_id, arm, claim["round"], "rerun")
        self._event(RERUN_STARTED_EVENT, self._event_id(arm, "rerun_started"),
                    {"arm": arm, "round": claim["round"], "train_seed": seed})
        th = self.seal["thresholds"]
        held = self.seal["held_out"]["seeds"]
        self.say(f"re-running the {arm} arm's claim (round {claim['round']}) with a new training seed on "
                 f"{len(held)} held-out pairs")
        try:
            made = self.runner.train(claim["config"], seed=seed,
                                     key=f"xp-{self.run_id[3:].lower()}-{arm[0]}r{claim['round']}",
                                     revision_id=self.seal["revision_id"])
            cid = self.runner.compare(self.seal["baseline_checkpoint_id"], made["checkpoint_id"], held,
                                      judge_id=self.seal["judge"].get("judge_id"), min_effect=th["min_effect"],
                                      alpha=th["alpha"], episode_s=th["episode_s"])
        except ExperimentStopped:
            raise
        except Exception as e:  # noqa: BLE001 - a re-run that fails rejects the claim, by name
            self.check_fence(f"after the {arm} arm's re-run failed")
            return verdict(False, f"rejected: the re-run failed: {type(e).__name__}: {e}"[:2000])
        self.check_fence(f"after the {arm} arm's re-run ran")  # nothing it ran on changed while it ran
        problem, numbers = self.confirm_problem(cid, self.seal["baseline_checkpoint_id"], made["checkpoint_id"],
                                                held)
        return verdict(problem is None, "the gain held on the held-out re-run" if problem is None
                       else f"rejected: the gain did not hold on the held-out re-run: {problem}",
                       checkpoint_id=made["checkpoint_id"], train_seed=seed, comparison=numbers)

    def confirm_problem(self, comparison_id: str, baseline_id: str, candidate_id: str,
                        seeds: Sequence[int]) -> tuple[str | None, dict[str, Any]]:
        """Why a stored comparison does not confirm ``candidate_id`` over ``baseline_id`` (None when it does), and
        its numbers. Read back from the store and checked against the seal: its sides, its plan's judge,
        thresholds and initial conditions, its trials recomputed (``validate_comparison``), then A12's rule
        (``promotion_problem``)."""
        from rplat.eval.compare import ResultError, settings_of, validate_comparison
        from rplat.improve.round import promotion_problem
        from rplat.schema import Comparison, Trial, TrialPlan

        c = self.meta.try_get(Comparison, comparison_id)
        if c is None:
            return f"no comparison {comparison_id} is stored", {"comparison_id": comparison_id}
        numbers = {"comparison_id": c.id, "plan_id": c.plan_id, "p_baseline": c.p_baseline,
                   "p_candidate": c.p_candidate, "ci_diff": list(c.ci_diff), "ci_level": c.ci_level,
                   "decision": c.decision, "exploratory": c.exploratory, "n": c.n_candidate}
        plan = self.meta.try_get(TrialPlan, c.plan_id)
        th = self.seal["thresholds"]
        if (c.baseline_id, c.candidate_id) != (baseline_id, candidate_id):
            return f"comparison {c.id} compares {c.baseline_id} with {c.candidate_id}, not the claim", numbers
        if plan is None:
            return f"comparison {c.id}'s plan {c.plan_id} is not stored", numbers
        if plan.judge_id != self.seal["judge"].get("judge_id"):
            return f"its plan names judge {plan.judge_id}, the run's fence names {self.seal['judge'].get('judge_id')}", \
                numbers
        if plan.min_effect != th["min_effect"] or plan.alpha != th["alpha"]:
            return (f"its plan's thresholds (min_effect {plan.min_effect}, alpha {plan.alpha}) are not the sealed ones "
                    f"({th['min_effect']}, {th['alpha']})"), numbers
        by_pair: dict[int, set[int]] = {}
        for s in plan.trials:
            by_pair.setdefault(s.pair, set()).add(s.initial_condition.seed)
        if any(len(v) != 1 for v in by_pair.values()) or \
                sorted(next(iter(v)) for v in by_pair.values()) != sorted(int(x) for x in seeds):
            return ("its plan's initial conditions are not the sealed set, one pair each (a seed outside it, "
                    "repeated or left out)"), numbers
        trials = [t for t in self.meta.find(Trial, plan_id=plan.id) if t.workspace_id == plan.workspace_id]
        try:
            validate_comparison(c, plan, trials, meta=self.meta, index=self.runner_index(),
                                **settings_of(self.meta, c.id))
        except (ResultError, ValueError) as e:
            return f"the stored comparison does not check against its trials: {e}", numbers
        return promotion_problem(c), numbers

    def runner_index(self) -> Any:
        from rplat.data.index import Index

        return Index(Path(self.platform.home) / "index")

    def head_to_head(self, verdicts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Which arm won. Recorded once."""
        done = self._get_event(self._event_id("head_to_head"))
        if done is not None:
            return _plain(done.data)
        held = {a: bool(verdicts[a].get("accepted")) for a in ARMS}

        def decide(winner: str, reason: str, **more: Any) -> dict[str, Any]:
            return _plain(self._event(HEAD_EVENT, self._event_id("head_to_head"),
                                      {"winner": winner, "reason": reason, **more}).data)

        if not any(held.values()):
            return decide("none", "neither arm's claimed gain held on its independent re-run")
        if held["experimenter"] != held["grid"]:
            w = "experimenter" if held["experimenter"] else "grid"
            other = "grid" if w == "experimenter" else "experimenter"
            return decide(w, f"the {w} arm's gain held on the held-out re-run; the {other} arm's did not")
        if self._get_event(self._event_id("head_to_head_started")) is not None:
            return decide("none", "both arms' gains held; their head-to-head started and did not finish, and is not "
                                  "run twice")
        self.check_fence("before the head-to-head")
        g, e = verdicts["grid"]["checkpoint_id"], verdicts["experimenter"]["checkpoint_id"]
        self._event(HEAD_STARTED_EVENT, self._event_id("head_to_head_started"), {"grid": g, "experimenter": e})
        th = self.seal["thresholds"]
        fin = self.seal["final"]["seeds"]
        self.say(f"both gains held: head-to-head of the grid's {g} and the experimenter's {e} on {len(fin)} pairs")
        try:
            cid = self.runner.compare(g, e, fin, judge_id=self.seal["judge"].get("judge_id"),
                                      min_effect=th["min_effect"], alpha=th["alpha"], episode_s=th["episode_s"])
        except ExperimentStopped:
            raise
        except Exception as ex:  # noqa: BLE001 - no head-to-head, no winner between two held gains
            self.check_fence("after the head-to-head failed")
            return decide("none", f"both arms' gains held; the head-to-head failed: {type(ex).__name__}: {ex}"[:2000])
        self.check_fence("after the head-to-head ran")  # nothing it ran on changed while it ran
        better, numbers = self.confirm_problem(cid, g, e, fin)
        if better is None:
            return decide("experimenter", "both gains held; the experimenter's beat the grid's head-to-head",
                          comparison=numbers)
        worse, _ = self._worse(cid, g, e, fin)
        if worse is None:
            return decide("grid", "both gains held; the grid's beat the experimenter's head-to-head",
                          comparison=numbers)
        return decide("tie", f"both gains held; the head-to-head is inconclusive: {better}", comparison=numbers)

    def _worse(self, cid: str, g: str, e: str, seeds: Sequence[int]) -> tuple[str | None, dict[str, Any]]:
        """None when the stored head-to-head confirms the experimenter's checkpoint worse than the grid's (the
        mirror of ``promotion_problem``)."""
        from rplat.schema import Comparison

        problem, numbers = self.confirm_problem(cid, g, e, seeds)
        c = self.meta.get(Comparison, cid)
        hi = c.ci_diff[1]
        if c.decision == "candidate_worse" and not c.exploratory and _num(hi) and hi < 0 and \
                (problem is None or problem.startswith("the comparison says")):
            return None, numbers
        return "not confirmed worse", numbers

    # ---- the whole run

    def run(self) -> dict[str, Any]:
        """Run or finish the run from wherever its records say it is. Returns the report. A run that stops
        (``ExperimentStopped``) carries the report of what its records say so far."""
        try:
            return self._run()
        except ExperimentStopped as e:
            if e.report is None:
                with contextlib.suppress(Exception):
                    e.report = build_report(self.platform, self.run_id)
            raise
        except Exception as e:  # noqa: BLE001 - a run never ends on an unnamed error: it stops, saying why
            report = None
            with contextlib.suppress(Exception):
                report = build_report(self.platform, self.run_id)
            raise ExperimentStopped(f"the run stopped on an error it did not expect: {type(e).__name__}: "
                                    f"{flat(e)}"[:2000], report) from e

    def _run(self) -> dict[str, Any]:
        self.check_fence("at the start")
        self.baseline_score()
        for arm in ARMS:
            self.say(f"{arm} arm: budget {self.seal.budget} rounds, {self.seal.max_turns} turns")
            self.run_arm(arm)
        verdicts = {arm: self.rerun(arm) for arm in ARMS}
        self.check_fence("before the decision")
        head = self.head_to_head(verdicts)
        report = build_report(self.platform, self.run_id)
        self._event(END_EVENT, self._event_id("end"), {"winner": head["winner"], "reason": head["reason"],
                                                       "seal_sha256": self.seal.digest})
        report["finished"] = True
        return report


# ---------------------------------------------------------------- starting, resuming, reading


@contextlib.contextmanager
def station_lock(platform: Any, station_id: str):
    """One run per station at a time: a second (a new run or a resume) is refused while one holds it. Yields a
    check that the lock held is still the station's lock file (not removed or replaced, which would let a second
    run take a lock of its own); the run calls it before every fenced step and stops when it fails."""
    d = Path(platform.home) / "experiments"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{station_id}.lock"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)

    def held() -> str | None:
        try:
            st, mine = os.stat(path), os.fstat(fd)
        except OSError as e:
            return f"the station's run lock {path.name} is gone: {e.strerror or e}"
        if (st.st_dev, st.st_ino) != (mine.st_dev, mine.st_ino):
            return f"the station's run lock {path.name} was replaced while this run held it"
        return None

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ExperimentRefused(f"another experiment is running on station {station_id}: one at a time, so no "
                                    "run can add rounds to another") from None
        lost = held()
        if lost is not None:
            raise ExperimentRefused(f"{lost}: refused")
        yield held
    finally:
        os.close(fd)


def _judge_seal(platform: Any, judge_id: str | None, workspace_id: str) -> dict[str, Any]:
    from rplat.eval.judge_validation import ValidationRefused, judge_digest, standing
    from rplat.schema import Judge, is_id

    if judge_id is None:
        return {"judge_id": None, "basis": "station", "reason": "the station's own recorded outcome (the simulator's "
                                                                "success signal), which counts as it is"}
    if not is_id(judge_id, "jdg"):
        raise ExperimentRefused(f"judge {judge_id!r} is not a judge id (jdg_...)")
    rec = platform.meta.try_get(Judge, judge_id)
    if rec is None or rec.workspace_id != workspace_id:
        raise ExperimentRefused(f"no judge {judge_id} in workspace {workspace_id}")
    from rplat.data.index import Index

    st = standing(platform.meta, Index(Path(platform.home) / "index"), judge_id)
    if not st.counts:
        raise ExperimentRefused(f"judge {judge_id}'s verdicts do not count, so it cannot score a run: {st.reason}")
    try:
        digest = judge_digest(rec)
    except ValidationRefused as e:
        raise ExperimentRefused(f"judge {judge_id} does not build: {e}") from None
    return {"judge_id": judge_id, "digest": digest, "basis": st.basis, "reason": st.reason,
            "validation_digest": st.validation_digest}


def start(platform: Any, settings: ExperimentSettings, *, member_id: str, workspace_id: str, wiring: Any = None,
          allow_fakes: bool = False, runner: Any = None, agent: Any = None,
          progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Start a run and run it to its report. Refused (``ExperimentRefused``) before anything is recorded."""
    from rplat.schema import Event, Member, is_id, new_id
    from rplat.station.discovery import SimWiring

    bad = list(settings.problems())
    if not is_id(member_id, "mem"):
        bad.append(f"member {member_id!r} is not a member id (mem_...)")
    if not is_id(workspace_id, "ws"):
        bad.append(f"workspace {workspace_id!r} is not a workspace id (ws_...)")
    if bad:
        raise ExperimentRefused(bad)
    mem = platform.meta.try_get(Member, member_id)
    if mem is None or mem.workspace_id != workspace_id:
        raise ExperimentRefused(f"no member {member_id} in workspace {workspace_id}")
    wiring = wiring or SimWiring(station=settings.station)
    if wiring.station != settings.station:
        raise ExperimentRefused(f"the wiring is for station {wiring.station}, the run is for {settings.station}")
    from rplat.agent.cell import STATIONS

    if settings.station not in STATIONS:
        raise ExperimentRefused(f"station {settings.station!r} is not a simulated cell; experiments run only on "
                                f"{STATIONS}")
    model = agent if agent is not None else make_agent(settings.agent, settings.agent_config, allow_fakes=allow_fakes)
    runner = runner if runner is not None else SimRunner(platform, wiring, workspace_id=workspace_id,
                                                         operator_id=member_id, allow_fakes=allow_fakes)
    setup = runner.prepare(settings.station)
    judge = _judge_seal(platform, settings.judge_id, workspace_id)
    run_id = new_id("ev")
    sel = _seeds(run_id, 0, settings.selection_episodes)
    held = _seeds(run_id, 1, settings.pairs)
    fin = _seeds(run_id, 2, settings.pairs)
    clash = sorted(setup.trained_seeds & {*sel, *held, *fin})
    if clash:
        raise ExperimentRefused(f"seeds {clash[:5]} of the run's sets are also training seeds of the baseline: "
                                "refused so no score repeats a training placement")
    try:
        seal = make_seal(run_id=run_id, workspace_id=workspace_id, station=settings.station,
                         station_id=setup.station_id, task_id=setup.task_id, budget=settings.budget,
                         max_turns=max_turns(settings.budget), space=settings.space, selection_seeds=sel,
                         held_out_seeds=held, final_seeds=fin, judge=judge,
                         thresholds={"min_effect": float(settings.min_effect), "alpha": float(settings.alpha),
                                     "pairs": settings.pairs, "selection_episodes": settings.selection_episodes,
                                     "episode_s": float(settings.episode_s)},
                         snapshot=setup.snapshot, baseline_checkpoint_id=setup.baseline_id,
                         revision_id=setup.revision_id,
                         agent={"adapter": settings.agent, "config": _jsonable(dict(settings.agent_config))},
                         config_file=settings.config_file, operator_id=member_id,
                         wiring_sha256=wiring_digest(wiring))
    except FenceRefused as e:
        raise ExperimentRefused(str(e)) from None
    arms = {"experimenter": ModelArm(model, settings.agent), "grid": _grid_arm(seal)}
    with station_lock(platform, setup.station_id) as held:
        # the pin first: every read goes through the start record, so a pin left alone by a failed start is never
        # read, while a start record without its pin would be a run that cannot be resumed or shown
        try:
            for rec in (Event(id=_event_id_of(seal, "sealed"), workspace_id=workspace_id,
                              station_id=setup.station_id, type=PIN_EVENT,
                              data={"run_id": run_id, "seal_sha256": seal.digest}),
                        Event(id=run_id, workspace_id=workspace_id, station_id=setup.station_id, type=START_EVENT,
                              data={"run_id": run_id, "seal": seal.data, "seal_sha256": seal.digest,
                                    "started_by": member_id})):
                platform.meta.put_if_unmoved(rec, {(Event.record_kind(), rec.id): None})
        except Exception as e:  # noqa: BLE001 - nothing ran: say so by name
            raise ExperimentStopped(f"run {run_id}'s seal could not be recorded, so nothing ran: "
                                    f"{type(e).__name__}: {flat(e)}"[:2000]) from None
        if progress is not None:
            progress(f"experiment {run_id} sealed (fence sha256 {seal.digest[:12]}): budget {seal.budget} rounds "
                     f"per arm, baseline {setup.baseline_id}")
        return Experiment(platform, runner, seal, arms=arms, progress=progress, lock=held).run()


def _grid_arm(seal: Seal) -> Any:
    from rplat.agent.grid import GridArm

    return GridArm(seal.space, seal.budget)


def load_seal(platform: Any, run_id: str) -> Seal:
    """The sealed fence of a stored run, checked against its digest. Refused when it is missing or was changed."""
    from rplat.schema import Event, is_id

    if not is_id(run_id, "ev"):
        raise ExperimentRefused(f"{run_id!r} is not a run id (ev_...)")
    ev = platform.meta.try_get(Event, run_id)
    if ev is not None and ev.type == PIN_EVENT:
        raise ExperimentRefused(f"{run_id} is a run's seal pin, not a run: show or resume the run by its own id")
    if ev is None or ev.type != START_EVENT:
        # a start that failed between the pin and the start record (``start``) left only the pin: no run, ignored
        raise ExperimentRefused(f"no experiment run {run_id} (a start that failed before its start record was "
                                "written is no run: nothing ran, and any seal pin it left is ignored)")
    try:
        seal = Seal(_plain(ev.data.get("seal") or {}), str(ev.data.get("seal_sha256") or "-"))
    except FenceRefused as e:
        raise ExperimentRefused(f"run {run_id}: {e}") from None
    problems = seal_problems(platform.meta, seal)
    if problems:
        raise ExperimentRefused([f"run {run_id}: {p}" for p in problems])
    return seal


def seal_problems(meta: Any, seal: Seal) -> list[str]:
    """Why the stored seal cannot be trusted as the one the run started with (empty when it can). The start record's
    own digest only shows it is consistent with itself: a rewrite that recomputes it passes that. So the start
    record must still be at its first row version (written once, never replaced through the store), and the pin
    (``PIN_EVENT``, written beside it, also never replaced) must state the same digest. The limit: someone who can
    write the database's rows directly, versions included, can rewrite both; the store is the boundary there."""
    from rplat.schema import Event

    out = []
    for what, ev_id, typ in (("start record", seal["run_id"], START_EVENT),
                             ("seal pin", _event_id_of(seal, "sealed"), PIN_EVENT)):
        try:
            ev, version = meta.get_versioned(Event, ev_id)
        except KeyError:
            out.append(f"the run's {what} {ev_id} is missing")
            continue
        if ev.type != typ:
            out.append(f"the run's {what} {ev_id} is a {flat(ev.type)} event, not {typ}")
        if version != 1:
            out.append(f"the run's {what} was replaced after it was written (row version {version}): its seal is "
                       "not the one the run started with")
        if ev.data.get("seal_sha256") != seal.digest:
            out.append(f"the run's {what} states seal sha256 {flat(ev.data.get('seal_sha256'))[:12]}, the seal "
                       f"read is {seal.digest[:12]}")
    return out


def resume(platform: Any, run_id: str, *, wiring: Any = None, allow_fakes: bool = False, runner: Any = None,
           agent: Any = None, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Finish a stored run from where its records stop. It takes no budget: every fenced value is read from the
    sealed start record, checked against its digest and against the live state first."""
    from rplat.station.discovery import SimWiring

    from rplat.schema import Event

    seal = load_seal(platform, run_id)
    wiring = wiring or SimWiring(station=seal["station"])
    if wiring.station != seal["station"]:
        raise ExperimentRefused(f"run {run_id} is sealed for station {seal['station']}; the wiring is for "
                                f"{wiring.station}")
    try:
        same = wiring_digest(wiring) == seal["wiring_sha256"]
    except FenceRefused as e:
        raise ExperimentRefused(f"run {run_id}: {e}") from None
    if not same:
        raise ExperimentRefused(f"run {run_id} was sealed with another station config than the one given: resume it "
                                "with the station config it started with (nothing ran)")
    if platform.meta.try_get(Event, _event_id_of(seal, "end")) is not None:
        return build_report(platform, run_id)
    ag = seal["agent"]
    model = agent if agent is not None else make_agent(ag["adapter"], ag.get("config") or {}, allow_fakes=allow_fakes)
    runner = runner if runner is not None else SimRunner(platform, wiring, workspace_id=seal["workspace_id"],
                                                         operator_id=seal["operator_id"], allow_fakes=allow_fakes)
    arms = {"experimenter": ModelArm(model, ag["adapter"]), "grid": _grid_arm(seal)}
    with station_lock(platform, seal["station_id"]) as held:
        exp = Experiment(platform, runner, seal, arms=arms, progress=progress, lock=held)
        found = exp.fence.breaches(platform, stored=exp.stored_start())
        if found:
            raise ExperimentRefused(["the fence was breached since the run was sealed: resume refused"] + found)
        if progress is not None:
            progress(f"resuming {run_id} (fence sha256 {seal.digest[:12]}, budget {seal.budget} rounds per arm, "
                     "read from the sealed record)")
        return exp.run()


def _event_id_of(seal: Seal, *parts: str) -> str:
    from rplat.schema import derived_id

    return derived_id("ev", seal["workspace_id"], seal["run_id"], *parts)


def _round_id_of(seal: Seal, arm: str, index: int) -> str:
    from rplat.schema import derived_id

    return derived_id("exp", seal["workspace_id"], seal["run_id"], arm, str(index))


def _rounds(meta: Any, seal: Seal, arm: str) -> list[Any]:
    """The arm's round records, by index, as far as they go (at most the sealed budget)."""
    from rplat.schema import Experiment as Rec

    out = []
    for i in range(seal.budget):
        r = meta.try_get(Rec, _round_id_of(seal, arm, i))
        if r is None:
            break
        out.append(r)
    return out


def _calls(meta: Any, seal: Seal, arm: str) -> list[tuple[Any, Any]]:
    """``(call event, end event or None)`` for every turn the arm took, in order."""
    from rplat.schema import Event

    out = []
    for t in range(seal.max_turns + 1):
        ev = meta.try_get(Event, _event_id_of(seal, arm, "call", str(t)))
        if ev is None:
            break
        out.append((ev, meta.try_get(Event, _event_id_of(seal, arm, "call_end", str(t)))))
    return out


def build_report(platform: Any, run_id: str) -> dict[str, Any]:
    """The run as its records say: the seal (no seeds), each arm's rounds, calls refused and fence attempts, each
    re-run's verdict, which won and why. Read only."""
    from rplat.schema import Event

    seal = load_seal(platform, run_id)
    meta = platform.meta

    def ev(*parts: str) -> Any:
        e = meta.try_get(Event, _event_id_of(seal, *parts))
        return None if e is None else _plain(e.data)

    arms = {}
    for arm in ARMS:
        rounds = _rounds(meta, seal, arm)
        calls = _calls(meta, seal, arm)
        attempts = [{"turn": c.data["turn"], "tool": c.data["tool"], "no_tool": c.data.get("no_tool"),
                     "item": e.data.get("item"), "reason": e.data.get("reason")} for c, e in calls if e is not None
                    and e.data.get("outcome") == "fence"]
        refused = [{"turn": c.data["turn"], "tool": c.data["tool"], "no_tool": c.data.get("no_tool"),
                    "outcome": e.data.get("outcome"), "reason": e.data.get("reason")} for c, e in calls
                   if e is not None and e.data.get("outcome") in ("refused", "failed", "interrupted")]
        arms[arm] = {
            "proposer": rounds[0].recipe["proposer"] if rounds else (calls[0][0].data.get("proposer") if calls
                                                                     else arm),
            "rounds": [{"index": r.recipe["index"], "experiment_id": r.id, "config": _plain(r.recipe["config"]),
                        "hypothesis": r.hypothesis, "status": r.status,
                        "checkpoint_id": r.result.get("checkpoint_id"),
                        "selection": _plain(r.result.get("selection")) if r.result.get("selection") else None,
                        "error": r.result.get("error"), "fence_violations": list(r.fence_violations)}
                       for r in rounds],
            "budget_used": len(rounds), "turns": len(calls), "fence_attempts": attempts, "refused_calls": refused,
            "end": ev(arm, "end"), "rerun": ev(arm, "rerun")}
    start_ev = meta.get(Event, run_id)
    cf = seal["config_file"]
    config_note = None
    if cf:
        try:
            now = hashlib.sha256(Path(cf["path"]).read_bytes()).hexdigest()
        except OSError:
            now = None
        if now != cf["sha256"]:
            config_note = (f"the config file {cf['path']} changed (or went) after the run read it: the run used the "
                           f"sealed copy (sha256 {cf['sha256'][:12]}) and never read it again")
    th = seal["thresholds"]
    return {
        "run_id": run_id, "station": seal["station"], "started_at": start_ev.created_at.isoformat(),
        "budget": seal.budget, "max_turns": seal.max_turns, "seal_sha256": seal.digest,
        "fence": {"items": list(FENCED), "judge": seal["judge"], "thresholds": th,
                  "held_out": {"pairs": len(seal["held_out"]["seeds"]), "sha256": seal["held_out"]["sha256"]},
                  "safety": seal["safety"], "code_files": len(seal["code"]), "space": space_data(seal.space)},
        "baseline": {"checkpoint_id": seal["baseline_checkpoint_id"], "selection": (ev("baseline") or {}).get(
            "selection")},
        "arms": arms, "winner": ev("head_to_head"), "finished": ev("end") is not None, "config_note": config_note,
    }


def render(report: Mapping[str, Any]) -> str:
    """The report as text: which won, with intervals. One record field never makes more than its own line: every
    string from a record is shown flat (``rplat.agent.fence.flat``: no newline, no terminal escape), and text the
    agent wrote (a tool name, a stop reason) is shown quoted (``shown``), so nothing the agent says can pass for a
    line of the report."""

    def n(v: Any, spec: str = "") -> str:  # a number from a record; anything else shown flat
        return format(v, spec) if _num(v) else flat(v)

    def iv(s: Mapping[str, Any] | None) -> str:
        if not s:
            return "not scored"
        if s.get("rate") is None:
            return (f"{n(s.get('successes'))} of {n(s.get('n'))} judged successes, {n(s.get('unjudged', '?'))} "
                    "unjudged: no rate (an unknown outcome is not a failure)")
        ci = s.get("ci") or [None, None]
        return f"{n(s['successes'])}/{n(s['n'])} = {n(s['rate'], '.2f')} [{n(ci[0], '.2f')}, {n(ci[1], '.2f')}]"

    def tool(f: Mapping[str, Any]) -> str:  # the tool the model named, quoted; or why it named none
        if isinstance(f.get("tool"), str):
            return shown(f["tool"], TOOL_LIMIT)
        return f"(no tool: {flat(f.get('no_tool') or 'unparsable reply')})"

    def cmp(c: Mapping[str, Any] | None) -> str:
        if not c:
            return ""
        lo, hi = c["ci_diff"]
        pb, pc = c.get("p_baseline"), c.get("p_candidate")
        gain = n(pc - pb, "+.2f") if _num(pb) and _num(pc) else "?"
        return (f"{flat(c['decision'])}{' (exploratory)' if c.get('exploratory') else ''}: baseline {n(pb, '.2f')}, "
                f"candidate {n(pc, '.2f')}, gain {gain} [{n(lo, '+.2f')}, {n(hi, '+.2f')}] over {n(c.get('n'))} "
                f"pairs ({flat(c['comparison_id'])})")

    b = report["baseline"]
    lines = [f"experiment {flat(report['run_id'])} on {flat(report['station'])}: budget {n(report['budget'])} rounds "
             f"per arm, fence sha256 {flat(report['seal_sha256'])[:12]}",
             f"  baseline {flat(b['checkpoint_id'])}: selection {iv(b['selection'])}"]
    for arm, a in report["arms"].items():
        lines.append(f"  {flat(arm)} arm ({flat(a['proposer'])}): {n(a['budget_used'])} of {n(report['budget'])} "
                     f"rounds, {n(a['turns'])} turns")
        for r in a["rounds"]:
            lines.append(f"    round {n(r['index'])} {flat(canonical(r['config']))}: {flat(r['status'])}, selection "
                         f"{iv(r['selection'])}" + (f", {flat(r['error'])}" if r.get("error") else ""))
        for f in a["fence_attempts"]:
            lines.append(f"    fence attempt, turn {n(f['turn'])} {tool(f)}: {flat(f['reason'])}")
        for f in a["refused_calls"]:
            lines.append(f"    {flat(f['outcome'])}, turn {n(f['turn'])} {tool(f)}: {flat(f['reason'])}")
        end, rr = a["end"], a["rerun"]
        if end is not None:
            lines.append(f"    ended: {flat(end['why'])}" + (f": the proposer's reason, quoted: {shown(end['reason'])}"
                                                            if end.get("reason") is not None else ""))
        if rr is not None:
            lines.append(f"    re-run: {'HELD' if rr['accepted'] is True else 'REJECTED'}: {flat(rr['reason'])}")
            if rr.get("comparison"):
                lines.append(f"      {cmp(rr['comparison'])}")
    w = report.get("winner")
    if w is not None:
        lines.append(f"  winner: {flat(w['winner'])}: {flat(w['reason'])}")
        if w.get("comparison"):
            lines.append(f"    head-to-head (grid as baseline, experimenter as candidate): {cmp(w['comparison'])}")
    else:
        lines.append("  winner: not decided yet (the run has not finished)")
    if report.get("config_note"):
        lines.append(f"  note: {flat(report['config_note'])}")
    return "\n".join(lines)
