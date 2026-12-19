"""What the fence tests share (fixtures in ``conftest.py``): a sim6 station enrolled on a throwaway platform, a ground truth judge, a member who
starts runs, and a fast runner that trains and scores nothing but stores real records.

``FastRunner`` stands where ``SimRunner`` does. Its rounds score from a table (``rates``: successes out of the
selection set by config), and its comparisons are real A08 plans and comparisons over trials it fills in from
another table (``rerun``: baseline and candidate successes out of the pairs), each trial judged by the run's ground
truth judge, so the Experimenter reads them back and checks them exactly as it would a sim run's. It can be told to
fail or be interrupted at a given call. The station, its snapshot and the judge are real records.
"""

from __future__ import annotations

from typing import Any


from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

SPACE = {"steps": [100, 400, 1600], "lr": [0.001, 0.003]}


class Boom(RuntimeError):
    pass


class FastRunner:
    def __init__(
        self,
        platform: Any,
        *,
        rates: dict | None = None,
        rerun: dict | None = None,
        base_selection: int = 2,
        fail: dict | None = None,
    ):
        self.platform = platform
        self.rates = rates or {}  # config_key -> successes on the selection set (default 0)
        self.rerun = rerun or {}  # config_key -> (baseline successes, candidate successes) out of the pairs
        self.base_selection = base_selection
        self.fail = fail or {}  # ("train" | "score" | "compare", n-th call) -> exception to raise
        self.rerun.setdefault("head", (0, 0))  # grid's checkpoint, experimenter's checkpoint successes
        self.calls = {"train": 0, "score": 0, "compare": 0}
        self.trained: dict[str, dict] = {}  # checkpoint id -> config
        self.baseline_id = None
        self.compared: list[tuple] = []

    def _maybe_fail(self, what: str) -> None:
        n = self.calls[what]
        self.calls[what] += 1
        e = self.fail.get((what, n))
        if e is not None:
            raise e

    def prepare(self, station: str):
        from rplat.agent.cell import ensure_enrolled
        from rplat.agent.experimenter import Setup
        from rplat.schema import new_id
        from rplat.station.discovery import SimWiring
        from rplat.station.loop import ensure_task

        st, snap, *_ = ensure_enrolled(self.platform, SimWiring(), WS, True)
        task = ensure_task(self.platform.meta, WS)
        self.baseline_id = self.baseline_id or new_id("ck")
        return Setup(st.id, task.id, self.baseline_id, new_id("ds"), snap, frozenset())

    def train(self, config, *, seed, key, revision_id):
        from rplat.agent.fence import config_key
        from rplat.schema import new_id

        self._maybe_fail("train")
        ck = new_id("ck")
        self.trained[ck] = {"config": config_key(config), "seed": seed, "key": key}
        return {"checkpoint_id": ck, "training_job_id": new_id("job")}

    def score(self, checkpoint_id, seeds, *, judge_id, episode_s):
        self._maybe_fail("score")
        n = len(seeds)
        k = (
            self.base_selection
            if checkpoint_id == self.baseline_id
            else self.rates.get(self.trained[checkpoint_id]["config"], 0)
        )
        return {"successes": min(k, n), "n": n, "unjudged_seeds": [], "episode_ids": []}

    def compare(self, baseline_id, candidate_id, seeds, *, judge_id, min_effect, alpha, episode_s):
        from rplat.eval.compare import compare, save_comparison
        from rplat.eval.plan import build_plan, freeze
        from rplat.schema import InitialCondition, Station, Task, Trial

        self._maybe_fail("compare")
        meta = self.platform.meta
        st = next(s for s in meta.find(Station, name="sim6") if s.workspace_id == WS)
        task = next(t for t in meta.find(Task) if t.workspace_id == WS)
        cfg = self.trained.get(candidate_id, {}).get("config")
        kb, kc = self.rerun.get(cfg, (0, 0)) if baseline_id == self.baseline_id else self.rerun.get("head", (0, 0))
        self.compared.append((baseline_id, candidate_id, list(seeds), min_effect, alpha))
        plan = freeze(
            meta,
            build_plan(
                workspace_id=WS,
                task_id=task.id,
                task_version=task.version,
                station_id=st.id,
                initial_conditions=[InitialCondition(seed=s) for s in seeds],
                checkpoint_ids=[baseline_id, candidate_id],
                judge_id=judge_id,
                min_effect=min_effect,
                alpha=alpha,
            ),
        )
        trials = []
        for spec in plan.trials:
            ok = spec.pair < (kb if spec.checkpoint_id == baseline_id else kc)
            trials.append(
                meta.put(
                    Trial(
                        workspace_id=WS,
                        plan_id=plan.id,
                        index=spec.index,
                        checkpoint_id=spec.checkpoint_id,
                        station_id=st.id,
                        initial_condition=spec.initial_condition,
                        success=ok,
                        judge_id=judge_id,
                    )
                )
            )
        return save_comparison(
            meta, compare(plan, trials, baseline_id, candidate_id, meta=meta, index=_index(self.platform))
        ).id


def _index(platform):
    from rplat.data.index import Index

    return Index(platform.home / "index")


def settings(**over):
    from rplat.agent.experimenter import ExperimentSettings

    d = {"budget": 2, "space": SPACE, "selection_episodes": 4, "pairs": 30, "episode_s": 2.0}
    d.update(over)
    return ExperimentSettings(**d)


def start_run(platform, member, judge, *, runner=None, replies=None, model=None, progress=None, **over):
    """A run with the fast runner and the fake model (scripted ``replies`` first)."""
    from rplat.agent.experimenter import FakeExperimenterModel, start

    runner = runner or FastRunner(platform)
    model = model or FakeExperimenterModel(replies=replies)
    return (
        start(
            platform,
            settings(judge_id=judge, **over),
            member_id=member,
            workspace_id=WS,
            allow_fakes=True,
            runner=runner,
            agent=model,
            progress=progress,
        ),
        runner,
        model,
    )


def events(platform, type: str, run_id: str | None = None) -> list:
    from rplat.schema import Event

    out = [e for e in platform.meta.find(Event, type=type) if run_id is None or e.data.get("run_id") == run_id]
    return sorted(out, key=lambda e: (e.data.get("arm", ""), e.data.get("turn", -1), e.created_at))


def call(tool: str, **args) -> str:
    import json

    return json.dumps({"tool": tool, "args": args})


def round_call(config: dict, hypothesis: str = "try it") -> str:
    return call("run_round_v1", config=config, hypothesis=hypothesis)
