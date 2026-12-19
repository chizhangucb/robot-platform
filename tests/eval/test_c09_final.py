"""C09 final fix: `rplat accept` reads who recorded a promotion's trials from the platform's index.

C09 round 2 made a comparison over trials that name episodes refuse without an index; acceptance's "confirmed" check
called ``rests_on_every_pair`` without one, so every promotion confirmed on linked trials (B15's sim7 stage test)
failed sign-off. Fails on cdb31b8."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from _helpers.judge_kit import plan_session

from rplat.data.index import Index
from rplat.eval import acceptance as acc
from rplat.eval.compare import compare, save_comparison
from rplat.eval.plan import build_plan
from rplat.eval.regression import RegressionSuite
from rplat.platform import Platform
from rplat.schema import Checkpoint, DeviceBinding, InitialCondition, Promotion, Station, StationSnapshot, Trial, new_id
from rplat.schema.examples import example_execution_settings
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return Platform()


def _promoted_on_linked_trials(plat):
    """A station whose default was promoted on a stored comparison over trials that name episodes, their outcomes
    the simulator's own as the index records them (what a sim run gives)."""
    from rplat.improve.promote import promotion_id

    meta, es, task = plat.meta, example_execution_settings(), new_id("task")
    base = meta.put(Checkpoint(workspace_id=WS, task_id=task, policy_adapter="bc_mlp", execution=es))
    ck = meta.put(Checkpoint(workspace_id=WS, task_id=task, policy_adapter="bc_mlp", execution=es, parent_id=base.id))
    st = meta.put(Station(workspace_id=WS, name="sim6"))
    shot = meta.put(
        StationSnapshot(
            workspace_id=WS,
            station_id=st.id,
            version=1,
            devices=[DeviceBinding(role="cam", kind="camera", adapter="sim", serial="1")],
        )
    )
    meta.update(Station, st.id, current_snapshot_id=shot.id, live_checkpoint_id=ck.id)
    plan = meta.put(
        build_plan(
            workspace_id=WS,
            task_id=task,
            task_version=1,
            station_id=st.id,
            initial_conditions=[InitialCondition(seed=i) for i in range(20)],
            checkpoint_ids=[base.id, ck.id],
            sequential=False,
            min_effect=0.6,
        )
    )
    _, eps = plan_session(plat, plan, lambda s: s.contender == ck.id)
    trials = [
        meta.put(
            Trial(
                workspace_id=WS,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=s.contender == ck.id,
                episode_id=eps[s.index],
            )
        )
        for s in plan.trials
    ]
    c = save_comparison(meta, compare(plan, trials, base.id, ck.id, meta=meta, index=Index(plat.home / "index")))
    assert c.decision == "candidate_better" and not c.exploratory
    meta.put(
        Promotion(
            id=promotion_id(WS, st.id, 0),
            workspace_id=WS,
            station_id=st.id,
            checkpoint_id=base.id,
            approved_by=new_id("mem"),
            action="promote",
        )
    )
    meta.put(
        Promotion(
            id=promotion_id(WS, st.id, 1),
            workspace_id=WS,
            station_id=st.id,
            checkpoint_id=ck.id,
            previous_checkpoint_id=base.id,
            comparison_id=c.id,
            approved_by=new_id("mem"),
            action="promote",
        )
    )
    return SimpleNamespace(ck=ck, st=meta.get(Station, st.id), shot=shot, c=c)


def test_accept_confirms_a_promotion_on_linked_trials_through_the_real_check(plat, monkeypatch):
    """CI rest-2 on PR 122: B15's sim7 stage test failed `confirmed` with "no index was given". The comparison check
    (``rests_on_every_pair``) runs for real here; only the steps after it that need a station are stood in for."""
    from rplat.eval import regression as rg

    w = _promoted_on_linked_trials(plat)
    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(acc, "twin_section", lambda *a, **k: (None, []))
    suite = RegressionSuite(cases=1, min_success=0.05)
    result = rg.RegressionResult(
        new_id("ev"),
        new_id("tp"),
        w.ck.id,
        w.st.id,
        w.shot.id,
        suite,
        rg.Verdict(1, 1, 1, 1.0, 0.8, 1.0, 0.95, "pass", ()),
        [],
    )
    monkeypatch.setattr("rplat.eval.regression.run_suite", lambda *a, **k: result)
    monkeypatch.setattr("rplat.eval.regression.check_recorded", lambda *a: result)
    rep = acc.build_report(
        plat, station="sim6", workspace_id=WS, wiring=SimpleNamespace(role="follower"), suite=suite, allow_fakes=True
    )
    confirmed = next(c for c in rep.checks if c.name == "confirmed")
    assert confirmed.ok, confirmed.detail
    assert confirmed.detail.startswith(f"{w.c.id}: candidate_better")


def test_with_no_index_the_same_promotion_is_refused_by_name(plat):
    """The check still fails closed: the same comparison read with no index is refused, naming why."""
    from rplat.improve.round import rests_on_every_pair

    w = _promoted_on_linked_trials(plat)
    assert "no index was given" in (rests_on_every_pair(plat.meta, w.c, None) or "")
    assert rests_on_every_pair(plat.meta, w.c, Index(Path(plat.home) / "index")) is None
