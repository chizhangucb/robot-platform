"""Lesson: selection data, threshold-fitting data and scoring data are separate sessions (PLAN.md section 6, Eval).

A judge validated on a session must never score trials from that same session, whichever comes first."""

import pytest
from _helpers.judge_kit import record_verdicts, write_session

from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import InitialCondition, Judge, Trial, new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return Platform()


def _scored(plat, judge_id, eps):
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(len(eps) // 2)],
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
                success=True,
                judge_id=judge_id,
                episode_id=eps[s.index],
            )
        )
        for s in plan.trials
    ]
    record_verdicts(plat, Index(plat.home / "index"), judge_id, trials)  # the judge's verdicts, in the index
    return plan, trials, a, b


def test_scoring_in_a_validation_session_is_refused(plat):
    idx = Index(plat.home / "index")
    sid, eps = write_session(plat, ["success", "failure"] * 25)
    rec = plat.meta.put(Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule"))
    report = jv.validate(
        rec, "sim_truth", jv.evidence_from_index(idx, [sid], WS), session_digests={sid: idx.session(sid).raw_sha256}
    )
    jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    plan, trials, a, b = _scored(plat, rec.id, eps[:4])
    with pytest.raises(ResultError, match="separate sessions"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_validating_in_a_scored_session_is_found_first(plat):
    idx = Index(plat.home / "index")
    sid, eps = write_session(plat, ["success", "failure"] * 25)
    rec = plat.meta.put(Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule"))
    _scored(plat, rec.id, eps[:4])
    assert sid in jv.sessions_scored_by(plat.meta, idx, rec.id)
    report = jv.validate(
        rec, "sim_truth", jv.evidence_from_index(idx, [sid], WS), session_digests={sid: idx.session(sid).raw_sha256}
    )
    with pytest.raises(jv.ValidationRefused, match="separate sessions"):  # the library refuses it, not only the CLI
        jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    assert plat.meta.get(Judge, rec.id).validated is False
