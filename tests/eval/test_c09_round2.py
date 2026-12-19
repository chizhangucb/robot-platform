"""C09 review round 2: a judge's verdicts count only after validation, on every path. Who scored a trial is read
from the record of its outcome, never from what the trial says; separation holds per judge (adapter and config), not per record id; the
advisor and the screens check standing too.

Each test here fails on 187572f."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _helpers.judge_kit import plan_session, record_verdicts, write_session

from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare, save_comparison
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import InitialCondition, Judge, Trial, new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

MIXED = ["success", "failure"] * 25


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return Platform()


@pytest.fixture
def idx(plat):
    return Index(plat.home / "index")


def judge_rec(plat, adapter="rule", kind="rule", config=None, ws=WS):
    return plat.meta.put(Judge(workspace_id=ws, name=adapter, kind=kind, adapter=adapter, config=config or {}))


def validate_on(plat, idx, rec, sids):
    items = jv.evidence_from_index(idx, sids, WS, meta=plat.meta)
    report = jv.validate(
        plat.meta.get(Judge, rec.id), "sim_truth", items, session_digests={s: idx.session(s).raw_sha256 for s in sids}
    )
    saved, _, problem = jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    assert problem == "" and report.passed
    return saved


def plan_on(plat, eps, *, plan_judge=None, trial_judge=None, success=None):
    """A stored plan and one stored trial per spec on ``eps``; ``success(spec)`` (default: the candidate wins)."""
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(len(eps) // 2)],
            checkpoint_ids=[a, b],
            judge_id=plan_judge,
        )
    )
    ok = success or (lambda s: s.contender == b)
    trials = [
        plat.meta.put(
            Trial(
                workspace_id=WS,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=ok(s),
                judge_id=trial_judge,
                episode_id=eps[s.index],
            )
        )
        for s in plan.trials
    ]
    return plan, trials, a, b


def judge_scored(plat, idx, rec, kinds=MIXED, *, record=True):
    """A session, the rule judge's own calls on it (recorded as its verdicts), and bare trials carrying them."""
    sid, eps = write_session(plat, kinds)
    calls = {
        it.episode_id: jv.adapter_for(rec).judge(it.evidence).outcome for it in jv.evidence_from_index(idx, [sid], WS)
    }
    if record:
        for ep in eps:
            jv.record_verdict(plat.meta, idx, rec, ep, calls[ep])
    plan, trials, a, b = plan_on(plat, eps, success=lambda s: calls[eps[s.index]] == "success")
    return sid, eps, calls, plan, trials, a, b


# ---------------------------------------------------------------- 1. a trial's judge comes from its outcome's record


def test_the_codex_probe_bare_trials_on_an_unvalidated_judges_indexed_outcomes_are_refused(plat, idx):
    """Codex probe: an unvalidated rule judge's outcomes indexed with its judge_id; trials carrying them with no
    judge_id counted 25 pairs."""
    rec = judge_rec(plat)
    sid, eps = write_session(plat, MIXED)
    calls = {
        it.episode_id: jv.adapter_for(rec).judge(it.evidence).outcome for it in jv.evidence_from_index(idx, [sid], WS)
    }
    for ep in eps:
        idx.set_outcome(ep, calls[ep], judge_id=rec.id)
    plan, trials, a, b = plan_on(plat, eps, success=lambda s: calls[eps[s.index]] == "success")
    with pytest.raises(ResultError, match=f"names judge {rec.id}"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_recorded_verdict_needs_its_judges_standing_whatever_the_trial_says(plat, idx):
    rec = judge_rec(plat)
    _, _, _, plan, trials, a, b = judge_scored(plat, idx, rec)
    with pytest.raises(ResultError, match=f"judge {rec.id} does not count: .*not validated"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)  # the trials name no judge
    validate_on(plat, idx, rec, [write_session(plat, MIXED)[0]])
    r = compare(plan, trials, a, b, meta=plat.meta, index=idx)  # validated apart: now its verdicts count
    assert r.pairs.n == 25 and [s.judge_id for s in r.judges] == [rec.id]
    assert r.judging[0].startswith(f"judge {rec.id}: validated")


def test_a_trial_naming_another_judge_than_its_outcomes_record_is_refused(plat, idx):
    """The judge's identity may not change: claiming a reference, or another validated judge, for an unvalidated
    judge's verdicts."""
    rec = judge_rec(plat)
    ref = judge_rec(plat, "sim_truth", "ground_truth")
    _, _, _, plan, trials, a, b = judge_scored(plat, idx, rec)
    as_ref = [t.model_copy(update={"judge_id": ref.id}) for t in trials]
    with pytest.raises(ResultError, match=f"names judge {ref.id}, but episode .* was recorded by judge {rec.id}"):
        compare(plan, as_ref, a, b, meta=plat.meta, index=idx)
    eps = [t.episode_id for t in trials]
    ref_plan, on_ref_plan, a2, b2 = plan_on(
        plat, eps, plan_judge=ref.id, trial_judge=ref.id, success=lambda s: trials[s.index].success
    )
    with pytest.raises(ResultError, match=f"recorded by judge {rec.id}"):
        compare(ref_plan, on_ref_plan, a2, b2, meta=plat.meta, index=idx)


def test_an_unnamed_label_written_over_a_judges_verdict_is_refused(plat, idx):
    """Hiding the judge by writing its outcome again with no judge id."""
    rec = judge_rec(plat)
    _, eps, calls, plan, trials, a, b = judge_scored(plat, idx, rec)
    idx.set_outcome(eps[0], calls[eps[0]])  # the same outcome, now naming nobody
    with pytest.raises(ResultError, match=f"trial 0: .*names no judge, and judge\\(s\\) {rec.id} were named"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_verdict_made_before_its_judge_changed_is_another_judge_configs(plat, idx):
    """A judge scores, its config is changed and it is validated in the new config: the old verdicts were made by
    another judge config and never count under the new validation."""
    rec = judge_rec(plat, "value", "model")
    _, eps = write_session(plat, ["success", "failure"] * 4)
    plan, trials, a, b = plan_on(plat, eps)
    record_verdicts(plat, idx, rec.id, trials)
    plat.meta.update(Judge, rec.id, config={"bias": 2.1})
    validate_on(plat, idx, plat.meta.get(Judge, rec.id), [write_session(plat, MIXED)[0]])
    assert jv.standing(plat.meta, idx, rec.id).counts
    with pytest.raises(ResultError, match=f"judge {rec.id} does not count for it: its config"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_trial_must_carry_the_outcome_its_record_holds(plat, idx):
    _, eps = write_session(plat, ["success"] * 8)
    plan, trials, a, b = plan_on(plat, eps)  # half the trials say failure
    with pytest.raises(
        ResultError, match="says failure, but episode .* recorded outcome is success \\(the simulator's own record\\)"
    ):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_bare_trial_with_no_episode_has_no_record_and_is_refused(plat, idx):
    plan, trials, a, b = plan_on(plat, [new_id("ep")] * 8)
    bare = [t.model_copy(update={"episode_id": None}) for t in trials]
    with pytest.raises(ResultError, match="trial 0 names no judge and no episode"):
        compare(plan, bare, a, b, meta=plat.meta, index=idx)


def test_a_persons_label_counts_only_through_a_person_judge(plat, idx):
    _, eps = write_session(plat, ["positions_only"] * 8)  # the file records no outcome
    for ep in eps:
        idx.set_outcome(ep, "success", member_id=new_id("mem"))
    plan, trials, a, b = plan_on(plat, eps, success=lambda s: True)
    with pytest.raises(ResultError, match="is person .*'s label, and the trial names no judge"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)
    human = judge_rec(plat, "human", "person")
    r = compare(plan, [t.model_copy(update={"judge_id": human.id}) for t in trials], a, b, meta=plat.meta, index=idx)
    assert r.pairs.n == 4


def test_the_simulators_own_label_counts_and_an_unbacked_one_does_not(plat, idx):
    plan, trials, a, b = plan_on(plat, [new_id("ep")] * 8)
    _, eps = plan_session(plat, plan, lambda s: trials[s.index].success)
    on = [t.model_copy(update={"episode_id": eps[t.index]}) for t in trials]
    for t in on:  # the station writes its own outcome as an unnamed label after indexing (rplat run)
        idx.set_outcome(t.episode_id, "success" if t.success else "failure")
    assert compare(plan, on, a, b, meta=plat.meta, index=idx).pairs.n == 4
    idx.set_outcome(on[0].episode_id, "failure" if on[0].success else "success")  # contradicts the file
    with pytest.raises(ResultError, match="names no judge and no person, and its file recorded"):
        compare(plan, on, a, b, meta=plat.meta, index=idx)


def test_an_episode_of_another_workspace_is_refused(plat, idx):
    _, eps = write_session(plat, ["success"] * 8, workspace_id="ws_00000000000000zz")
    plan, trials, a, b = plan_on(plat, [new_id("ep")] * 8, success=lambda s: True)
    trials = [t.model_copy(update={"episode_id": eps[t.index]}) for t in trials]  # the store refuses it; compare too
    with pytest.raises(ResultError, match="is in workspace ws_00000000000000zz"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


# ---------------------------------------------------------------- 2. separation holds per judge, not per record


def test_the_codex_probe_a_judge_recreated_with_the_same_config_keeps_the_old_ones_sessions(plat, idx):
    """Codex probe: validate A on V, create B identical, validate B on T, score V with B: counted 25 pairs."""
    a_rec = judge_rec(plat)
    v, veps = write_session(plat, MIXED)
    t, _ = write_session(plat, MIXED)
    validate_on(plat, idx, a_rec, [v])
    b_rec = judge_rec(plat)
    b_rec = plat.meta.put(b_rec.model_copy(update={"name": "renamed"}))
    validate_on(plat, idx, b_rec, [t])
    assert jv.same_judge(plat.meta, b_rec) == {a_rec.id, b_rec.id}
    assert jv.validation_sessions(plat.meta, b_rec) == {v, t}
    plan, trials, a, b = plan_on(plat, veps[:8], plan_judge=b_rec.id, trial_judge=b_rec.id)
    record_verdicts(plat, idx, b_rec.id, trials)
    with pytest.raises(ResultError, match=f"session {v} validated judge {a_rec.id}, the same judge as {b_rec.id}"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_judge_may_not_validate_on_a_session_its_same_judge_scored(plat, idx):
    a_rec = judge_rec(plat)
    s, eps = write_session(plat, MIXED)
    plan, trials, a, b = plan_on(plat, eps[:8], plan_judge=a_rec.id, trial_judge=a_rec.id)
    record_verdicts(plat, idx, a_rec.id, trials)
    b_rec = judge_rec(plat)
    with pytest.raises(jv.ValidationRefused, match=f"judge {a_rec.id} scored \\(judge {a_rec.id}, the same judge"):
        validate_on(plat, idx, b_rec, [s])


def test_a_judge_whose_config_was_once_the_same_is_the_same_judge(plat, idx):
    """A validated on V with config c, then changed to c2; B made with c inherits V."""
    a_rec = judge_rec(plat, "value", "model")
    v, _ = write_session(plat, MIXED)
    validate_on(plat, idx, a_rec, [v])
    plat.meta.update(Judge, a_rec.id, config={"bias": 0.5})
    b_rec = judge_rec(plat, "value", "model")
    assert a_rec.id in jv.same_judge(plat.meta, b_rec) and v in jv.validation_sessions(plat.meta, b_rec)


def test_a_tampered_report_still_adds_its_sessions(plat, idx):
    rec = judge_rec(plat)
    v, _ = write_session(plat, MIXED)
    saved = validate_on(plat, idx, rec, [v])
    plat.meta.update(
        Judge, rec.id, validation_evidence=saved.validation_evidence.replace('"passed":true', '"passed":false')
    )
    from rplat.schema import Event

    for ev in plat.meta.find(Event, type=jv.EVENT):
        plat.meta.update(Event, ev.id, data={"judge_id": rec.id, "session_ids": []})
    assert v in jv.validation_sessions(plat.meta, judge_rec(plat))


# ---------------------------------------------------------------- 3. the advisor checks the comparison's own plan


def _saved_validated(plat, idx):
    rec = judge_rec(plat, "value", "model")
    validate_on(plat, idx, rec, [write_session(plat, MIXED)[0]])
    _, eps = write_session(plat, ["success", "failure"] * 4)
    plan, trials, a, b = plan_on(plat, eps, plan_judge=rec.id, trial_judge=rec.id)
    record_verdicts(plat, idx, rec.id, trials)
    c = save_comparison(plat.meta, compare(plan, trials, a, b, meta=plat.meta, index=idx))
    return rec, plan, trials, c


def test_advise_with_no_plan_reads_the_comparisons_own_and_checks_its_judges(plat, idx):
    """Codex probe: advise(c, meta=, index=) skipped the standing check when the optional plan was omitted: a
    revoked judge's comparison got `continue`."""
    from rplat.improve.advisor import AdviceRefused, advise

    rec, _, _, c = _saved_validated(plat, idx)
    assert advise(c, rung_of_candidate=1, meta=plat.meta, index=idx).verdict == "continue"
    plat.meta.update(Judge, rec.id, config={"bias": 3.0})
    with pytest.raises(AdviceRefused, match=f"judge {rec.id} does not count"):
        advise(c, rung_of_candidate=1, meta=plat.meta, index=idx)
    with pytest.raises(AdviceRefused, match="no store to read its own"):
        advise(c, rung_of_candidate=1)


def test_validate_comparison_with_no_trials_reads_the_stored_ones(plat, idx):
    """A plan naming no judge, trials scored by an unvalidated judge: checking the plan's judge alone passed."""
    from rplat.eval.compare import validate_comparison

    rec = judge_rec(plat)
    _, _, _, plan, trials, a, b = judge_scored(plat, idx, rec)
    c = compare(
        plan, [t.model_copy(update={"success": None}) for t in trials], a, b, meta=plat.meta, index=idx
    ).comparison
    with pytest.raises(ResultError, match=f"judge {rec.id} does not count"):
        validate_comparison(c, plan, meta=plat.meta, index=idx)


# ---------------------------------------------------------------- 4. the screens show standing next to a decision


def _request(plat):
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(platform=plat)))


def test_the_comparison_screens_show_standing_and_lost_standing_with_the_reason(plat, idx):
    from rplat.api.routes.comparisons import comparison_list, comparison_view

    rec, _, _, c = _saved_validated(plat, idx)
    who = SimpleNamespace(workspace_id=WS)
    got = comparison_view(_request(plat), who, c.id)
    assert got["decision"] == c.decision and got["standing"]["counts"] is True
    assert f"judge {rec.id}: validated" in got["standing"]["reason"]
    plat.meta.update(Judge, rec.id, config={"bias": 3.0})
    got = comparison_view(_request(plat), who, c.id)
    assert got["standing"]["counts"] is False and f"judge {rec.id} does not count" in got["standing"]["reason"]
    row = next(x for x in comparison_list(_request(plat), who) if x["id"] == c.id)
    assert row["standing"] == got["standing"]


def test_promoting_on_a_comparison_that_lost_standing_is_refused(plat, idx):
    from rplat.improve.promote import PromotionRefused, promote

    rec, _, _, c = _saved_validated(plat, idx)
    plat.meta.update(Judge, rec.id, config={"bias": 3.0})
    with pytest.raises(PromotionRefused, match=f"does not count now: .*judge {rec.id} does not count"):
        promote(plat, c.candidate_id, member_id=new_id("mem"), workspace_id=WS, comparison_id=c.id)
