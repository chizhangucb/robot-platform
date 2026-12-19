"""C09 judge validation: a judge counts only once it agrees with a reference on sessions apart from scoring."""

from __future__ import annotations

import pytest
from _helpers.judge_kit import plan_session, record_verdicts, write_session

from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import Event, InitialCondition, Judge, Trial, new_id
from rplat.slots import Evidence, Judge as JudgeSlot, Verdict
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS
from rplat.store.integrity import StaleVersion

MIXED = ["success", "failure"] * 25  # 50 episodes, both outcomes


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return Platform()


@pytest.fixture
def idx(plat):
    return Index(plat.home / "index")


def judge_rec(plat, adapter="rule", kind="rule", config=None):
    return plat.meta.put(Judge(workspace_id=WS, name=adapter, kind=kind, adapter=adapter, config=config or {}))


def run(plat, idx, rec, sids, reference="sim_truth", **kw):
    items = jv.evidence_from_index(idx, sids, WS, meta=plat.meta)
    digests = {s: idx.session(s).raw_sha256 for s in sids}
    report = jv.validate(rec, reference, items, session_digests=digests, **kw)
    saved, _, problem = jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    assert problem == ""
    return report, saved


def scored(plat, idx, judge_id, n_pairs=4, ep_ids=()):
    """A frozen two-contender plan judged by ``judge_id`` and one judged trial per spec; trials take episode ids
    from ``ep_ids`` in order when given."""
    a, b = new_id("ck"), new_id("ck")
    ics = [InitialCondition(seed=i) for i in range(n_pairs)]
    plan = build_plan(
        workspace_id=WS,
        task_id=new_id("task"),
        task_version=1,
        station_id=new_id("sta"),
        initial_conditions=ics,
        checkpoint_ids=[a, b],
        judge_id=judge_id,
    )
    plat.meta.put(plan)
    eps = list(ep_ids)
    trials = []
    for s in plan.trials:
        t = Trial(
            workspace_id=WS,
            plan_id=plan.id,
            index=s.index,
            checkpoint_id=s.checkpoint_id,
            station_id=s.station_id,
            initial_condition=s.initial_condition,
            success=(s.contender == b),
            judge_id=judge_id,
            episode_id=eps[s.index] if s.index < len(eps) else None,
        )
        trials.append(plat.meta.put(t))
    record_verdicts(plat, idx, judge_id, trials)  # the judge's verdicts, recorded in the index (C09 round 2)
    return plan, trials, a, b


# ---------------------------------------------------------------- measuring


def test_rule_judge_validates_against_sim_truth(plat, idx):
    sid, _ = write_session(plat, MIXED)
    report, saved = run(plat, idx, judge_rec(plat), [sid])
    assert report.passed and report.n_scored == 50 and report.n_agree == 50
    assert report.interval[0] >= 0.9 and report.session_ids == (sid,)
    assert saved.validated is True
    stored = jv.parse_evidence(saved.validation_evidence)
    assert {k: v for k, v in stored.items() if k not in ("digest", "earlier_session_ids")} == jv._plain(
        report.to_dict()
    )


def test_a_judge_that_cannot_call_counts_as_a_disagreement(plat, idx):
    sid, _ = write_session(plat, MIXED + ["positions_only"] * 10)
    report, saved = run(plat, idx, judge_rec(plat), [sid])
    assert report.n_judge_unknown == 10 and report.n_agree == 50 and report.n_scored == 60
    assert not report.passed and saved.validated is False
    assert any("on success episodes it agrees 25 of 35" in r for r in report.reasons)


def test_episodes_the_reference_cannot_call_are_left_out_and_counted(plat, idx):
    sid, _ = write_session(plat, MIXED + ["none"] * 3)
    report, _ = run(plat, idx, judge_rec(plat), [sid])
    assert report.n_reference_unknown == 3 and report.n_scored == 50 and report.passed


def test_one_outcome_never_validates(plat, idx):
    sid, _ = write_session(plat, ["success"] * 60)
    report, saved = run(plat, idx, judge_rec(plat), [sid])
    assert not report.passed and not saved.validated
    assert any("saw no failure" in r for r in report.reasons)


def test_a_small_set_is_not_enough_even_when_all_agree(plat, idx):
    sid, _ = write_session(plat, ["success", "failure"] * 5)
    report, _ = run(plat, idx, judge_rec(plat), [sid])
    assert report.n_agree == 10 and not report.passed  # Wilson lower end of 10 of 10 is 0.72
    assert any("lower end" in r for r in report.reasons)


class Peeker(JudgeSlot):
    """Says whatever the person said, if it can see the label: it must never see it."""

    KIND = "model"

    def example_evidence(self):
        return []

    def judge(self, evidence: Evidence) -> Verdict:
        lab = evidence.facts.get("human_label") or evidence.facts.get("outcome")
        return Verdict(lab, "peeked") if lab in ("success", "failure") else Verdict("unknown", "cannot see")


def test_the_judge_never_sees_the_references_own_facts():
    items = [
        jv.Item(
            f"ep_{i:016d}",
            "ses_0000000000000000",
            Evidence(f"ep_{i:016d}", "t", {"human_label": lab, "labeler": "mem_1", "outcome": lab}),
        )
        for i, lab in enumerate(["success", "failure"] * 30)
    ]
    from rplat.adapters.judge.human import HumanJudge

    got = jv.measure(Peeker(), HumanJudge(), items)
    assert got["n_agree"] == 0 and got["n_judge_unknown"] == 60 and not got["passed"]


def test_a_judge_that_raises_is_a_named_disagreement():
    class Boom(Peeker):
        def judge(self, evidence):
            raise RuntimeError("model crashed")

    from rplat.adapters.judge.human import HumanJudge

    items = [
        jv.Item(
            "ep_0000000000000000",
            "ses_0000000000000000",
            Evidence("ep_0000000000000000", "t", {"human_label": "success", "labeler": "mem_1"}),
        )
    ]
    got = jv.measure(Boom(), HumanJudge(), items)
    assert got["disagreements"][0]["judge"] == "error RuntimeError" and not got["passed"]


@pytest.mark.parametrize("bad", [0, 1, 1.5, -0.1, True, "0.9", float("nan")])
def test_bad_thresholds_are_refused(bad):
    with pytest.raises(jv.ValidationRefused):
        jv.measure(Peeker(), Peeker(), [], min_agreement=bad)
    with pytest.raises(jv.ValidationRefused):
        jv.measure(Peeker(), Peeker(), [], level=bad)


def test_human_labels_from_the_index_are_the_default_reference(plat, idx):
    sid, ids = write_session(plat, ["success", "failure"] * 30)
    for n, e in enumerate(ids):
        idx.add_label(e, "outcome", "success" if n % 2 == 0 else "failure", member_id="mem_000000000000000p")
    report, saved = run(plat, idx, judge_rec(plat, "value", "model"), [sid], reference="human")
    assert report.reference_kind == "person" and report.n_scored == 60 and report.passed and saved.validated


def test_a_systems_outcome_label_is_not_a_human_label(plat, idx):
    sid, ids = write_session(plat, ["success", "failure"] * 30)
    for e in ids:
        idx.add_label(e, "outcome", "success")  # no member: the station's own call
    report, _ = run(plat, idx, judge_rec(plat), [sid], reference="human")
    assert report.n_scored == 0 and not report.passed


def test_the_reference_must_be_a_reference_and_not_the_judge(plat, idx):
    sid, _ = write_session(plat, MIXED)
    items = jv.evidence_from_index(idx, [sid], WS)
    d = {sid: idx.session(sid).raw_sha256}
    with pytest.raises(jv.ValidationRefused, match="a reference is"):
        jv.validate(judge_rec(plat, "value", "model"), "rule", items, session_digests=d)
    with pytest.raises(jv.ValidationRefused, match="reference itself"):
        jv.validate(judge_rec(plat, "sim_truth", "ground_truth"), "sim_truth", items, session_digests=d)


def test_a_record_whose_kind_is_not_its_adapters_is_refused(plat, idx):
    sid, _ = write_session(plat, MIXED)
    items = jv.evidence_from_index(idx, [sid], WS)
    with pytest.raises(jv.ValidationRefused, match="says kind"):
        jv.validate(
            judge_rec(plat, "rule", "ground_truth"),
            "sim_truth",
            items,
            session_digests={sid: idx.session(sid).raw_sha256},
        )


def test_sessions_are_refused_when_unknown_or_in_another_workspace(plat, idx):
    with pytest.raises(jv.ValidationRefused, match="no session"):
        jv.evidence_from_index(idx, ["ses_0000000000000000"], WS)
    sid, _ = write_session(plat, MIXED, workspace_id="ws_00000000000000zz")
    with pytest.raises(jv.ValidationRefused, match="workspace"):
        jv.evidence_from_index(idx, [sid], WS)
    with pytest.raises(jv.ValidationRefused, match="at least one session"):
        jv.evidence_from_index(idx, [], WS)
    empty, _ = write_session(plat, [])
    with pytest.raises(jv.ValidationRefused, match="no episodes"):
        jv.evidence_from_index(idx, [empty], WS)


# ---------------------------------------------------------------- standing


def test_an_unvalidated_judge_does_not_count_and_a_comparison_refuses_it(plat, idx):
    rec = judge_rec(plat)
    plan, trials, a, b = scored(plat, idx, rec.id)
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert not st.counts and "not validated" in st.reason
    with pytest.raises(ResultError, match="does not count"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_reference_judge_counts_without_validation(plat, idx):
    rec = judge_rec(plat, "sim_truth", "ground_truth")
    plan, trials, a, b = scored(plat, idx, rec.id)
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert st.counts and st.basis == "reference"
    assert compare(plan, trials, a, b, meta=plat.meta, index=idx).pairs.n == 4


def test_a_validated_judge_counts_on_other_sessions(plat, idx):
    vsid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    run(plat, idx, rec, [vsid])
    _, score_eps = write_session(plat, ["success"] * 8)
    plan, trials, a, b = scored(plat, idx, rec.id, ep_ids=score_eps)
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert st.counts and st.basis == "validated" and st.validation_sessions == {vsid}
    assert compare(plan, trials, a, b, meta=plat.meta, index=idx).pairs.n == 4


def test_scoring_on_a_validation_session_is_refused(plat, idx):
    vsid, veps = write_session(plat, MIXED)
    rec = judge_rec(plat)
    run(plat, idx, rec, [vsid])
    plan, trials, a, b = scored(plat, idx, rec.id, ep_ids=veps[:8])
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert not st.counts and "separate sessions" in st.reason and vsid in st.reason
    with pytest.raises(ResultError, match="separate sessions"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_validating_on_a_session_already_scored_is_found(plat, idx):
    sid, eps = write_session(plat, MIXED)
    rec = judge_rec(plat)
    scored(plat, idx, rec.id, ep_ids=eps[:8])
    assert set(jv.sessions_scored_by(plat.meta, idx, rec.id)) == {sid}


def test_a_judged_trial_with_no_episode_cannot_be_shown_apart(plat, idx):
    vsid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    run(plat, idx, rec, [vsid])
    _, trials, _, _ = scored(plat, idx, rec.id)
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert not st.counts and "names no episode" in st.reason


def test_a_changed_config_voids_the_validation(plat, idx):
    vsid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat, "value", "model")
    run(plat, idx, rec, [vsid])
    plat.meta.update(
        Judge,
        rec.id,
        config={"bias": 3.0, "weights": {"dist_xy": -100.0, "speed": -200.0, "settled": 8.0, "fell": -20.0}},
    )
    st = jv.standing(plat.meta, idx, rec.id)
    assert not st.counts and "config changed" in st.reason


def test_changed_adapter_code_voids_the_validation(plat, idx, monkeypatch):
    vsid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    run(plat, idx, rec, [vsid])
    real = jv.adapter_digest
    monkeypatch.setattr(jv, "adapter_digest", lambda cls: "0" * 64 if cls.ADAPTER_NAME == "rule" else real(cls))
    st = jv.standing(plat.meta, idx, rec.id)
    assert not st.counts and "code of adapter rule changed" in st.reason


def test_a_tampered_report_does_not_count(plat, idx):
    vsid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    _, saved = run(plat, idx, rec, [vsid])
    forged = saved.validation_evidence.replace('"session_ids":["' + vsid, '"session_ids":["ses_0000000000000000')
    assert forged != saved.validation_evidence
    plat.meta.update(Judge, rec.id, validation_evidence=forged)
    st = jv.standing(plat.meta, idx, rec.id)
    assert not st.counts and "matches its digest" in st.reason


def test_validated_set_by_hand_does_not_count(plat, idx):
    rec = plat.meta.put(
        Judge(workspace_id=WS, name="r", kind="rule", adapter="rule", validated=True, validation_evidence="trust me")
    )
    st = jv.standing(plat.meta, idx, rec.id)
    assert not st.counts and "holds no validation report" in st.reason


def test_a_failed_validation_revokes_a_passed_one(plat, idx):
    good, _ = write_session(plat, MIXED)
    bad, _ = write_session(plat, ["success"] * 50)
    rec = judge_rec(plat)
    run(plat, idx, rec, [good])
    assert jv.standing(plat.meta, idx, rec.id).counts
    run(plat, idx, plat.meta.get(Judge, rec.id), [bad])
    assert not jv.standing(plat.meta, idx, rec.id).counts


def test_a_judge_changed_while_validating_is_refused_and_nothing_is_written(plat, idx):
    sid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    read = plat.meta.get_versioned(Judge, rec.id)
    items = jv.evidence_from_index(idx, [sid], WS)
    report = jv.validate(rec, "sim_truth", items, session_digests={sid: idx.session(sid).raw_sha256})
    plat.meta.update(Judge, rec.id, name="renamed meanwhile")  # another writer lands between read and write
    with pytest.raises(StaleVersion):
        jv.record(plat.meta, read, report, index=idx)
    now = plat.meta.get(Judge, rec.id)
    assert now.validated is False and now.validation_evidence == "" and now.name == "renamed meanwhile"
    assert plat.meta.find(Event, type=jv.EVENT) == []


def test_the_history_event_holds_the_same_report(plat, idx):
    sid, _ = write_session(plat, MIXED)
    rec = judge_rec(plat)
    _, saved = run(plat, idx, rec, [sid])
    (ev,) = plat.meta.find(Event, type=jv.EVENT)
    stored = jv.parse_evidence(saved.validation_evidence)
    assert jv._plain(ev.data) == stored and ev.data["judge_id"] == rec.id and stored["earlier_session_ids"] == []


def test_compare_checks_every_judge_a_trial_names_not_only_the_plans(plat, idx):
    """C09 round 1: compare checked the plan's judge only when the CLI passed it, and never a trial's own judge."""
    ref = judge_rec(plat, "sim_truth", "ground_truth")
    plan, trials, a, b = scored(plat, idx, ref.id)
    assert compare(plan, trials, a, b, meta=plat.meta, index=idx).pairs.n == 4
    with pytest.raises(ResultError, match=f"judge {ref.id} scored trials .* no meta store"):
        compare(plan, trials, a, b)  # the library path, with nothing to read the standing from: refused
    rule = judge_rec(plat)  # unvalidated, on a plan that names no judge
    a2, b2 = new_id("ck"), new_id("ck")
    bare = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(4)],
            checkpoint_ids=[a2, b2],
        )
    )

    def trials_on(eps, judge_of):
        return [
            plat.meta.put(
                Trial(
                    workspace_id=WS,
                    plan_id=bare.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=s.contender == b2,
                    judge_id=judge_of(s),
                    episode_id=eps[s.index],
                )
            )
            for s in bare.trials
        ]

    _, eps = plan_session(plat, bare, lambda s: s.contender == b2)
    mixed = trials_on(eps, lambda s: rule.id if s.index == 3 else None)
    record_verdicts(plat, idx, rule.id, mixed[3:])
    with pytest.raises(ResultError, match=f"judge {rule.id} does not count: .*not validated"):
        compare(bare, mixed, a2, b2, meta=plat.meta, index=idx)
    _, eps2 = plan_session(plat, bare, lambda s: s.contender == b2)
    r = compare(bare, trials_on(eps2, lambda s: None), a2, b2, meta=plat.meta, index=idx)
    assert r.pairs.n == 4 and r.judges == () and "the simulator's own outcome" in r.judging[0]


def test_a_judge_in_another_workspace_does_not_count(plat, idx):
    """The store already refuses a plan naming another workspace's judge; standing refuses it too."""
    rec = judge_rec(plat, "sim_truth", "ground_truth")
    t = Trial(
        workspace_id="ws_00000000000000zz",
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=new_id("sta"),
        success=True,
        judge_id=rec.id,
    )
    st = jv.standing(plat.meta, idx, rec.id, [t])
    assert not st.counts and "another workspace" in st.reason


def test_a_new_judge_is_stored_only_with_its_report_and_a_racing_creator_is_refused(plat, idx):
    sid, _ = write_session(plat, MIXED)
    rec = Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule")  # not stored yet
    items = jv.evidence_from_index(idx, [sid], WS)
    report = jv.validate(rec, "sim_truth", items, session_digests={sid: idx.session(sid).raw_sha256})
    assert plat.meta.try_get(Judge, rec.id) is None
    plat.meta.put(rec.model_copy(update={"name": "made by another run"}))  # lands between read and write
    with pytest.raises(StaleVersion):
        jv.record(plat.meta, (rec, None), report, index=idx)
    assert plat.meta.get(Judge, rec.id).name == "made by another run" and plat.meta.find(Event, type=jv.EVENT) == []
    fresh = Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule")
    report = jv.validate(fresh, "sim_truth", items, session_digests={sid: idx.session(sid).raw_sha256})
    saved, _, _ = jv.record(plat.meta, (fresh, None), report, index=idx)
    assert saved.validated and jv.standing(plat.meta, idx, fresh.id).counts


def test_a_new_judge_insert_is_one_conditional_write(plat, idx, monkeypatch):
    """Grok self-check: the existence check and the insert were two steps, so another writer landing between them
    (here: a check that cannot see its row) was overwritten. The insert itself must refuse a stored row."""
    sid, _ = write_session(plat, MIXED)
    rec = Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule")
    report = jv.validate(
        rec, "sim_truth", jv.evidence_from_index(idx, [sid], WS), session_digests={sid: idx.session(sid).raw_sha256}
    )
    plat.meta.put(rec.model_copy(update={"name": "the other writer"}))  # same id and created_at
    monkeypatch.setattr(type(plat.meta), "try_get", lambda self, cls, id: None)  # the check races and misses it
    with pytest.raises(StaleVersion):
        jv.record(plat.meta, (rec, None), report, index=idx)
    monkeypatch.undo()
    kept = plat.meta.get(Judge, rec.id)
    assert kept.name == "the other writer" and kept.validated is False
