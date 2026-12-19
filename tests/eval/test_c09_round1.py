"""C09 review round 1: a judge's verdicts count only after validation, on every path, not only the CLI.

Each test here fails on 8b6579a."""

from __future__ import annotations

import pytest
from _helpers.judge_kit import IN, OUT, plan_session, record_verdicts, write_session
from typer.testing import CliRunner

from rplat.adapters.judge.sim_truth import SimTruthJudge
from rplat.cli import build_app
from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare, save_comparison, settings_of, validate_comparison
from rplat.eval.factory import Cycle, from_index, metrics
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import Comparison, Event, InitialCondition, Judge, Trial, new_id
from rplat.slots import Evidence
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

MIXED = ["success", "failure"] * 25
S = 1_000_000_000
runner = CliRunner()


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return Platform()


@pytest.fixture
def idx(plat):
    return Index(plat.home / "index")


def cli(*args):
    return runner.invoke(build_app(), list(args))


def judge_rec(plat, adapter="rule", kind="rule", config=None):
    return plat.meta.put(Judge(workspace_id=WS, name=adapter, kind=kind, adapter=adapter, config=config or {}))


def validate_on(plat, idx, rec, sids, **kw):
    items = jv.evidence_from_index(idx, sids, WS, meta=plat.meta)
    report = jv.validate(
        plat.meta.get(Judge, rec.id),
        "sim_truth",
        items,
        session_digests={s: idx.session(s).raw_sha256 for s in sids},
        **kw,
    )
    saved, _, problem = jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    assert problem == ""
    return report, saved


def scored_plan(plat, ep_ids, *, plan_judge, trial_judge, outcome=None, record=True):
    """A stored plan (naming ``plan_judge``) and one stored trial per spec on ``ep_ids``, naming ``trial_judge``,
    whose verdicts are recorded in the index (``record``; C09 round 2)."""
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(len(ep_ids) // 2)],
            checkpoint_ids=[a, b],
            judge_id=plan_judge,
        )
    )
    out = outcome or (lambda s: s.contender == b)
    trials = [
        plat.meta.put(
            Trial(
                workspace_id=WS,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=out(s),
                judge_id=trial_judge,
                episode_id=ep_ids[s.index],
            )
        )
        for s in plan.trials
    ]
    if record and trial_judge is not None:
        record_verdicts(plat, Index(plat.home / "index"), trial_judge, trials)
    return plan, trials, a, b


def sim_scored_plan(plat, n_pairs):
    """A stored plan naming no judge and one stored trial per spec, on episodes whose files record the outcome each
    trial states: the simulator's own outcome."""
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(n_pairs)],
            checkpoint_ids=[a, b],
        )
    )
    _, eps = plan_session(plat, plan, lambda s: s.contender == b)
    trials = [
        plat.meta.put(
            Trial(
                workspace_id=WS,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=s.contender == b,
                episode_id=eps[s.index],
            )
        )
        for s in plan.trials
    ]
    return plan, trials, a, b


# ---------------------------------------------------------------- 1. the check lives in compare itself


def test_the_library_refuses_an_unvalidated_plan_judge_with_no_cli(plat, idx):
    """Codex probe: compare(plan, trials, a, b) and validate_comparison saved and accepted pairs from an unvalidated
    judge, because only the CLI passed a standing."""
    rec = judge_rec(plat)
    _, eps = write_session(plat, ["success", "failure"] * 4)
    plan, trials, a, b = scored_plan(plat, eps, plan_judge=rec.id, trial_judge=rec.id)
    with pytest.raises(ResultError, match="no index was given"):
        compare(plan, trials, a, b)
    with pytest.raises(ResultError, match="no meta store"):
        compare(plan, trials, a, b, index=idx)
    with pytest.raises(ResultError, match=f"judge {rec.id} does not count: .*not validated"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_a_trials_own_judge_is_checked_on_a_plan_that_names_none(plat, idx):
    """Live lane: trials scored by an unvalidated, inverted judge on a plan that names no judge were compared and
    saved through `rplat eval compare`."""
    inverted = judge_rec(
        plat,
        "value",
        "model",
        {"bias": -2.0, "weights": {"dist_xy": 100.0, "speed": 200.0, "settled": -8.0, "fell": 20.0}},
    )
    _, eps = write_session(plat, ["success", "failure"] * 4)
    plan, trials, a, b = scored_plan(plat, eps, plan_judge=None, trial_judge=inverted.id)
    with pytest.raises(ResultError, match=f"judge {inverted.id} does not count"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)
    r = cli("eval", "compare", a, b, "--plan", plan.id, "--save")
    assert r.exit_code == 1 and f"judge {inverted.id} does not count" in r.output
    assert plat.meta.find(Comparison) == []


def test_trials_with_no_judge_count_as_the_simulators_outcome_and_say_so(plat, idx):
    plan, trials, a, b = sim_scored_plan(plat, 4)
    r = compare(plan, trials, a, b, meta=plat.meta, index=idx)
    assert r.pairs.n == 4 and r.judges == ()
    assert r.judging == (
        "8 judged trial(s) name no judge: the simulator's own outcome as the index records it, counted as it is",
    )
    out = cli("eval", "compare", a, b, "--plan", plan.id)
    assert out.exit_code == 0 and "the simulator's own outcome" in out.output


def _saved_on_value_judge(plat, idx):
    """A value judge validated on one session, trials it scored on another, and the comparison saved from them."""
    rec = judge_rec(plat, "value", "model")
    vsid, _ = write_session(plat, MIXED)
    validate_on(plat, idx, rec, [vsid])
    _, eps = write_session(plat, ["success", "failure"] * 4)
    plan, trials, a, b = scored_plan(plat, eps, plan_judge=rec.id, trial_judge=rec.id)
    c = save_comparison(plat.meta, compare(plan, trials, a, b, meta=plat.meta, index=idx))
    return rec, plan, trials, c


def test_a_stored_comparison_whose_judge_lost_standing_is_refused_everywhere(plat, idx):
    """Live lane: a judge's config changed after the comparison was saved and `rplat advise` still passed."""
    from rplat.improve.advisor import AdviceRefused, advise_stored
    from rplat.improve.round import rests_on_every_pair

    rec, plan, trials, c = _saved_on_value_judge(plat, idx)
    settings = settings_of(plat.meta, c.id)
    validate_comparison(c, plan, trials, **settings, meta=plat.meta, index=idx)  # it stands, before the change
    assert rests_on_every_pair(plat.meta, c, idx) is None
    plat.meta.update(Judge, rec.id, config={"bias": 3.0})
    with pytest.raises(ResultError, match="does not count.*config"):
        validate_comparison(c, plan, trials, **settings, meta=plat.meta, index=idx)
    with pytest.raises(ResultError, match="does not count.*config"):
        validate_comparison(c, plan, meta=plat.meta, index=idx)  # no trials: the stored ones are read and checked
    assert "does not count" in (rests_on_every_pair(plat.meta, c, idx) or "")
    with pytest.raises(AdviceRefused, match="does not count"):
        advise_stored(plat.meta, c.id, rung_of_candidate=1, index=idx)
    r = cli("advise", c.id, "--rung", "1")
    assert r.exit_code != 0 and "does not count" in r.output


def test_paths_with_no_store_or_index_refuse_a_validated_judge(plat, idx):
    from rplat.improve.round import rests_on_every_pair

    _, plan, trials, c = _saved_on_value_judge(plat, idx)
    with pytest.raises(ResultError, match="no index was given"):
        validate_comparison(c, plan, trials, **settings_of(plat.meta, c.id))
    with pytest.raises(ResultError, match="no meta store"):
        validate_comparison(c, plan, trials, **settings_of(plat.meta, c.id), index=idx)
    assert "no index" in (rests_on_every_pair(plat.meta, c, None) or "")


# ---------------------------------------------------------------- 2. the reference decides from its own truth


def test_the_reference_never_sees_the_flag_the_judge_reads():
    """Codex probe: with in_tray flipped on half the episodes, sim truth went unknown exactly there (the flag
    contradicted the positions), so a judge right on 50 of 100 validated at 50 of 50."""
    items = []
    for i in range(100):
        facts = {**(IN if i % 2 == 0 else OUT), "end_reason": "finished", "alerts": [], "in_tray": i % 2 == 0}
        if i >= 50:
            facts["in_tray"] = not facts["in_tray"]
        items.append(jv.Item(f"ep_{i:016x}", "ses_0000000000000000", Evidence(f"ep_{i:016x}", "t", facts)))
    rec = Judge(workspace_id="ws_0000000000000000", name="rule", kind="rule", adapter="rule")
    report = jv.validate(rec, "sim_truth", items, session_digests={"ses_0000000000000000": "a" * 64})
    assert report.n_scored == 100 and report.n_agree == 50 and report.n_reference_unknown == 0
    assert not report.passed


def test_a_reference_must_state_its_truth_facts(monkeypatch):
    monkeypatch.delattr(SimTruthJudge, "TRUTH_FACTS")
    with pytest.raises(jv.ValidationRefused, match="TRUTH_FACTS"):
        jv.measure(SimTruthJudge(), SimTruthJudge(), [])


# ---------------------------------------------------------------- 3. an episode counts once


def test_an_episode_listed_twice_is_refused_by_the_library(plat, idx):
    sid, _ = write_session(plat, ["success", "failure"] * 5)
    items = jv.evidence_from_index(idx, [sid], WS)
    rec = Judge(workspace_id=WS, name="rule", kind="rule", adapter="rule")
    with pytest.raises(jv.ValidationRefused, match="listed twice"):
        jv.validate(rec, "sim_truth", items * 10, session_digests={sid: idx.session(sid).raw_sha256})


# ---------------------------------------------------------------- 4. every validation session, ever


def test_a_new_validation_never_forgets_the_old_ones_sessions(plat, idx):
    """Live lane: tuned on V, validated on T, the judge could then score V (standing read only the newest report)."""
    rec = judge_rec(plat)
    v, veps = write_session(plat, MIXED)
    t, _ = write_session(plat, MIXED)
    validate_on(plat, idx, rec, [v])
    _, saved = validate_on(plat, idx, rec, [t])
    assert jv.parse_evidence(saved.validation_evidence)["earlier_session_ids"] == [v]
    plan, trials, a, b = scored_plan(plat, veps[:8], plan_judge=rec.id, trial_judge=rec.id)
    st = jv.standing(plat.meta, idx, rec.id, trials)
    assert not st.counts and f"session {v} validated" in st.reason and st.validation_sessions == set()
    assert jv.validation_sessions(plat.meta, plat.meta.get(Judge, rec.id)) == {v, t}
    with pytest.raises(ResultError, match="separate sessions"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_the_cli_remembers_every_validation_session(plat):
    rec = judge_rec(plat)
    v, veps = write_session(plat, MIXED)
    t, _ = write_session(plat, MIXED)
    assert cli("judge", "validate", rec.id, "--against", "sim_truth", "--session", v).exit_code == 0
    assert cli("judge", "validate", rec.id, "--against", "sim_truth", "--session", t).exit_code == 0
    plan, _, a, b = scored_plan(plat, veps[:8], plan_judge=rec.id, trial_judge=rec.id)
    r = cli("eval", "compare", a, b, "--plan", plan.id)
    assert r.exit_code == 1 and "separate sessions" in r.output and v in r.output


def test_validation_sessions_also_come_from_the_history_events(plat):
    rec = judge_rec(plat)
    plat.meta.put(
        Event(workspace_id=WS, type=jv.EVENT, data={"judge_id": rec.id, "session_ids": ["ses_000000000000000v"]})
    )
    assert jv.validation_sessions(plat.meta, rec) == {"ses_000000000000000v"}


def test_validation_refuses_a_session_a_trial_scored_with_its_own_judge_id(plat, idx):
    """The scored-session check read only plans naming the judge; a trial naming it on a plan with no judge, or an
    episode outcome the index holds from it, was missed."""
    rec = judge_rec(plat)
    sid, eps = write_session(plat, MIXED)
    scored_plan(plat, eps[:8], plan_judge=None, trial_judge=rec.id)
    with pytest.raises(jv.ValidationRefused, match="separate sessions"):
        validate_on(plat, idx, rec, [sid])
    other, oeps = write_session(plat, MIXED)
    idx.set_outcome(oeps[0], "success", member_id=new_id("mem"), judge_id=rec.id)
    assert other in jv.sessions_scored_by(plat.meta, idx, rec.id)
    r = cli("judge", "validate", rec.id, "--against", "sim_truth", "--session", other)
    assert r.exit_code == 1 and "separate sessions" in r.output
    assert plat.meta.get(Judge, rec.id).validated is False


# ---------------------------------------------------------------- 7. the bar has a floor


@pytest.mark.parametrize("kw", [{"min_agreement": 0.5}, {"level": 0.8}])
def test_a_bar_under_the_floor_is_refused(kw):
    with pytest.raises(jv.ValidationRefused, match="under the floor"):
        jv.measure(SimTruthJudge(), SimTruthJudge(), [], **kw)


def test_the_cli_refuses_a_bar_under_the_floor(plat):
    sid, _ = write_session(plat, MIXED)
    r = cli("judge", "validate", "rule", "--against", "sim_truth", "--session", sid, "--min-agreement", "0.5")
    assert r.exit_code == 1 and "under the floor 0.9" in r.output and plat.meta.find(Judge) == []


def test_standing_checks_the_bar_its_report_passed_at(plat, idx, monkeypatch):
    rec = judge_rec(plat)
    v, _ = write_session(plat, ["success", "failure"] * 5)  # 10 of 10: Wilson lower end 0.72
    monkeypatch.setattr(jv, "MIN_AGREEMENT_FLOOR", 0.5)  # as the old code let it: a bar of 0.5
    report, saved = validate_on(plat, idx, rec, [v], min_agreement=0.5)
    assert report.passed and saved.validated
    monkeypatch.undo()
    st = jv.standing(plat.meta, idx, rec.id)
    assert not st.counts and "under the floor 0.9" in st.reason


def test_standing_names_the_bar(plat, idx):
    rec = judge_rec(plat)
    v, _ = write_session(plat, MIXED)
    validate_on(plat, idx, rec, [v])
    st = jv.standing(plat.meta, idx, rec.id)
    assert st.counts and (st.min_agreement, st.level) == (0.9, 0.95) and "agreement 0.9, level 0.95" in st.reason


# ---------------------------------------------------------------- 5, 6. factory


def test_a_takeover_between_episodes_is_counted(plat, idx):
    sid, eps = write_session(plat, ["success", "success", "success"], gap_ns=10 * S, between={0: 2}, takeovers={1: 1})
    m = from_index(idx, [sid])
    assert m.interventions == 3 and m.between == 2 and m.per_session[sid]["interventions"] == 3
    assert "outside every episode" in " ".join(m.reasons) and "(2 between episodes)" in m.text()


def test_an_empty_session_next_to_a_full_one_is_named_and_incomplete(plat, idx):
    full, _ = write_session(plat, ["success", "success"])
    empty, _ = write_session(plat, [])
    m = from_index(idx, [full, empty])
    assert not m.complete and m.empty_sessions == (empty,) and empty in m.text()
    r = cli("factory", "--session", full, "--session", empty)
    assert r.exit_code == 1 and "INCOMPLETE" in r.output and empty in r.output


def cyc(i, start_s, end_s):
    return Cycle(f"ep_{i:016d}", "ses_a", int(start_s * S), int(end_s * S), "finished", "success")


@pytest.mark.parametrize(
    "cycles",
    [
        [cyc(0, 0, 10), cyc(1, 5, 15)],  # overlap
        [cyc(0, 100, 110), cyc(1, 0, 10)],  # out of time order (the clock went back)
    ],
)
def test_episodes_that_overlap_or_are_out_of_order_are_named(cycles):
    m = metrics(cycles)
    assert not m.complete and m.out_of_order == ("ep_0000000000000001 starts before ep_0000000000000000 ends",)
    assert "overlap or are out of time order" in m.text()


def test_back_to_back_episodes_are_in_order():
    assert metrics([cyc(0, 0, 10), cyc(1, 10, 20)]).complete


def test_a_clock_that_went_back_between_episodes_is_named_from_the_index(plat, idx):
    """Live lane: the index numbers episodes by start time, so a second episode recorded with an earlier clock read
    as two clean episodes. The order they were written in shows it."""
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.station.loop import index_session

    sid = new_id("ses")
    path = plat.home / "sessions" / f"{sid}.mcap"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = [1000 * S]
    w = SessionWriter(
        path,
        SessionMeta(
            session_id=sid,
            workspace_id=WS,
            station_id=new_id("sta"),
            snapshot_id=new_id("snap"),
            snapshot_digest="0" * 64,
            mode="sim",
            started_at_ns=now[0],
        ),
        clock_ns=lambda: now[0],
    )
    w.add_arm("follower", ("j0",), 50.0)
    first, second = new_id("ep"), new_id("ep")
    for eid, start in ((first, 1000 * S), (second, 900 * S)):  # the clock goes back between them
        now[0] = start
        w.begin_episode(eid, t_ns=start, source="sim")
        for i in range(1, 11):
            now[0] = start + i * S
            w.joint_states("follower", now[0], [0.0], [0.0])
        w.end_episode("finished", t_ns=now[0])
        now[0] += S // 50
        w.joint_states("follower", now[0], [0.0], [0.0])
        w.poll()
    w.close()
    index_session(plat, path)
    m = from_index(idx, [sid])
    assert not m.complete and m.out_of_order == (f"{second} starts before {first} ends",)
