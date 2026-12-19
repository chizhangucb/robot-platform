"""C09 review round 3: a judge is its adapter, kind and normalized config. Equal configs written differently ({} and
the defaults spelled out, 2 and 2.0) are one judge, so separation between validation and scoring sessions cannot be
dodged by respelling a config; a genuinely different config is still a different judge.

Each test here fails on b5389f4."""

from __future__ import annotations

import pytest
from _helpers.judge_kit import write_session

from rplat import slots
from rplat.adapters.judge.value import DEFAULT_ABSTAIN, DEFAULT_BIAS, DEFAULT_WEIGHTS
from rplat.adapters.judge.vlm import DEFAULT_MODEL, TIMEOUT_S
from rplat.data.index import Index
from rplat.eval import judge_validation as jv
from rplat.eval.compare import ResultError, compare
from rplat.eval.plan import build_plan
from rplat.platform import Platform
from rplat.schema import InitialCondition, Judge, Trial, new_id
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

MIXED = ["success", "failure"] * 25

#: value-judge configs that all build the adapter's default model
DEFAULT_SPELLINGS = [
    {},
    {"bias": 2},
    {"bias": 2.0},
    {"abstain": DEFAULT_ABSTAIN},
    {"bias": DEFAULT_BIAS, "abstain": 0.1},
    {"weights": {k: int(v) for k, v in DEFAULT_WEIGHTS.items()}, "bias": 2, "abstain": 0.1},
    {"abstain": 0.10000000000000001, "bias": 2.0},
]
#: respellings of the default that reviewers used to dodge separation (r3_sep.sh)
RESPELLED = [{"bias": 2.0}, {"bias": 2}, {"abstain": 0.1}]


@pytest.fixture
def plat(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    return Platform()


@pytest.fixture
def idx(plat):
    return Index(plat.home / "index")


def value_rec(plat, config, name="value"):
    return plat.meta.put(Judge(workspace_id=WS, name=name, kind="model", adapter="value", config=config))


def validate_on(plat, idx, rec, sids):
    items = jv.evidence_from_index(idx, sids, WS, meta=plat.meta)
    report = jv.validate(
        plat.meta.get(Judge, rec.id), "sim_truth", items, session_digests={s: idx.session(s).raw_sha256 for s in sids}
    )
    saved, _, problem = jv.record(plat.meta, plat.meta.get_versioned(Judge, rec.id), report, index=idx)
    assert problem == "" and report.passed
    return saved


def score(plat, idx, rec, sid, eps):
    """``rec`` records its own calls on every episode of ``sid``; a stored plan and bare trials carrying them."""
    calls = {
        it.episode_id: jv.adapter_for(rec).judge(it.evidence).outcome for it in jv.evidence_from_index(idx, [sid], WS)
    }
    for ep in eps:
        jv.record_verdict(plat.meta, idx, rec, ep, calls[ep])
    a, b = new_id("ck"), new_id("ck")
    plan = plat.meta.put(
        build_plan(
            workspace_id=WS,
            task_id=new_id("task"),
            task_version=1,
            station_id=new_id("sta"),
            initial_conditions=[InitialCondition(seed=i) for i in range(len(eps) // 2)],
            checkpoint_ids=[a, b],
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
                success=calls[eps[s.index]] == "success",
                episode_id=eps[s.index],
            )
        )
        for s in plan.trials
    ]
    return plan, trials, a, b


# ---------------------------------------------------------------- one judge, however its config is spelled


def test_equal_configs_written_differently_are_one_judge(plat):
    recs = [value_rec(plat, cfg, name=f"value-{i}") for i, cfg in enumerate(DEFAULT_SPELLINGS)]
    assert len({jv.judge_digest(r) for r in recs}) == 1
    for r in recs:
        assert jv.same_judge(plat.meta, r) == {x.id for x in recs}


def test_negative_zero_and_zero_are_one_config(plat):
    a, b = value_rec(plat, {"bias": -0.0}), value_rec(plat, {"bias": 0})
    assert jv.judge_digest(a) == jv.judge_digest(b)


def test_a_vlm_judge_spelled_with_its_defaults_is_the_same_judge(plat):
    a = plat.meta.put(Judge(workspace_id=WS, name="vlm", kind="model", adapter="vlm"))
    b = plat.meta.put(
        Judge(
            workspace_id=WS,
            name="vlm2",
            kind="model",
            adapter="vlm",
            config={"model": f" {DEFAULT_MODEL} ", "timeout_s": int(TIMEOUT_S)},
        )
    )
    assert jv.judge_digest(a) == jv.judge_digest(b)


def test_every_judge_adapter_states_its_normalized_config():
    for name in sorted(slots.adapters("judge")):
        cls = slots.get("judge", name)
        got = cls().normalized_config()
        assert isinstance(got, dict), name
        assert cls(**got).normalized_config() == got, name  # building from it gives the same judge


def test_a_config_key_the_adapter_does_not_have_is_refused_at_config_time(plat):
    rec = value_rec(plat, {"bias": 2.0, "bais": 3.0})
    with pytest.raises(jv.ValidationRefused, match="no setting|refuses its config"):
        jv.adapter_for(rec)
    with pytest.raises(jv.ValidationRefused):
        jv.judge_digest(rec)


# ---------------------------------------------------------------- separation holds across respellings


@pytest.mark.parametrize("cfg", RESPELLED, ids=lambda c: str(c))
def test_r3_sep_a_respelled_twin_cannot_score_the_originals_validation_session(plat, idx, cfg):
    """r3_sep.sh: J1 value {} validated on V, J2 the same judge respelled validated on W; J2 scores V."""
    j1, j2 = value_rec(plat, {}), value_rec(plat, cfg, name="value-explicit")
    v, ev = write_session(plat, MIXED)
    w, _ = write_session(plat, MIXED)
    validate_on(plat, idx, j1, [v])
    validate_on(plat, idx, j2, [w])
    plan, trials, a, b = score(plat, idx, j2, v, ev)
    with pytest.raises(
        ResultError,
        match=f"judge {j2.id} does not count: validation and scoring must use separate sessions: session {v}",
    ):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)


def test_r3_circular_each_twin_scoring_the_others_validation_session_is_refused(plat, idx):
    """r3_circular.py: J1 {} validated on V, J2 {"bias": 2.0} validated on W; J1 scores W and J2 scores V."""
    j1, j2 = value_rec(plat, {}), value_rec(plat, {"bias": 2.0}, name="value-explicit")
    v, ev = write_session(plat, MIXED)
    w, ew = write_session(plat, MIXED)
    validate_on(plat, idx, j1, [v])
    validate_on(plat, idx, j2, [w])
    for j, sid, eps in ((j1, w, ew), (j2, v, ev)):
        plan, trials, a, b = score(plat, idx, j, sid, eps)
        with pytest.raises(
            ResultError,
            match=f"judge {j.id} does not count: validation and scoring must use separate sessions: session {sid}",
        ):
            compare(plan, trials, a, b, meta=plat.meta, index=idx)


@pytest.mark.parametrize("twin", [{}, {"abstain": 0.10000000000000001, "bias": 2.0}, {"bias": 2}], ids=lambda c: str(c))
def test_r3_probe_9b_an_equal_config_twin_cannot_be_validated_on_a_session_the_original_scored(plat, idx, twin):
    j3 = value_rec(plat, {"abstain": 0.1})
    s, es = write_session(plat, MIXED)
    score(plat, idx, j3, s, es)
    j4 = value_rec(plat, twin, name="value-twin")
    items = jv.evidence_from_index(idx, [s], WS, meta=plat.meta)
    report = jv.validate(
        plat.meta.get(Judge, j4.id), "sim_truth", items, session_digests={s: idx.session(s).raw_sha256}
    )
    with pytest.raises(
        jv.ValidationRefused, match=f"separate sessions: session {s} holds trials or outcomes judge {j3.id} scored"
    ):
        jv.record(plat.meta, plat.meta.get_versioned(Judge, j4.id), report, index=idx)
    assert plat.meta.get(Judge, j4.id).validated is False


def test_a_genuinely_different_config_is_still_a_different_judge(plat, idx):
    """bias 2.5 is another model: it is not the default judge, keeps its own sessions and may score the default
    judge's validation session once validated apart."""
    j1, j5 = value_rec(plat, {}), value_rec(plat, {"bias": 2.5}, name="value-2.5")
    assert jv.judge_digest(j1) != jv.judge_digest(j5)
    assert j5.id not in jv.same_judge(plat.meta, j1) and j1.id not in jv.same_judge(plat.meta, j5)
    v, ev = write_session(plat, MIXED)
    w, _ = write_session(plat, MIXED)
    validate_on(plat, idx, j1, [v])
    validate_on(plat, idx, j5, [w])
    plan, trials, a, b = score(plat, idx, j5, v, ev)
    r = compare(plan, trials, a, b, meta=plat.meta, index=idx)
    assert r.pairs.n == 25 and [s.judge_id for s in r.judges] == [j5.id]


def test_respelling_a_validated_judges_config_keeps_its_standing_and_its_sessions(plat, idx):
    """The same judge: rewriting {} as the defaults spelled out changes nothing, so it still counts on sessions
    apart and is still refused on its validation session."""
    j1 = value_rec(plat, {})
    v, ev = write_session(plat, MIXED)
    validate_on(plat, idx, j1, [v])
    w, ew = write_session(plat, MIXED)
    plan, trials, a, b = score(plat, idx, j1, w, ew)
    plat.meta.put(plat.meta.get(Judge, j1.id).model_copy(update={"config": {"bias": 2, "abstain": 0.1}}))
    assert compare(plan, trials, a, b, meta=plat.meta, index=idx).pairs.n == 25
    plan, trials, a, b = score(plat, idx, plat.meta.get(Judge, j1.id), v, ev)
    with pytest.raises(ResultError, match="separate sessions"):
        compare(plan, trials, a, b, meta=plat.meta, index=idx)
