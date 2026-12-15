"""The v0 stage test (spec CHI-978): on sim6 a task goes from a baseline to a statistically confirmed gain, by one
command, and every number in the report opens its full lineage (station snapshot, dataset revision, checkpoint,
trial plan).

The whole loop runs once per module through the command line, in process: ``rplat demo --home <tmp> --json``
(a starting checkpoint, then one round: baseline, collect, gate, revise, train, compare, advisor verdict, promote).
The other tests copy that home and drive ``rplat.improve.round`` on it to check how a round refuses, stops and
declines to promote.

    RPLAT_A12_LIVE=1 uv run pytest tests/e2e/test_v0.py -s     # also checks the demo's wall time (10 min)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

FOUR = {"station_snapshot", "dataset_revision", "checkpoint", "trial_plan"}


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """``rplat demo`` once, in a fresh home: its JSON and the home."""
    from rplat.cli import build_app
    from rplat.safety import reset_stations

    root = tmp_path_factory.mktemp("v0")
    home = root / "demo"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RPLAT_HOME", str(root / "config-home"))  # the demo must not need or touch the configured home
        for k in ("RPLAT_LOGIN", "RPLAT_TOKEN", "RPLAT_ALLOW_FAKES"):
            mp.delenv(k, raising=False)
        reset_stations()
        r = CliRunner().invoke(build_app(), ["demo", "--home", str(home), "--json"])
        reset_stations()
    assert r.exit_code == 0, r.output
    data = json.loads(r.stdout)
    if os.environ.get("RPLAT_A12_LIVE") == "1":
        print(f"\nrplat demo: {data['wall_seconds']} s, load average {data['load_before']} before, "
              f"{data['load_after']} after", file=sys.stderr)
        assert data["wall_seconds"] < 600, data["wall_seconds"]
    assert not (root / "config-home").exists()
    return data, home


def _platform(home: Path):
    from rplat.platform import Platform

    return Platform.ephemeral(home)


@pytest.fixture
def copied(demo, tmp_path):
    """The demo's home copied: a test may run more rounds on it without touching the others."""
    data, home = demo
    dst = tmp_path / "home"
    shutil.copytree(home, dst)
    return data, _platform(dst)


# ---------------------------------------------------------------- the stage test


def test_v0_the_gain_is_confirmed_and_promoted(demo):
    from rplat.improve.promote import station_default
    from rplat.schema import Comparison, Promotion, Round

    data, home = demo
    rnd = data["round"]
    nums = {n["name"]: n for n in rnd["numbers"]}
    assert rnd["status"] == "promoted", rnd
    assert nums["compare.ci_low"]["value"] > 0, "the gain's interval must exclude zero"
    assert nums["compare.difference"]["value"] > 0
    assert rnd["decision"] == "candidate_better" and rnd["exploratory"] is False
    assert rnd["verdict"] in ("continue", "stop")

    meta = _platform(home).meta
    c = meta.get(Comparison, rnd["comparison_id"])
    assert c.baseline_id == rnd["baseline_id"] == data["start"]["checkpoint_id"]
    assert c.candidate_id == rnd["checkpoint_id"]
    assert c.ci_diff[0] > 0 and c.decision == "candidate_better"
    pro = meta.get(Promotion, rnd["promotion_id"])
    assert (pro.checkpoint_id, pro.comparison_id, pro.previous_checkpoint_id, pro.action) == \
        (rnd["checkpoint_id"], c.id, rnd["baseline_id"], "promote")
    assert station_default(meta, rnd["workspace_id"], rnd["station_id"]) == rnd["checkpoint_id"]
    rec = meta.get(Round, rnd["round_id"])
    assert (rec.state, rec.decision, rec.dataset_revision_id, rec.checkpoint_id, rec.comparison_id) == \
        ("done", rnd["verdict"], rnd["revision_id"], rnd["checkpoint_id"], c.id)


def test_every_number_in_the_report_opens_its_full_lineage(demo):
    from rplat.cli import build_app
    from rplat.schema import Checkpoint, Comparison, DatasetRevision
    from rplat.store.lineage import lineage, record_class
    from rplat.store.scope import scoped

    data, home = demo
    ws = data["round"]["workspace_id"]
    store = scoped(_platform(home).meta, ws)
    numbers = data["start"]["numbers"] + data["round"]["numbers"]
    assert len(numbers) >= 15
    need = {"ses": {"station_snapshot"}, "ds": {"station_snapshot", "dataset_revision"},
            "ck": {"station_snapshot", "dataset_revision", "checkpoint"}, "cmp": FOUR}
    for n in numbers:
        src = n["source_id"]
        nodes = lineage(store, src)
        missing = [(x.kind, x.id, x.via) for x in nodes if not x.found]
        assert not missing, f"{n['name']} ({src}): lineage names records that are not stored: {missing}"
        kinds = {x.kind for x in nodes}
        want = need[src.split("_", 1)[0]]
        assert want <= kinds, f"{n['name']} ({src}): lineage lacks {want - kinds}"
        rec = store.get(record_class(src), src)  # the number is the record's own
        if isinstance(rec, Comparison):
            field = n["name"].split(".", 1)[1]
            want_v = {"pairs": rec.n_candidate, "difference": rec.p_candidate - rec.p_baseline,
                      "ci_low": rec.ci_diff[0], "ci_high": rec.ci_diff[1]}.get(field, getattr(rec, field, None))
            assert n["value"] == pytest.approx(want_v), n
        elif isinstance(rec, DatasetRevision):
            assert n["value"] == len(rec.episode_ids)
        elif isinstance(rec, Checkpoint):
            assert n["value"] in [pytest.approx(v) for v in rec.metrics.values()], n

    cmp_id = data["round"]["comparison_id"]
    with pytest.MonkeyPatch.context() as mp:  # and the command a person runs opens the same chain
        mp.setenv("RPLAT_HOME", str(home))
        r = CliRunner().invoke(build_app(), ["lineage", cmp_id, "--json"])
    assert r.exit_code == 0, r.output
    got = json.loads(r.stdout)["nodes"]
    assert FOUR <= {x["kind"] for x in got} and all(x["found"] for x in got)


def test_the_round_records_every_step_in_order(demo):
    from rplat.improve.round import STEP_EVENT, STEPS
    from rplat.schema import Event

    data, home = demo
    rid = data["round"]["round_id"]
    meta = _platform(home).meta
    steps = [e.data["step"] for e in meta.find(Event, type=STEP_EVENT) if e.data.get("round_id") == rid]
    assert steps == list(STEPS)
    assert [t["step"] for t in data["round"]["timings"]] == list(STEPS)


# ---------------------------------------------------------------- refusals, stops and an honest no


def test_a_round_on_a_station_with_nothing_promoted_is_refused_and_records_nothing(tmp_path):
    from rplat.improve.round import RoundRefused, run_round
    from rplat.schema import Round, new_id
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    p = _platform(tmp_path / "home")
    with pytest.raises(RoundRefused, match="no baseline"):
        run_round(p, member_id=new_id("mem"), workspace_id=LOCAL_WORKSPACE_ID, allow_fakes=True)
    assert p.meta.find(Round) == []


@pytest.mark.parametrize("bad", [{"episodes": 0}, {"pairs": True}, {"min_effect": 1.0}, {"target": float("nan")},
                                 {"trial_episode_s": float("inf")}, {"seed": -1}])
def test_bad_settings_are_refused_before_anything_runs(copied, bad):
    from rplat.improve.round import RoundRefused, RoundSettings, run_round
    from rplat.schema import Round

    data, p = copied
    with pytest.raises(RoundRefused):
        run_round(p, member_id=data["member_id"], workspace_id=data["round"]["workspace_id"], allow_fakes=True,
                  settings=RoundSettings(**bad))
    assert len(p.meta.find(Round)) == 1  # the demo's own round only


def test_a_round_the_gate_refuses_stops_honestly(copied, monkeypatch):
    from rplat.improve import round as rnd
    from rplat.improve.promote import station_default
    from rplat.schema import Event, Round

    data, p = copied
    ws, before = data["round"]["workspace_id"], data["round"]["checkpoint_id"]
    monkeypatch.setattr(rnd, "gate_step", lambda platform, sid: ([], {"ep_x": "repeated_frames"}))
    with pytest.raises(rnd.RoundStopped) as e:
        rnd.run_round(p, member_id=data["member_id"], workspace_id=ws, allow_fakes=True,
                      settings=rnd.RoundSettings(episodes=1))
    r = e.value.report
    assert (r.status, r.stopped_at) == ("stopped", "gate") and "refused every committed episode" in r.reason
    assert r.checkpoint_id is None and r.promotion_id is None
    rec = p.meta.get(Round, r.round_id)
    assert (rec.state, rec.decision, rec.index) == ("stopped", "pause", 1)
    assert [x for x in p.meta.find(Event, type=rnd.STOP_EVENT) if x.data["round_id"] == r.round_id]
    assert station_default(p.meta, ws, data["round"]["station_id"]) == before


def test_an_interrupted_round_is_recorded_as_stopped_and_the_interrupt_goes_on(copied, monkeypatch):
    from rplat.improve import round as rnd
    from rplat.schema import Round

    data, p = copied

    def stop(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(rnd, "revise_step", stop)
    with pytest.raises(KeyboardInterrupt):
        rnd.run_round(p, member_id=data["member_id"], workspace_id=data["round"]["workspace_id"], allow_fakes=True,
                      settings=rnd.RoundSettings(episodes=1))
    rec = [r for r in p.meta.find(Round) if r.index == 1][0]
    assert (rec.state, rec.decision) == ("stopped", "pause") and "revise" in rec.decision_reason


def test_an_unconfirmed_candidate_is_not_promoted(copied):
    from rplat.improve import round as rnd
    from rplat.improve.promote import station_default
    from rplat.schema import Round

    data, p = copied
    ws, sid, before = data["round"]["workspace_id"], data["round"]["station_id"], data["round"]["checkpoint_id"]
    r = rnd.run_round(p, member_id=data["member_id"], workspace_id=ws, allow_fakes=True,
                      settings=rnd.RoundSettings(episodes=1, pairs=1))
    assert r.status == "not_promoted" and r.promotion_id is None and r.comparison_id
    assert r.decision != "candidate_better" or r.exploratory
    assert station_default(p.meta, ws, sid) == before
    assert p.meta.get(Round, r.round_id).state == "done"


def test_two_rounds_never_take_the_same_index(copied, monkeypatch):
    """Another round claims index 1 between this one's read and its write: this one takes index 2."""
    from rplat.improve import round as rnd
    from rplat.schema import Round, Station

    data, p = copied
    meta = p.meta
    st = meta.get(Station, data["round"]["station_id"])
    real_find = meta.find
    task_id = real_find(Round)[0].task_id
    raced, armed = [], [True]

    def find(cls, **kw):
        out = real_find(cls, **kw)
        if cls is Round and armed[0]:  # the other round claims right after this one read the taken indices
            armed[0] = False
            raced.append(rnd._claim(meta, workspace_id=st.workspace_id, station=st, task_id=task_id, rung_name="bc"))
        return out

    monkeypatch.setattr(meta, "find", find)
    mine = rnd._claim(meta, workspace_id=st.workspace_id, station=st, task_id=task_id, rung_name="bc")
    assert (raced[0].index, mine.index) == (1, 2)
    assert len({r.id for r in real_find(Round)}) == 3


def test_the_round_command_refuses_a_station_with_no_baseline(tmp_path, monkeypatch):
    from rplat.cli import build_app
    from rplat.schema import new_id

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    r = CliRunner().invoke(build_app(), ["round", "--station", "sim6", "--member", new_id("mem")])
    assert r.exit_code == 2 and "no baseline" in r.output


def test_the_demo_refuses_a_home_that_is_not_fresh(tmp_path):
    from rplat.cli import build_app

    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "meta.db").write_text("x")
    r = CliRunner().invoke(build_app(), ["demo", "--home", str(tmp_path / "used")])
    assert r.exit_code == 2 and "not a new or empty directory" in r.output


def test_promotion_is_refused_when_the_station_moved_off_the_rounds_baseline(copied):
    """The demo's round promoted its candidate, so the starting checkpoint is no longer the default: a promotion
    resting on a comparison against it is refused in the same step that would append the row."""
    from rplat.improve.promote import PromotionRefused, history
    from rplat.improve.round import promote_over
    from rplat.schema import Station
    from rplat.station.discovery import SimWiring

    data, p = copied
    rnd = data["round"]
    st = p.meta.get(Station, rnd["station_id"])
    rows = len(history(p.meta, rnd["workspace_id"], st.id).rows)
    with pytest.raises(PromotionRefused, match="not the round's baseline"):
        promote_over(p, rnd["checkpoint_id"], baseline_id=rnd["baseline_id"], station=st, member_id=data["member_id"],
                     workspace_id=rnd["workspace_id"], comparison_id=rnd["comparison_id"], wiring=SimWiring(),
                     allow_fakes=True)
    with pytest.raises(PromotionRefused, match="is not"):
        promote_over(p, rnd["checkpoint_id"], baseline_id=rnd["checkpoint_id"], station=st,
                     member_id=data["member_id"], workspace_id=rnd["workspace_id"],
                     comparison_id=rnd["comparison_id"], wiring=SimWiring(), allow_fakes=True)
    assert len(history(p.meta, rnd["workspace_id"], st.id).rows) == rows


def test_trials_on_placements_a_contender_trained_on_are_refused(copied):
    """The demo's round collected from seed 1000: a comparison on those placements would score training data."""
    from rplat.improve import round as rnd
    from rplat.schema import TrialPlan

    data, p = copied
    plans = len(p.meta.find(TrialPlan))
    with pytest.raises(rnd.RoundStopped) as e:
        rnd.run_round(p, member_id=data["member_id"], workspace_id=data["round"]["workspace_id"], allow_fakes=True,
                      settings=rnd.RoundSettings(episodes=1, pairs=2, trial_seed=1000))
    assert e.value.report.stopped_at == "compare" and "training episode" in e.value.report.reason
    assert len(p.meta.find(TrialPlan)) == plans  # refused before the plan was frozen


# ---------------------------------------------------------------- fast checks on a fake store (no demo run)


def _fake():
    from types import SimpleNamespace

    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.schema import Task, new_id

    meta = FakeMetaStore()
    ws = new_id("ws")
    task = meta.put(Task(workspace_id=ws, key="ball_into_tray", name="ball into tray",
                         instruction="put the ball in the tray", success_criteria="ball rests in the tray"))
    return SimpleNamespace(meta=meta, home=None), meta, ws, task


def _ck(meta, ws, task, revision_id=None):
    from rplat.schema import Checkpoint
    from rplat.schema.examples import example_execution_settings

    return meta.put(Checkpoint(workspace_id=ws, task_id=task.id, policy_adapter="bc_mlp",
                               execution=example_execution_settings(), dataset_revision_id=revision_id))


def _promoted(meta, ws, checkpoint_id):
    from rplat.improve.promote import promotion_id
    from rplat.schema import Member, Promotion, Station

    member = meta.put(Member(workspace_id=ws, kind="person", display_name="operator"))
    station = meta.put(Station(workspace_id=ws, name="sim6", live_checkpoint_id=checkpoint_id))
    meta.put(Promotion(id=promotion_id(ws, station.id, 0), workspace_id=ws, station_id=station.id,
                       checkpoint_id=checkpoint_id, approved_by=member.id, action="promote"))
    return station, member


def _scene(monkeypatch):
    monkeypatch.setattr("rplat.station.snapshot.current_snapshot", lambda meta, station: object())
    monkeypatch.setattr("rplat.improve.round._start_pose", lambda snapshot, role: [0.0] * 6)


def test_a_trial_seed_a_contender_trained_on_is_refused_before_trials_run(monkeypatch):
    from types import SimpleNamespace

    from rplat.improve import round as rnd
    from rplat.schema import DatasetRevision, Episode, InitialCondition, Station, TrialPlan, new_id

    _scene(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", lambda *a, **k: pytest.fail("trials ran"))
    p, meta, ws, task = _fake()
    ep = meta.put(Episode(workspace_id=ws, session_id=new_id("ses"), station_id=new_id("sta"), index=0,
                          initial_condition=InitialCondition(seed=7), end_reason="finished"))
    rev = meta.put(DatasetRevision(workspace_id=ws, name="r", task_id=task.id, episode_ids=[ep.id]))
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task, rev.id)
    st = meta.put(Station(workspace_id=ws, name="sim6"))
    with pytest.raises(ValueError, match="seeds of training episodes"):
        rnd.compare_step(p, SimpleNamespace(role="follower"), station=st, baseline_id=base.id, candidate_id=cand.id,
                         pairs=3, seed=5, episode_s=1.0, min_effect=0.3, workspace_id=ws, allow_fakes=True)
    assert meta.find(TrialPlan) == []


def test_an_unfinished_comparison_is_not_saved(monkeypatch):
    """A pair with no outcome: nothing is saved, so no decision can rest on it."""
    from types import SimpleNamespace

    from rplat.improve import round as rnd
    from rplat.schema import Comparison, Station, Trial

    _scene(monkeypatch)
    p, meta, ws, task = _fake()
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    st = meta.put(Station(workspace_id=ws, name="sim6"))

    def run(platform, plan, **k):  # every pair a tie (the sequential test never decides), the last one unjudged
        return [Trial(workspace_id=ws, plan_id=plan.id, index=s.index, checkpoint_id=s.checkpoint_id,
                      station_id=s.station_id, initial_condition=s.initial_condition,
                      success=None if s.pair == 11 else True) for s in plan.trials]

    monkeypatch.setattr("rplat.improve.promote.run_plan", run)
    seen = []
    with pytest.raises(RuntimeError, match="no judged outcome.*11 of 12 pairs judged"):
        rnd.compare_step(p, SimpleNamespace(role="follower"), station=st, baseline_id=base.id, candidate_id=cand.id,
                         pairs=12, seed=50_000, episode_s=1.0, min_effect=0.3, workspace_id=ws, allow_fakes=True,
                         on_plan=seen.append)
    assert meta.find(Comparison) == [] and len(seen) == 1


@pytest.mark.parametrize("decision,exploratory", [("no_difference", True), ("candidate_better", True),
                                                  ("candidate_worse", False), ("candidate_better", False)])
def test_promote_over_needs_a_confirmed_win(monkeypatch, decision, exploratory):
    from types import SimpleNamespace

    from rplat.improve.promote import PromotionRefused, history, station_default
    from rplat.improve.round import promote_over
    from rplat.schema import Comparison, new_id

    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    p, meta, ws, task = _fake()
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    st, member = _promoted(meta, ws, base.id)
    c = meta.put(Comparison(workspace_id=ws, plan_id=new_id("tp"), baseline_id=base.id, candidate_id=cand.id,
                            n_baseline=8, n_candidate=8, p_baseline=0.0, p_candidate=1.0, ci_diff=(-0.2, 0.4),
                            ci_level=0.95, p_value=0.5, decision=decision, exploratory=exploratory))
    with pytest.raises(PromotionRefused, match="only a confirmed better candidate"):
        promote_over(p, cand.id, baseline_id=base.id, station=st, member_id=member.id, workspace_id=ws,
                     comparison_id=c.id, wiring=SimpleNamespace(role="follower", station="sim6"), allow_fakes=True)
    assert station_default(meta, ws, st.id) == base.id and len(history(meta, ws, st.id).rows) == 1


def test_a_promotion_that_landed_with_a_lagging_station_row_is_reported_promoted(monkeypatch):
    from types import SimpleNamespace

    from rplat.improve import round as rnd
    from rplat.improve.promote import PointerStale, promotion_id, station_default
    from rplat.schema import Promotion, new_id

    p, meta, ws, task = _fake()
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    st, who = _promoted(meta, ws, base.id)
    monkeypatch.setattr("rplat.improve.promote.start_selection", lambda *a, **k: (base.id, promotion_id(ws, st.id, 0)))
    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(rnd, "collect_step", lambda *a, **k: SimpleNamespace(session_id=new_id("ses"), committed=1))
    monkeypatch.setattr(rnd, "gate_step", lambda *a, **k: (["ep"], {}))
    monkeypatch.setattr(rnd, "revise_step", lambda *a, **k: SimpleNamespace(revision=SimpleNamespace(id=None),
                                                                            dropped={}))
    job = SimpleNamespace(training_job_id=new_id("job"), recipe=None, estimate=SimpleNamespace(id=new_id("ev")),
                          actual=SimpleNamespace(id=new_id("ev")))
    monkeypatch.setattr(rnd, "train_step", lambda *a, **k: (cand, None, job))
    result = SimpleNamespace(pairs_pending=0, pairs=SimpleNamespace(n=4), pairs_excluded=0, pairs_planned=4,
                             exploratory_reasons=[])
    monkeypatch.setattr(rnd, "compare_step", lambda *a, **k: (SimpleNamespace(id=new_id("tp")), result, SimpleNamespace(
        id=new_id("cmp"), decision="candidate_better", exploratory=False, ci_diff=(0.2, 0.9), ci_level=0.95)))
    monkeypatch.setattr("rplat.improve.advisor.advise_stored", lambda *a, **k: SimpleNamespace(
        verdict="continue", reasons=("the candidate is better",)))
    monkeypatch.setattr(rnd, "_numbers_from_records", lambda meta, report: None)

    def commit(*a, **k):
        rec = meta.put(Promotion(id=promotion_id(ws, st.id, 1), workspace_id=ws, station_id=st.id,
                                 checkpoint_id=cand.id, previous_checkpoint_id=base.id, approved_by=who.id,
                                 action="promote"))
        raise PointerStale(rec, "recorded, but the station row moved")

    monkeypatch.setattr(rnd, "promote_over", commit)
    report = rnd.run_round(p, member_id=who.id, workspace_id=ws, allow_fakes=True,
                           wiring=SimpleNamespace(station="sim6", role="follower"),
                           settings=rnd.RoundSettings(recipe=rnd.default_recipe(), episodes=1, pairs=1))
    assert station_default(meta, ws, st.id) == cand.id
    assert report.status == "promoted" and report.promotion_id == promotion_id(ws, st.id, 1)
    assert "live_checkpoint_id was not updated" in report.reason and "note:" in report.render()


def test_the_starting_point_is_refused_when_a_promotion_lands_while_it_is_made(monkeypatch):
    from types import SimpleNamespace

    from rplat.improve import round as rnd
    from rplat.improve.promote import history, promotion_id, station_default
    from rplat.schema import DatasetRevision, Promotion, Station, new_id

    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    p, meta, ws, task = _fake()
    first, second = _ck(meta, ws, task), _ck(meta, ws, task)
    rev = meta.put(DatasetRevision(workspace_id=ws, name="start", task_id=task.id, episode_ids=[]))
    member = new_id("mem")
    held = {}

    def collect(*a, **k):  # the station enrolls, then another promotion lands, while this one collects
        st = meta.put(Station(workspace_id=ws, name="sim6", live_checkpoint_id=first.id))
        meta.put(Promotion(id=promotion_id(ws, st.id, 0), workspace_id=ws, station_id=st.id,
                           checkpoint_id=first.id, approved_by=member, action="promote"))
        held["st"] = st
        return SimpleNamespace(session_id=new_id("ses"))

    monkeypatch.setattr(rnd, "collect_step", collect)
    monkeypatch.setattr(rnd, "revise_step", lambda *a, **k: SimpleNamespace(revision=rev))
    monkeypatch.setattr(rnd, "train_step", lambda *a, **k: (second, None, None))
    with pytest.raises(rnd.RoundRefused, match="got a promotion history"):
        rnd.start_station(p, member_id=member, workspace_id=ws, recipe=rnd.default_recipe(), episodes=1,
                          wiring=SimpleNamespace(station="sim6", role="follower"), allow_fakes=True)
    st = held["st"]
    assert station_default(meta, ws, st.id) == first.id and len(history(meta, ws, st.id).rows) == 1


# ---------------------------------------------------------------- round 1 review: R1 to R3 (fast, fake store)


def _round_kit(monkeypatch, success):
    """A round on a fake store with everything before compare stubbed, and trials whose outcome is
    ``success(spec, candidate id)``. Returns the pieces and the list of trial indices run."""
    from types import SimpleNamespace

    from rplat.improve import round as rnd
    from rplat.schema import Trial, new_id

    p, meta, ws, task = _fake()
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    st, who = _promoted(meta, ws, base.id)
    _scene(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(rnd, "collect_step", lambda *a, **k: SimpleNamespace(session_id=new_id("ses"), committed=1))
    monkeypatch.setattr(rnd, "gate_step", lambda *a, **k: (["episode"], {}))
    monkeypatch.setattr(rnd, "revise_step", lambda *a, **k: SimpleNamespace(revision=SimpleNamespace(id=None),
                                                                            dropped={}))
    job = SimpleNamespace(training_job_id=new_id("job"), recipe=None, estimate=SimpleNamespace(id=new_id("ev")),
                          actual=SimpleNamespace(id=new_id("ev")))
    monkeypatch.setattr(rnd, "train_step", lambda *a, **k: (cand, None, job))
    monkeypatch.setattr(rnd, "_numbers_from_records", lambda *a: None)
    ran = []

    def run(platform, plan, **kw):
        out = []
        for s in plan.trials:
            ran.append(s.index)
            out.append(meta.put(Trial(workspace_id=ws, plan_id=plan.id, index=s.index, checkpoint_id=s.checkpoint_id,
                                      station_id=s.station_id, initial_condition=s.initial_condition,
                                      success=success(s, cand.id))))
        return out

    monkeypatch.setattr("rplat.improve.promote.run_plan", run)
    go = dict(member_id=who.id, workspace_id=ws, allow_fakes=True,
              wiring=SimpleNamespace(station="sim6", role="follower"),
              settings=rnd.RoundSettings(recipe=rnd.default_recipe(), pairs=30, min_effect=0.3))
    return SimpleNamespace(rnd=rnd, p=p, meta=meta, ws=ws, base=base, cand=cand, st=st, who=who, ran=ran, go=go)


def test_the_comparison_stops_at_its_first_decision_so_it_rests_on_every_pair_run(monkeypatch):
    """8 candidate-only wins, then 22 baseline-only wins: the sequential test decides at its boundary in the first
    pairs. The round runs no pair past it, so the stored decision and interval come from the same pairs, all that
    ran, and the comparison reproduces from its stored trials (a814de8 ran all 30 pairs and kept the early
    decision while the interval over all of them was below zero)."""
    from rplat.eval.compare import settings_of, validate_comparison
    from rplat.schema import Comparison, Trial, TrialPlan

    k = _round_kit(monkeypatch, lambda s, cand: (s.checkpoint_id == cand) == (s.pair < 8))
    report = k.rnd.run_round(k.p, **k.go)
    c = k.meta.get(Comparison, report.comparison_id)
    trials = k.meta.find(Trial, plan_id=c.plan_id)
    assert len(k.ran) == len(trials) == 2 * c.n_candidate < 60
    assert c.decision == "candidate_better" and c.ci_diff[0] > 0
    validate_comparison(c, k.meta.get(TrialPlan, c.plan_id), trials, **settings_of(k.meta, c.id))
    assert k.rnd.rests_on_every_pair(k.meta, c) is None and report.status == "promoted"


def test_promote_over_refuses_a_decision_that_rests_on_only_the_first_pairs(monkeypatch):
    """A comparison saved the a814de8 way (every pair run, the sequential test's early boundary kept) says
    candidate_better while its interval is below zero: refused at the write, nothing promoted."""
    from types import SimpleNamespace

    from rplat.eval.compare import compare, save_comparison
    from rplat.eval.plan import build_plan, freeze
    from rplat.improve.promote import PromotionRefused, history, station_default
    from rplat.improve.round import promote_over
    from rplat.schema import InitialCondition, Trial

    monkeypatch.setattr("rplat.improve.promote.verify_for_station", lambda *a, **k: None)
    p, meta, ws, task = _fake()
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    st, member = _promoted(meta, ws, base.id)
    plan = freeze(meta, build_plan(workspace_id=ws, task_id=task.id, task_version=task.version, station_id=st.id,
                                   initial_conditions=[InitialCondition(seed=100_000 + i) for i in range(30)],
                                   checkpoint_ids=[base.id, cand.id], min_effect=0.3))
    trials = [meta.put(Trial(workspace_id=ws, plan_id=plan.id, index=s.index, checkpoint_id=s.checkpoint_id,
                             station_id=s.station_id, initial_condition=s.initial_condition,
                             success=(s.checkpoint_id == cand.id) == (s.pair < 8))) for s in plan.trials]
    c = save_comparison(meta, compare(plan, trials, base.id, cand.id))
    assert c.decision == "candidate_better" and not c.exploratory and c.ci_diff[1] < 0  # the a814de8 shape
    with pytest.raises(PromotionRefused, match="interval .* does not exclude zero"):
        promote_over(p, cand.id, baseline_id=base.id, station=st, member_id=member.id, workspace_id=ws,
                     comparison_id=c.id, wiring=SimpleNamespace(role="follower", station="sim6"), allow_fakes=True)
    from rplat.improve.round import rests_on_every_pair

    assert "rests on the first" in (rests_on_every_pair(meta, c) or "")
    assert station_default(meta, ws, st.id) == base.id and len(history(meta, ws, st.id).rows) == 1


def test_a_round_does_not_promote_when_the_interval_does_not_exclude_zero(monkeypatch):
    """The round's own check, before promote_over is called: candidate_better, not exploratory, but an interval
    reaching below zero is not a confirmed win."""
    from types import SimpleNamespace

    from rplat.schema import new_id

    k = _round_kit(monkeypatch, lambda s, cand: True)
    result = SimpleNamespace(pairs=SimpleNamespace(n=30), pairs_excluded=0, exploratory_reasons=())
    monkeypatch.setattr(k.rnd, "compare_step", lambda *a, **kw: (SimpleNamespace(id=new_id("tp")), result,
                                                                 SimpleNamespace(id=new_id("cmp"),
                                                                                 decision="candidate_better",
                                                                                 exploratory=False,
                                                                                 ci_diff=(-0.25, 0.25),
                                                                                 ci_level=0.95)))
    monkeypatch.setattr("rplat.improve.advisor.advise_stored", lambda *a, **kw: SimpleNamespace(
        verdict="continue", reasons=("the candidate is better",)))
    monkeypatch.setattr(k.rnd, "promote_over", lambda *a, **kw: pytest.fail("promoted"))
    report = k.rnd.run_round(k.p, **k.go)
    assert report.status == "not_promoted" and "does not exclude zero" in report.reason


def test_ctrl_c_between_the_promotion_row_and_the_station_pointer_leaves_them_agreeing(monkeypatch):
    """Codex probe: SIGINT right after the promotion row lands, before the station pointer moves. The row and the
    pointer land together (the interrupt comes after both), and the round is recorded as promoted, not stopped."""
    import os
    import signal
    import time

    from rplat import stop_signals
    from rplat.improve import promote as pm
    from rplat.schema import Round, Station

    k = _round_kit(monkeypatch, lambda s, cand: s.checkpoint_id == cand)
    real = pm._point_station

    def interrupt_at_pointer(meta, station_id, workspace_id):
        if pm.station_default(meta, workspace_id, station_id) == k.cand.id:  # the row is in, the pointer not yet
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.1)
        return real(meta, station_id, workspace_id)

    monkeypatch.setattr(pm, "_point_station", interrupt_at_pointer)
    with pytest.raises(KeyboardInterrupt) as e, stop_signals.as_interrupt(), stop_signals.watching():
        k.rnd.run_round(k.p, **k.go)
    rec = k.meta.find(Round)[0]
    assert pm.station_default(k.meta, k.ws, k.st.id) == k.cand.id
    assert k.meta.get(Station, k.st.id).live_checkpoint_id == k.cand.id
    assert rec.state == "done" and "landed" in rec.decision_reason
    rep = e.value.round_report
    assert rep.status == "promoted" and rep.recorded and rep.promotion_id


def test_an_interrupt_after_the_promotion_landed_records_the_round_promoted(monkeypatch):
    """Ctrl-C after the promotion is in the history but before the round wrote its end: the recorded end is read
    from the history (promoted), never stopped while the station runs the candidate."""
    from rplat.improve.promote import station_default
    from rplat.schema import Event, Round

    k = _round_kit(monkeypatch, lambda s, cand: s.checkpoint_id == cand)
    real, fired = k.rnd._Run.done, []

    def done(self, *a, **kw):
        if self.step == "promote" and not fired:
            fired.append(1)
            raise KeyboardInterrupt
        return real(self, *a, **kw)

    monkeypatch.setattr(k.rnd._Run, "done", done)
    with pytest.raises(KeyboardInterrupt) as e:
        k.rnd.run_round(k.p, **k.go)
    rec = k.meta.find(Round)[0]
    assert station_default(k.meta, k.ws, k.st.id) == k.cand.id
    assert (rec.state, rec.decision) == ("done", "continue")
    assert not [x for x in k.meta.find(Event, type=k.rnd.STOP_EVENT) if x.data["round_id"] == rec.id]
    assert [x.data["step"] for x in k.meta.find(Event, type=k.rnd.STEP_EVENT)][-1] == "promote"
    assert e.value.round_report.status == "promoted"


def test_a_stop_that_cannot_be_recorded_is_never_claimed(monkeypatch, tmp_path):
    """The stop write fails (the database stays locked): the report says the end was not recorded, and the round
    command says so and exits non-zero instead of claiming the round is recorded as stopped."""
    from rplat.cli import build_app
    from rplat.schema import Round

    k = _round_kit(monkeypatch, lambda s, cand: True)
    real_run = k.rnd.run_round
    lost = KeyboardInterrupt()
    rep = k.rnd.RoundReport("rnd_x", 1, "sim6", k.st.id, k.ws, 1, status="stopped", stopped_at="revise")
    rep.recorded, rep.record_error = False, "OperationalError: database is locked"
    lost.round_report = rep

    def interrupted(*a, **kw):
        raise lost

    monkeypatch.setattr(k.rnd, "run_round", interrupted)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    r = CliRunner().invoke(build_app(), ["round", "--station", "sim6", "--member", k.who.id])
    assert r.exit_code == 130 and "recorded as stopped" not in r.output
    assert "could NOT be recorded" in r.output and "database is locked" in r.output

    monkeypatch.setattr(k.rnd, "run_round", real_run)
    monkeypatch.setattr(k.rnd, "revise_step", lambda *a, **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
    real_put = k.meta.put

    def put(rec):
        if isinstance(rec, Round) and rec.state == "stopped":
            raise RuntimeError("database is locked")
        return real_put(rec)

    monkeypatch.setattr(k.meta, "put", put)
    with pytest.raises(KeyboardInterrupt) as e:
        k.rnd.run_round(k.p, **k.go)
    rep = e.value.round_report
    assert rep.recorded is False and "database is locked" in rep.record_error
    assert k.meta.find(Round)[0].state == "revise"


def _recorded_trial(home, meta, ws, station_id, cand_id, *, write=True):
    """A stand in for ``run_sim_session``: one episode whose recording repeats one camera frame throughout (A02's
    gate refuses it: repeated_frames), or no recording at all."""
    from types import SimpleNamespace

    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import Episode, InitialCondition, new_id

    def run(platform, wiring, **kw):
        sid, eid = new_id("ses"), new_id("ep")
        ic = InitialCondition(seed=kw["seed"], arm_start={"follower": [0.0] * 6})
        if write:
            clock = [1_800_000_000_000_000_000]
            w = SessionWriter(home / "sessions" / f"{sid}.mcap",
                              SessionMeta(session_id=sid, workspace_id=ws, station_id=station_id,
                                          snapshot_id=new_id("snap"), snapshot_digest="ab" * 32, mode="sim",
                                          started_at_ns=clock[0]), clock_ns=lambda: clock[0])
            w.add_arm("follower", ["joint"], 30)
            w.add_camera("cam", 30)
            w.begin_episode(eid, t_ns=clock[0], source="sim", initial_condition=ic.model_dump(mode="json"))
            for i in range(90):
                clock[0] += 33_333_333
                t = clock[0]
                w.joint_states("follower", t, [0.02 * i])
                w.action_commanded("follower", t, [0.02 * i])
                w.action_applied("follower", t, [0.02 * i])
                w.control_step("follower", t, i, control_source="policy", takeover_phase="autonomous")
                w.image("cam", t, b"unchanging camera frame")
            w.end_episode(t_ns=clock[0])
            clock[0] += 1_000_000_000
            w.poll()
            w.close()
        outcome = "success" if kw["checkpoint_id"] == cand_id else "failure"
        meta.put(Episode(id=eid, workspace_id=ws, session_id=sid, station_id=station_id, index=0,
                         initial_condition=ic, end_reason="finished", outcome=outcome))
        return SimpleNamespace(episodes=[SimpleNamespace(episode_id=eid, outcome=outcome)], stopped=None)

    return run


@pytest.mark.parametrize("write,why", [(True, "repeated_frames"), (False, "is missing")])
def test_trials_the_integrity_gate_refuses_never_count(monkeypatch, tmp_path, write, why):
    """Every trial's recording fails A02's gate (or is missing): a814de8 judged them all and saved a confident
    candidate_better. Now each is stored unjudged with a trial_refused event, and the comparison is continue and
    exploratory, so nothing can be promoted on it."""
    from types import SimpleNamespace

    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.improve import round as rnd
    from rplat.schema import Comparison, Event, Station, Task, Trial, new_id

    (tmp_path / "sessions").mkdir()
    meta = FakeMetaStore()
    ws = new_id("ws")
    task = meta.put(Task(workspace_id=ws, key="ball", name="ball", success_criteria="in tray"))
    st = meta.put(Station(workspace_id=ws, name="sim6"))
    base, cand = _ck(meta, ws, task), _ck(meta, ws, task)
    _scene(monkeypatch)
    monkeypatch.setattr("rplat.station.loop.run_sim_session",
                        _recorded_trial(tmp_path, meta, ws, st.id, cand.id, write=write))
    plan, result, c = rnd.compare_step(SimpleNamespace(meta=meta, home=tmp_path), SimpleNamespace(role="follower"),
                                       station=st, baseline_id=base.id, candidate_id=cand.id, pairs=8, seed=100_000,
                                       episode_s=3.0, min_effect=0.3, workspace_id=ws, allow_fakes=True)
    trials = meta.find(Trial, plan_id=plan.id)
    assert len(trials) == 16 and all(t.success is None for t in trials)
    refused = rnd.refused_trials(meta, plan.id)
    assert set(refused) == {t.id for t in trials} and all(why in v for v in refused.values())
    assert len(meta.find(Event, type="trial_refused")) == 16
    assert (c.decision, c.exploratory, c.n_candidate) == ("continue", True, 0)
    assert meta.get(Comparison, c.id) == c and rnd.promotion_problem(c)
