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
