"""A11 round 1 review findings, each red before its fix.

1. The promoted checkpoint is what runs: a session started with no explicit policy runs the station's promoted
   checkpoint through A10's start verification, records that it came from the promotion, and is refused by name when
   there is none that can run. Never a fallback to the scripted policy or another checkpoint.
2. A checkpoint with any recorded regression is never a baseline or a restore target: the baseline, the verdicts it
   depends on and the commit are read and written under one lock.
"""

from __future__ import annotations

import json

import pytest
from _helpers.judge_kit import sim_truth_id
from a10_kit import WS, recipe_dict
from a11_kit import _measure
from typer.testing import CliRunner

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.cli import build_app
from rplat.data.session import SessionReader
from rplat.improve.checkpoint import CheckpointRefused, TrainRecipe, train_checkpoint
from rplat.improve.promote import (
    CHECK_EVENT,
    CheckRefused,
    PromotionRefused,
    RegressionRule,
    append_check,
    check_regression,
    history,
    promote,
    promotion_id,
    station_default,
)
from rplat.schema import Checkpoint, Event, Promotion, Station, Trial, new_id
from rplat.station.discovery import SimWiring
from rplat.station.executor import LoadRefused
from rplat.station.loop import run_sim_session

RULE = RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 1})


def kw(pr):
    return dict(member_id=pr.member, workspace_id=WS, allow_fakes=True)


def station_of(p):
    return next(s for s in p.meta.find(Station, name="sim6") if s.workspace_id == WS)


def tamper(p, ck_id):
    ck = p.meta.get(Checkpoint, ck_id)
    p.blob.put(ck.artifact_key, p.blob.get(ck.artifact_key)[:-1] + b"\x01")


def outcomes(baseline_only: bool, during=None):
    """Seeded trials: only the baseline succeeds (a regression), or every trial succeeds (a pass). ``during`` runs
    while the trials run, before the verdict is recorded."""

    def run(platform, plan, **k):
        base = min(plan.trials, key=lambda s: s.index).checkpoint_id
        out = [
            platform.meta.put(
                Trial(
                    workspace_id=plan.workspace_id,
                    plan_id=plan.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=(s.checkpoint_id == base) if baseline_only else True,
                    judge_id=sim_truth_id(platform.meta, plan.workspace_id),
                )
            )
            for s in plan.trials
        ]
        if during is not None:
            during()
        return out

    return run


def start(p, **k):
    return run_sim_session(
        p, SimWiring(), episodes=1, workspace_id=WS, sim_time=True, threaded=False, allow_fakes=True, episode_s=0.1, **k
    )


def loads(r):
    return [e["data"]["checkpoint_id"] for e in SessionReader(r.path).events() if e["type"] == "policy_load"]


def selected(p, session_id):
    return [e.data for e in p.meta.find(Event, type="policy_selected") if e.data.get("session_id") == session_id]


def sessions(p):
    d = p.home / "sessions"
    return sorted(d.iterdir()) if d.exists() else []


def third(p, pr):
    ck = train_checkpoint(
        p,
        revision_id=pr.revision,
        recipe=TrainRecipe.from_dict(recipe_dict(name="third", steps=7)),
        member_id=pr.member,
    ).checkpoint.id
    _measure(p, ck)
    return ck


# ---------------------------------------------------------------- 1. the promoted checkpoint is what runs


def test_a_start_with_no_policy_runs_the_promoted_checkpoint(pair):
    p, pr = pair
    rec = promote(p, pr.good, **kw(pr))
    r = start(p)
    assert r.stopped is None and r.episodes[0].ticks > 0
    assert r.checkpoint_id == pr.good and loads(r) == [pr.good]
    assert (r.selected_by, r.promotion_id) == ("promotion", rec.id)
    assert selected(p, r.session_id) == [
        {
            "session_id": r.session_id,
            "checkpoint_id": pr.good,
            "policy_adapter": p.meta.get(Checkpoint, pr.good).policy_adapter,
            "selected_by": "promotion",
            "promotion_id": rec.id,
            "runs": {"adapter": "in_process"},
        }
    ]


def test_a_start_after_a_restore_runs_the_restored_checkpoint(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    assert start(p).checkpoint_id == pr.worse
    res = check_regression(p, rule=RULE, runner=outcomes(baseline_only=True), **kw(pr))
    assert res.status == "regressed" and res.restored.checkpoint_id == pr.good
    r = start(p)
    assert r.checkpoint_id == pr.good and loads(r) == [pr.good]
    assert (r.selected_by, r.promotion_id) == ("promotion", res.restored.id)


def test_an_explicit_policy_still_wins_and_is_recorded_as_given(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    r = start(p, checkpoint_id=pr.worse)
    assert r.checkpoint_id == pr.worse and (r.selected_by, r.promotion_id) == ("explicit", None)
    assert selected(p, r.session_id)[0]["selected_by"] == "explicit"
    r = start(p, policy_name="scripted")
    assert r.checkpoint_id not in (pr.good, pr.worse) and r.selected_by == "explicit"
    assert p.meta.get(Checkpoint, r.checkpoint_id).policy_adapter == "scripted"


def test_a_start_with_nothing_promoted_is_refused_and_never_falls_back(pair):
    p, pr = pair
    before, picked = sessions(p), len(p.meta.find(Event, type="policy_selected"))
    with pytest.raises(LoadRefused, match="no promoted checkpoint"):
        start(p)
    assert sessions(p) == before and len(p.meta.find(Event, type="policy_selected")) == picked


def test_a_start_on_a_station_never_enrolled_is_refused_and_creates_nothing(tmp_path):
    from rplat.platform import Platform

    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(LoadRefused, match="no promoted checkpoint"):
        start(p)
    assert p.meta.find(Station) == [] and sessions(p) == []


def test_a_promoted_checkpoint_that_fails_verification_refuses_the_start_by_name(pair):
    p, pr = pair
    rec = promote(p, pr.good, **kw(pr))
    tamper(p, pr.good)
    before, picked = sessions(p), len(p.meta.find(Event, type="policy_selected"))
    with pytest.raises(CheckpointRefused, match=f"promoted checkpoint {pr.good} \\(promotion {rec.id}\\)"):
        start(p)
    assert sessions(p) == before and len(p.meta.find(Event, type="policy_selected")) == picked


def test_a_regressed_default_whose_restore_was_refused_refuses_the_start_and_clears_the_pointer(pair):
    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    res = check_regression(p, rule=RULE, runner=outcomes(True, during=lambda: tamper(p, pr.good)), **kw(pr))
    assert res.status == "regressed" and res.restored is None
    assert station_of(p).live_checkpoint_id is None
    with pytest.raises(LoadRefused, match="regressed and the last good one could not be restored"):
        start(p)


def test_a_stale_pointer_is_brought_in_line_or_the_start_is_refused(pair, monkeypatch):
    import rplat.improve.promote as mod

    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))

    def point_at(ck):
        st, v = p.meta.get_versioned(Station, station_of(p).id)
        p.meta.put_expecting(st.model_copy(update={"live_checkpoint_id": ck}), v)

    point_at(pr.good)  # a pointer left behind (PointerStale): the history says worse
    assert start(p).checkpoint_id == pr.worse and station_of(p).live_checkpoint_id == pr.worse
    point_at(pr.good)
    monkeypatch.setattr(mod, "_point_station", lambda *a, **k: False)
    with pytest.raises(LoadRefused, match=f"pointer names {pr.good} but its promotion history names {pr.worse}"):
        start(p)


def test_rplat_run_with_no_policy_runs_the_promoted_checkpoint(pair, monkeypatch):
    p, pr = pair
    monkeypatch.setenv("RPLAT_HOME", str(pr.home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    args = ["run", "--station", "sim6", "--episode-s", "0.2", "--json"]
    r = CliRunner().invoke(build_app(), args)
    assert r.exit_code == 2 and "no promoted checkpoint" in r.output
    rec = promote(p, pr.good, **kw(pr))
    r = CliRunner().invoke(build_app(), args)
    assert r.exit_code == 0, r.output
    out = json.loads(r.stdout)
    assert (out["checkpoint_id"], out["selected_by"], out["promotion_id"]) == (pr.good, "promotion", rec.id)


# ---------------------------------------------------------------- 2. no known-bad baseline or restore target


def test_concurrent_regression_cannot_leave_a_bad_baseline(pair):
    """A good; B passes; C is being promoted with B as its baseline when B's recheck regresses (and restoring A is
    refused, A tampered). C's append must see the verdict: its baseline is never B, so no later restore brings B
    back."""
    p, pr = pair
    c = third(p, pr)
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    assert check_regression(p, rule=RULE, runner=outcomes(False), **kw(pr)).status == "passed"
    real = p.meta.put_if_unmoved
    fired = []

    def put_if_unmoved(rec, expect):
        if isinstance(rec, Promotion) and rec.checkpoint_id == c and not fired:
            fired.append(
                check_regression(p, rule=RULE, runner=outcomes(True, during=lambda: tamper(p, pr.good)), **kw(pr))
            )
        return real(rec, expect)

    p.meta.put_if_unmoved = put_if_unmoved
    rec = promote(p, c, **kw(pr))
    assert fired[0].status == "regressed" and fired[0].restored is None
    assert rec.previous_checkpoint_id == pr.good != pr.worse
    res = check_regression(p, rule=RULE, runner=outcomes(True), **kw(pr))
    assert res.restored is None or res.restored.checkpoint_id != pr.worse
    rows = history(p.meta, WS, station_of(p).id).rows
    assert all(r.checkpoint_id != pr.worse for r in rows if r.action == "rollback")


def test_a_regression_recorded_after_a_promotion_is_never_restored_to(pair):
    """The other order: B's check is still running when C lands with B as its baseline; B's verdict (regressed)
    lands after. C's check then compares against A, and its restore brings back A, never B."""
    p, pr = pair
    c = third(p, pr)
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    assert check_regression(p, rule=RULE, runner=outcomes(False), **kw(pr)).status == "passed"
    landed = []
    late = check_regression(
        p, rule=RULE, runner=outcomes(True, during=lambda: landed.append(promote(p, c, **kw(pr)))), **kw(pr)
    )
    assert landed[0].previous_checkpoint_id == pr.worse  # B was clean when C landed
    assert late.status == "regressed" and late.restored is None  # C landed meanwhile: nothing restored over it
    assert late.restore_event.type == "restore_superseded"  # the station runs C correctly: no alarm (CHI-1024)
    res = check_regression(p, rule=RULE, runner=outcomes(True), **kw(pr))
    assert res.baseline_id == pr.good and res.event.data["recorded_baseline_id"] == pr.worse
    assert res.status == "regressed" and res.restored.checkpoint_id == pr.good
    assert res.restore_event.data["to_checkpoint_id"] == pr.good == res.to_dict()["restored_checkpoint_id"]
    assert start(p).checkpoint_id == pr.good


class _Platform:
    def __init__(self, meta):
        self.meta, self.home = meta, "/nonexistent-a11-home"


class _Wiring:
    station, role = "sim6", "follower"


def _rows(meta, ws, cks):
    sta = meta.put(Station(workspace_id=ws, name="sim6"))
    prev, out = None, []
    for i, ck in enumerate(cks):
        out.append(
            meta.put(
                Promotion(
                    id=promotion_id(ws, sta.id, i),
                    workspace_id=ws,
                    station_id=sta.id,
                    checkpoint_id=ck,
                    previous_checkpoint_id=prev,
                    approved_by=new_id("mem"),
                    action="promote",
                )
            )
        )
        prev = ck
    return sta, out


def _verdict(meta, ws, sta, row, regressed):
    """A verdict on ``row`` against its recorded baseline, written by the one verdict writer."""
    return append_check(
        meta,
        workspace_id=ws,
        station_id=sta.id,
        data={
            "promotion_id": row.id,
            "checkpoint_id": row.checkpoint_id,
            "baseline_id": row.previous_checkpoint_id,
            "regressed": regressed,
            "reasons": ["x"],
        },
    )


def _seed_regression(meta, ws, sta, row):
    """A recorded regression on ``row``, stored as given (a starting point has no baseline, so no check could judge
    it): the state the no-clean-target paths must handle, however it arose."""
    from rplat.improve.promote import check_id

    h = history(meta, ws, sta.id)
    return meta.put_if_unmoved(
        Event(
            id=check_id(ws, sta.id, len(h.checks)),
            workspace_id=ws,
            station_id=sta.id,
            type=CHECK_EVENT,
            severity="warn",
            data={"promotion_id": row.id, "checkpoint_id": row.checkpoint_id, "regressed": True, "reasons": ["seeded"]},
        ),
        h.versions,
    )


@pytest.fixture
def unit(monkeypatch):
    """A fake store with promotions A, B, C (each the next one's baseline), B passed; verification and the
    station's start pose stubbed (the trials are seeded)."""
    import rplat.improve.promote as mod

    monkeypatch.setattr(mod, "verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_start_pose", lambda *a, **k: [0.0] * 6)
    monkeypatch.setattr("rplat.station.snapshot.current_snapshot", lambda *a, **k: object())
    from rplat.station.loop import ensure_task

    meta = FakeMetaStore()
    ws = new_id("ws")
    task = ensure_task(meta, ws)
    sta, rows = _rows(meta, ws, [new_id("ck") for _ in range(3)])
    _verdict(meta, ws, sta, rows[1], False)
    return meta, ws, sta, rows, task


def test_no_clean_restore_target_leaves_no_runnable_default(unit, monkeypatch):
    """A has a recorded regression; C's regression against clean B commits, and B is found regressed before C's
    restore. There is nothing clean to restore, so the restore is refused and the station has no runnable default
    (never a known-bad one)."""
    import rplat.improve.promote as mod

    meta, ws, sta, (ra, rb, rc), task = unit
    _seed_regression(meta, ws, sta, ra)
    real = mod._restore

    def restore(platform, res, **k):
        _seed_regression(meta, ws, sta, rb)
        return real(platform, res, **k)

    monkeypatch.setattr(mod, "_restore", restore)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert res.status == "regressed" and res.restored is None
    assert "no clean checkpoint to restore" in res.restore_event.data["reasons"][0]
    assert [r.action for r in history(meta, ws, sta.id).rows] == ["promote"] * 3
    with pytest.raises(PromotionRefused, match="could not be restored"):
        station_default(meta, ws, sta.id)
    assert meta.get(Station, sta.id).live_checkpoint_id is None


def test_a_pass_against_a_baseline_found_regressed_meanwhile_decides_nothing(unit, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = unit
    res = _check_c(
        meta, ws, sta, task, monkeypatch, during=lambda: _verdict(meta, ws, sta, rb, True), baseline_only=False
    )
    assert res.status == "incomplete" and res.event.data["regressed"] is None
    assert any("decides nothing" in r for r in res.reasons)


def test_a_check_with_no_clean_baseline_is_refused(unit, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = unit
    _seed_regression(meta, ws, sta, ra)
    _seed_regression(meta, ws, sta, rb)
    with pytest.raises(CheckRefused, match="no earlier checkpoint on the station is clean"):
        _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)


def test_a_check_written_outside_its_sequence_refuses_the_history(unit):
    meta, ws, sta, rows, task = unit
    meta.put(
        Event(
            workspace_id=ws,
            station_id=sta.id,
            type=CHECK_EVENT,
            data={"promotion_id": rows[1].id, "regressed": False, "reasons": ["x"]},
        )
    )
    with pytest.raises(PromotionRefused, match="not in its regression check sequence"):
        history(meta, ws, sta.id)


def _check_c(meta, ws, sta, task, monkeypatch, *, during, baseline_only):
    """Run the regression check on C with seeded trials; the candidate's checkpoint record is stubbed to name
    ``task`` (no trained artifact in a fake store)."""
    real_get = meta.get

    class _Ck:
        task_id = task.id

    def get(cls, id_):
        if cls is Checkpoint:
            return _Ck
        return real_get(cls, id_)

    monkeypatch.setattr(meta, "get", get)
    return check_regression(
        _Platform(meta),
        member_id=new_id("mem"),
        workspace_id=ws,
        rule=RULE,
        wiring=_Wiring(),
        allow_fakes=True,
        runner=outcomes(baseline_only, during=during),
    )


# ---------------------------------------------------------------- live lane: a run stopped part way (kill -9)


class Killed(BaseException):
    """Stands in for kill -9: nothing after it runs, no handler catches it."""


def test_a_run_stopped_after_its_rollback_row_never_leaves_the_regressed_checkpoint_running(pair, monkeypatch):
    import rplat.improve.promote as mod

    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    real_commit = mod._commit

    def commit(platform, **k):
        if k["action"] == "rollback":
            monkeypatch.setattr(mod, "_point_station", lambda *a, **kk: (_ for _ in ()).throw(Killed()))
        return real_commit(platform, **k)

    monkeypatch.setattr(mod, "_commit", commit)
    with pytest.raises(Killed):
        check_regression(p, rule=RULE, runner=outcomes(True), **kw(pr))
    monkeypatch.undo()
    st = station_of(p)
    rows = history(p.meta, WS, st.id).rows
    assert rows[-1].action == "rollback" and st.live_checkpoint_id == pr.worse  # the state the kill leaves
    assert p.meta.find(Event, type="promotion_restored") == []
    r = start(p)  # the history decides; the pointer and the log are brought in line first
    assert r.checkpoint_id == pr.good and loads(r) == [pr.good] and r.promotion_id == rows[-1].id
    assert station_of(p).live_checkpoint_id == pr.good
    (logged,) = p.meta.find(Event, type="promotion_restored")
    assert logged.data["to_checkpoint_id"] == pr.good and logged.data["recovered"] is True
    assert logged.data["restore_promotion_id"] == rows[-1].id and logged.data["check_event_id"]


def test_a_run_stopped_after_its_verdict_refuses_starts_and_a_recheck_restores_without_trials(pair, monkeypatch):
    import rplat.improve.promote as mod

    p, pr = pair
    promote(p, pr.good, **kw(pr))
    promote(p, pr.worse, **kw(pr))
    monkeypatch.setattr(mod, "_restore", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        check_regression(p, rule=RULE, runner=outcomes(True), **kw(pr))
    monkeypatch.undo()
    assert station_of(p).live_checkpoint_id == pr.worse  # the state the kill leaves
    with pytest.raises(LoadRefused, match="no restore of it is recorded"):  # never tried: not "could not be restored"
        start(p)
    assert station_of(p).live_checkpoint_id is None  # the start's reconcile cleared it

    def no_trials(*a, **k):
        raise AssertionError("the verdict is recorded: no trials run again")

    res = check_regression(p, rule=RULE, runner=no_trials, **kw(pr))
    assert res.status == "regressed" and res.restored.checkpoint_id == pr.good
    assert any("already recorded" in r for r in res.reasons)
    assert start(p).checkpoint_id == pr.good and station_of(p).live_checkpoint_id == pr.good


def test_a_run_stopped_after_its_promote_row_starts_the_promoted_checkpoint(pair, monkeypatch):
    import rplat.improve.promote as mod

    p, pr = pair
    promote(p, pr.good, **kw(pr))
    monkeypatch.setattr(mod, "_point_station", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        promote(p, pr.worse, **kw(pr))
    monkeypatch.undo()
    assert station_of(p).live_checkpoint_id == pr.good
    assert start(p).checkpoint_id == pr.worse and station_of(p).live_checkpoint_id == pr.worse


# ---------------------------------------------------------------- live lane: A10 verification binds every setting


def _edit_record(home, kind, rid, change):
    import sqlite3

    db = sqlite3.connect(home / "meta.db")
    body = json.loads(db.execute("select body from records where kind=? and id=?", (kind, rid)).fetchone()[0])
    change(body)
    db.execute("update records set body=? where kind=? and id=?", (json.dumps(body), kind, rid))
    db.commit()
    db.close()


@pytest.mark.parametrize(
    "what",
    ["no_op", "steps_per_call", "horizon", "rate_hz", "recipe_sha256", "norm_stats_episode_ids", "norm_stats_names"],
)
def test_an_edited_checkpoint_or_norm_stats_record_is_refused_by_name(pair, what):
    from rplat.platform import Platform

    p, pr = pair
    ck = p.meta.get(Checkpoint, pr.good)
    ns_id = ck.execution.norm_stats_id

    def ex(f):
        return lambda b: f(b["execution"])

    edits = {
        "no_op": ("checkpoint", pr.good, ex(lambda e: e["extra"].update(seed=e["extra"]["seed"]))),
        "steps_per_call": ("checkpoint", pr.good, ex(lambda e: e.update(steps_per_call=3))),
        "horizon": ("checkpoint", pr.good, ex(lambda e: e.update(horizon=e["horizon"] + 1))),
        "rate_hz": ("checkpoint", pr.good, ex(lambda e: e["extra"].update(rate_hz=60.0))),
        "recipe_sha256": ("checkpoint", pr.good, ex(lambda e: e["extra"].update(recipe_sha256="0" * 64))),
        "norm_stats_episode_ids": ("norm_stats", ns_id, lambda b: b.update(episode_ids=b["episode_ids"][:-1])),
        "norm_stats_names": ("norm_stats", ns_id, lambda b: b.update(names=list(reversed(b["names"])))),
    }
    kind, rid, change = edits[what]
    if what == "no_op":  # a record rewritten unchanged still opens: the binding is not a blanket refusal
        _edit_record(pr.home, kind, rid, change)
        assert start(Platform.ephemeral(pr.home), checkpoint_id=pr.good).checkpoint_id == pr.good
        return
    _edit_record(pr.home, kind, rid, change)
    q = Platform.ephemeral(pr.home)
    word = "norm stats" if kind == "norm_stats" else "execution settings are not the ones it was recorded with"
    with pytest.raises(PromotionRefused, match=word):
        promote(q, pr.good, **kw(pr))
    with pytest.raises(CheckpointRefused, match=word):
        start(q, checkpoint_id=pr.good)


# ---------------------------------------------------------------- live lane: money


def test_a_second_yes_to_a_used_request_does_not_run_the_job_again(trained):
    from a11_kit import estimate, people, policy

    from rplat.improve.ladder import RUNGS
    from rplat.improve.ledger import SignedInApprover, approve
    from rplat.improve.queue import JobRefused, submit
    from rplat.improve.recipe import RecipeConfig
    from rplat.schema import TrainingJob

    p = trained.platform
    ppl = people(p.meta, WS)
    d = dict(RUNGS[0].default_recipe)
    d["train"] = {**d["train"], "steps": 20}
    cfg = RecipeConfig.from_dict(d)
    k = dict(
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(cap="50.00", ask="5.00"),
        quote=estimate("7.50", provider="local"),
    )
    from rplat.improve.ledger import ApprovalNeeded

    with pytest.raises(ApprovalNeeded) as e:
        submit(p, cfg, **k)
    req = e.value.request_id
    approve(p.meta, SignedInApprover(ppl.access, ppl.alice), req, WS)
    assert submit(p, cfg, request_id=req, **k).status == "succeeded"
    jobs = len(p.meta.find(TrainingJob))
    from rplat.improve.ledger import ApprovalRefused

    with pytest.raises(ApprovalRefused, match="request_used"):  # CHI-1024: a second yes is refused, not recorded
        approve(p.meta, SignedInApprover(ppl.access, ppl.alice), req, WS)  # the same person says yes again
    with pytest.raises(JobRefused, match="was already used by another job"):  # the one yes there is, used
        submit(p, cfg, request_id=req, **k)
    assert len(p.meta.find(TrainingJob)) == jobs


@pytest.mark.parametrize(
    "v", ["1E+30", "9" * 40, "1E+2", "1_000", "١٢", "-0", "+1", "1.", ".5", "0x10", "1,00", " 1 2 "]
)
def test_money_is_plain_digits_only_and_never_crashes(v):
    from rplat.improve.ledger import money

    with pytest.raises(ValueError):
        money(v, "x")


@pytest.mark.parametrize("v", ["1E+30", "9" * 40])
def test_a_huge_cap_is_a_named_problem_and_free_jobs_still_run(v):
    from decimal import Decimal

    from rplat.improve.ledger import Estimate, Ledger, SpendPolicy, SpendRefused, money

    pol = SpendPolicy.from_dict({"total_cap": v}, "test")
    assert pol.problems and "plain digits" in pol.problems[0]
    led = Ledger(FakeMetaStore(), WS, pol)
    assert led.admit(Estimate(Decimal("0"), "USD", "local", "local job", "free"), requested_by=new_id("mem"))
    with pytest.raises(SpendRefused, match="paid job refused"):
        led.admit(Estimate(money("1.00", "x"), "USD", "local", "local job", "test"), requested_by=new_id("mem"))
    with pytest.raises(ValueError):
        Estimate(Decimal(v), "USD", "local", "local job", "test")
