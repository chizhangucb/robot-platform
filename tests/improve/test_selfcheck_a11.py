"""A11 self-check findings (Grok pass and checklist), each red before its fix."""

from __future__ import annotations


import pytest
from _helpers.judge_kit import sim_truth_id
from a11_kit import estimate, people, policy

from rplat.adapters.meta.fake import FakeMetaStore
from rplat.improve.checkpoint import CheckpointRefused
from rplat.improve.ladder import RUNGS
from rplat.improve.ledger import Ledger, SignedInApprover, SpendRefused, approve, request_approval
from rplat.improve.preflight import Preflight
from rplat.improve.promote import (
    PointerStale,
    PromotionRefused,
    RegressionRule,
    append_check,
    check_regression,
    history,
    promote,
    promotion_id,
    station_default,
)
from rplat.improve.queue import JobRefused, submit
from rplat.improve.recipe import RecipeConfig
from rplat.schema import Comparison, Event, Member, Promotion, Station, new_id
from rplat.store.integrity import StaleVersion


class _Platform:
    def __init__(self, meta):
        self.meta, self.home = meta, "/nonexistent-a11-home"


class _Wiring:
    station, role = "sim6", "follower"


def _ok_preflight(*a, **k):
    pf = Preflight()
    pf.add("recipe", True, "stub")
    pf.estimate = estimate("0", provider="local", resource="local job")
    return pf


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


def _check(meta, ws, sta, pid, regressed, seconds):
    """A check verdict against the promotion's recorded baseline, appended as the station's next check
    (``seconds`` only orders the calls in the tests)."""
    return append_check(
        meta,
        workspace_id=ws,
        station_id=sta.id,
        data={
            "promotion_id": pid,
            "baseline_id": meta.get(Promotion, pid).previous_checkpoint_id,
            "regressed": regressed,
            "reasons": ["x"],
        },
    )


# ---------------------------------------------------------------- spend


def test_a_job_that_cannot_fit_the_cap_is_refused_before_anyone_is_asked(monkeypatch):
    import rplat.improve.queue as queue

    monkeypatch.setattr(queue, "preflight", _ok_preflight)
    meta = FakeMetaStore()
    ws = new_id("ws")
    with pytest.raises(JobRefused, match="would pass the cap"):
        submit(
            _Platform(meta),
            RecipeConfig.from_dict(dict(RUNGS[0].default_recipe)),
            revision_id=new_id("ds"),
            member_id=new_id("mem"),
            workspace_id=ws,
            policy=policy(cap="10.00", ask="5.00"),
            quote=estimate("50.00", provider="local"),
            train=lambda **k: None,
        )
    assert meta.find(Event, type="spend_approval_requested") == []


def test_a_removal_committed_on_the_membership_log_and_not_applied_is_no_longer_a_yes():
    from rplat.api.membership_log import Plan, WorkspaceLog

    meta = FakeMetaStore()
    ppl = people(meta)
    est = estimate("7.50")
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, est, requested_by=ppl.agent_member)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    log = WorkspaceLog(meta)
    v = log.head(ppl.ws)
    cur, ver = meta.get_versioned(Member, ppl.alice_member)
    plan = Plan("remove_member")
    plan.set(cur, ver, login_subject=None)
    assert log.commit(ppl.ws, v, plan)
    assert meta.get(Member, ppl.alice_member).login_subject is not None  # committed, not applied yet
    with pytest.raises(SpendRefused, match="no longer signed in"):
        led.admit(est, requested_by=ppl.agent_member, request=req, approval=yes)
    assert led.state().rows == []


@pytest.mark.parametrize("change", ["member", "log"])
def test_a_yes_withdrawn_between_the_check_and_the_append_does_not_admit(change):
    """Interleaving: the approver is removed after admission checked the yes and before the row is written. The
    append pins the approver's membership, so it fails, reads again and refuses."""
    from rplat.api.membership_log import Plan, WorkspaceLog

    meta = FakeMetaStore()
    ppl = people(meta)
    est = estimate("7.50")
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, est, requested_by=ppl.agent_member)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    done = []

    def remove():
        if done:
            return
        done.append(1)
        if change == "member":
            meta.update(Member, ppl.alice_member, login_subject=None)
        else:
            log = WorkspaceLog(meta)
            v = log.head(ppl.ws)
            cur, ver = meta.get_versioned(Member, ppl.alice_member)
            plan = Plan("remove_member")
            plan.set(cur, ver, login_subject=None)
            assert log.commit(ppl.ws, v, plan)

    led._before_commit = remove
    with pytest.raises(SpendRefused, match="no longer signed in"):
        led.admit(est, requested_by=ppl.agent_member, request=req, approval=yes)
    assert led.state().rows == []


# ---------------------------------------------------------------- promotion


def test_a_promotion_that_later_regressed_is_not_the_last_good_checkpoint():
    meta = FakeMetaStore()
    ws = new_id("ws")
    a, b = new_id("ck"), new_id("ck")
    sta, (_, rb) = _rows(meta, ws, [a, b])
    _check(meta, ws, sta, rb.id, False, 0)
    _check(meta, ws, sta, rb.id, True, 1)
    h = history(meta, ws, sta.id)
    assert not h.is_good(1) and h.last_good() == a


def test_an_incomplete_recheck_never_clears_a_regression():
    meta = FakeMetaStore()
    ws = new_id("ws")
    sta, (_, rb) = _rows(meta, ws, [new_id("ck"), new_id("ck")])
    _check(meta, ws, sta, rb.id, True, 0)
    _check(meta, ws, sta, rb.id, None, 1)
    with pytest.raises(PromotionRefused, match="no restore of it is recorded"):  # none tried (CHI-1024 wording)
        station_default(meta, ws, sta.id)


def test_a_promoted_checkpoint_that_fails_verification_is_regressed_even_if_the_baseline_fails_too(monkeypatch):
    import rplat.improve.promote as mod

    def refuse(*a, **k):
        raise CheckpointRefused(["sha256 does not match"])

    monkeypatch.setattr(mod, "verify_for_station", refuse)
    meta = FakeMetaStore()
    ws = new_id("ws")
    sta, _ = _rows(meta, ws, [new_id("ck"), new_id("ck")])
    res = check_regression(
        _Platform(meta),
        member_id=new_id("mem"),
        workspace_id=ws,
        rule=RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 2}),
        wiring=_Wiring(),
        allow_fakes=True,
        runner=lambda *a, **k: [],
    )
    assert res.status == "regressed" and res.restored is None
    with pytest.raises(PromotionRefused, match="could not be restored"):
        station_default(meta, ws, sta.id)


def test_promote_never_reports_done_when_the_station_pointer_did_not_move(monkeypatch):
    import rplat.improve.promote as mod

    monkeypatch.setattr(mod, "verify_for_station", lambda *a, **k: None)
    meta = FakeMetaStore()
    ws = new_id("ws")
    meta.put(Station(workspace_id=ws, name="sim6"))
    real = meta.put_expecting

    def stuck(record, version):
        if isinstance(record, Station):
            raise StaleVersion("the station row kept moving")
        return real(record, version)

    meta.put_expecting = stuck
    with pytest.raises(PointerStale, match="was not updated") as e:
        promote(
            _Platform(meta), new_id("ck"), member_id=new_id("mem"), workspace_id=ws, wiring=_Wiring(), allow_fakes=True
        )
    assert e.value.record.action == "promote"


def test_a_drop_of_exactly_max_drop_is_not_a_regression(monkeypatch):
    """Baseline 0.8, candidate 0.7, max_drop 0.1: 0.8 - 0.7 in floats is 0.10000000000000009."""
    import rplat.improve.promote as mod

    monkeypatch.setattr(mod, "verify_for_station", lambda *a, **k: None)
    meta = FakeMetaStore()
    ws = new_id("ws")
    _rows(meta, ws, [new_id("ck"), new_id("ck")])
    _, task = _task(meta, ws)

    class R:
        pairs_pending, pairs_excluded, pairs_planned = 0, 0, 10

        class pairs:
            n = 10

    def fake_compare(plan, trials, a, b, **kw):
        return R

    def fake_save(meta_, r):
        return Comparison(
            workspace_id=ws,
            plan_id=new_id("tp"),
            baseline_id=a_id[0],
            candidate_id=b_id[0],
            n_baseline=10,
            n_candidate=10,
            p_baseline=0.8,
            p_candidate=0.7,
            ci_diff=(-0.4, 0.2),
            p_value=0.5,
            decision="no_difference",
        )

    a_id, b_id = [None], [None]
    monkeypatch.setattr("rplat.eval.compare.compare", fake_compare)
    monkeypatch.setattr("rplat.eval.compare.save_comparison", fake_save)
    monkeypatch.setattr("rplat.eval.plan.freeze", lambda meta_, plan: plan)
    monkeypatch.setattr(mod, "_start_pose", lambda snap, role: [0.0] * 6)
    monkeypatch.setattr("rplat.station.snapshot.current_snapshot", lambda meta_, st: object())
    h = history(meta, ws, meta.find(Station)[0].id)
    a_id[0], b_id[0] = h.rows[0].checkpoint_id, h.rows[1].checkpoint_id
    monkeypatch.setattr(meta, "get", _get_with_checkpoint(meta, task))
    res = check_regression(
        _Platform(meta),
        member_id=new_id("mem"),
        workspace_id=ws,
        rule=RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 10}),
        wiring=_Wiring(),
        allow_fakes=True,
        runner=lambda *a, **k: [],
    )
    assert res.status == "passed" and res.drop == pytest.approx(0.1)


def _task(meta, ws):
    from rplat.station.loop import ensure_task

    t = ensure_task(meta, ws)
    return ws, t


def _get_with_checkpoint(meta, task):
    """``meta.get`` that answers any checkpoint id with a stand-in naming ``task`` (the check reads only its task)."""
    from rplat.schema import Checkpoint

    real = meta.get

    class _Ck:
        task_id = task.id

    def get(cls, id_):
        if cls is Checkpoint:
            return _Ck
        return real(cls, id_)

    return get


def test_a_restore_whose_station_pointer_is_stale_is_still_logged_as_restored(pair, monkeypatch):
    """The rollback row landed: the check must not crash between the row and its restore event."""
    from a10_kit import WS as LOCAL

    import rplat.improve.promote as mod

    p, pr = pair
    kw = dict(member_id=pr.member, workspace_id=LOCAL, allow_fakes=True)
    promote(p, pr.good, **kw)
    promote(p, pr.worse, **kw)
    monkeypatch.setattr(mod, "_point_station", lambda *a, **k: False)

    def run(platform, plan, **k):
        from rplat.schema import Trial

        base = min(plan.trials, key=lambda s: s.index).checkpoint_id
        return [
            platform.meta.put(
                Trial(
                    workspace_id=plan.workspace_id,
                    plan_id=plan.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    success=s.checkpoint_id == base,
                    judge_id=sim_truth_id(platform.meta, plan.workspace_id),
                )
            )
            for s in plan.trials
        ]

    res = check_regression(
        p, rule=RegressionRule.from_dict({"metric": "success_rate", "max_drop": 0.1, "pairs": 4}), runner=run, **kw
    )
    assert res.restored is not None and res.restore_event.type == "promotion_restored"
    assert any("was not updated" in r for r in res.reasons)
    assert station_default(p.meta, LOCAL, res.station_id) == pr.good
