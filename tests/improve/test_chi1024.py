"""CHI-1024, notes from the A11 round 3 live lane, each red before its fix.

2. A check whose promotion was superseded (the station moved on to a newer promotion that runs) is not a critical
   ``restore_refused``: it records ``restore_superseded`` (info), naming the newer row and what the station runs.
3. Wording: a restored checkpoint found regressed later is ruled out (not "its known good baseline: nothing to
   check"); a regressed default whose restore was never attempted says so (not "could not be restored"); promoting
   a regressed current default names the regression (not "already the default").
4. A second yes on a spend request a job already used is refused by name, never recorded as approved.
"""
from __future__ import annotations

import pytest
import test_review_a11_r1 as r1
from a11_kit import estimate, people, policy
from test_review_a11_r1 import _check_c, _Platform, _seed_regression, _verdict, _Wiring

from rplat.improve.ledger import APPROVAL_EVENT, ApprovalRefused, Ledger, SignedInApprover, approve, request_approval
from rplat.improve.promote import (RESTORE_EVENT, RESTORE_REFUSED_EVENT, CheckRefused, PromotionRefused, history,
                                   promote, station_default)
from rplat.platform import Platform
from rplat.schema import Event, Station, new_id

SUPERSEDED = "restore_superseded"


@pytest.fixture
def abc(monkeypatch):
    """Round 1's fake store: promotions A, B, C (each the next one's baseline), B passed against A."""
    return r1.unit.__wrapped__(monkeypatch)


def _promote(meta, ws, ck):
    return promote(_Platform(meta), ck, member_id=new_id("mem"), workspace_id=ws, wiring=_Wiring(), allow_fakes=True)


def _superseded_during_restore(meta, ws, monkeypatch, ck, then=None):
    """Just before the next check's restore, a person promotes ``ck`` again. Returns the rows that promote wrote."""
    import rplat.improve.promote as mod

    real, rows = mod._restore, []

    def restore(platform, res, **k):
        rows.append(_promote(meta, ws, ck))
        if then is not None:
            then(rows[-1])
        return real(platform, res, **k)

    monkeypatch.setattr(mod, "_restore", restore)
    return rows


# ---------------------------------------------------------------- 2. superseded is not a critical alarm


def test_a_regression_on_a_superseded_promotion_is_not_a_critical_alarm(abc, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = abc
    rows = _superseded_during_restore(meta, ws, monkeypatch, ra.checkpoint_id)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    (newer,) = rows
    assert res.status == "regressed" and res.restored is None and res.restored_by is None
    assert meta.find(Event, type=RESTORE_REFUSED_EVENT) == [] and meta.find(Event, type=RESTORE_EVENT) == []
    ev = res.restore_event
    assert ev.type == SUPERSEDED and ev.severity == "info"
    assert ev.data["promotion_id"] == rc.id and ev.data["regressed_checkpoint_id"] == rc.checkpoint_id
    assert ev.data["superseded_by_promotion_id"] == newer.id
    assert ev.data["station_checkpoint_id"] == ra.checkpoint_id and ev.data["check_event_id"] == res.event.id
    assert any("moved on" in r and newer.id in r for r in res.reasons)
    assert not any("restore refused" in r for r in res.reasons)
    assert res.to_dict()["superseded_by_promotion_id"] == newer.id
    assert station_default(meta, ws, sta.id) == ra.checkpoint_id == meta.get(Station, sta.id).live_checkpoint_id


def test_a_superseding_row_that_cannot_run_is_still_the_critical_alarm(abc, monkeypatch):
    """Moved on, but to a row whose checkpoint is regressed too: the station has no runnable default, so a person
    must act. That stays ``restore_refused`` (critical)."""
    meta, ws, sta, (ra, rb, rc), task = abc
    _superseded_during_restore(meta, ws, monkeypatch, ra.checkpoint_id,
                               then=lambda row: _seed_regression(meta, ws, sta, row))
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert res.restore_event.type == RESTORE_REFUSED_EVENT and res.restore_event.severity == "critical"
    assert "moved on" in res.restore_event.data["reasons"][0]
    assert meta.find(Event, type=SUPERSEDED) == []
    with pytest.raises(PromotionRefused):
        station_default(meta, ws, sta.id)


def test_on_real_checkpoints_a_restore_overtaken_by_a_promotion_is_superseded(pair):
    """The live lane's case on a trained pair: the good checkpoint is promoted again while the worse one's check
    runs. The station runs the good one, correctly; no critical alarm."""
    import test_promote as tp

    p, pr = pair
    promote(p, pr.good, **tp.kw(pr))
    promote(p, pr.worse, **tp.kw(pr))
    meta, real, fired = p.meta, p.meta.put_if_unmoved, []

    def put_if_unmoved(rec, expect):
        from rplat.schema import Promotion

        if isinstance(rec, Promotion) and rec.action == "rollback" and not fired:
            fired.append(promote(Platform.ephemeral(pr.home), pr.good, **tp.kw(pr)))
        return real(rec, expect)

    meta.put_if_unmoved = put_if_unmoved
    res = check_regression_seeded(p, pr, tp)
    assert fired and res.restore_event.type == SUPERSEDED and res.restore_event.severity == "info"
    assert meta.find(Event, type=RESTORE_REFUSED_EVENT) == []
    assert station_default(meta, tp.WS, tp.station_of(p).id) == pr.good


def check_regression_seeded(p, pr, tp):
    from rplat.improve.promote import check_regression

    return check_regression(p, rule=tp.RULE, runner=tp.seeded(True), **tp.kw(pr))


# ---------------------------------------------------------------- 3. wording


def test_a_restored_checkpoint_found_regressed_later_is_ruled_out_not_known_good(abc, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = abc
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert res.restored.checkpoint_id == rb.checkpoint_id  # B restored
    _verdict(meta, ws, sta, rb, True)  # B's own promotion is then found regressed against A
    with pytest.raises(CheckRefused) as e:
        _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    msg = str(e.value)
    assert "known good" not in msg and "nothing to check" not in msg
    assert rb.checkpoint_id in msg and "ruled out" in msg and "starts are refused" in msg
    with pytest.raises(PromotionRefused, match="has a recorded regression"):
        station_default(meta, ws, sta.id)


def test_a_restore_that_was_never_attempted_is_not_called_a_failed_restore(abc):
    """The run that recorded C regressed stopped before its restore (kill -9): no restore was tried."""
    meta, ws, sta, (ra, rb, rc), task = abc
    ev = _verdict(meta, ws, sta, rc, True)
    with pytest.raises(PromotionRefused) as e:
        station_default(meta, ws, sta.id)
    msg = str(e.value)
    assert "could not be restored" not in msg
    assert rc.checkpoint_id in msg and ev.id in msg and "no restore of it is recorded" in msg
    assert "rplat promotion check" in msg


def test_a_refused_restore_still_says_the_last_good_one_could_not_be_restored(abc, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = abc
    _seed_regression(meta, ws, sta, ra)
    import rplat.improve.promote as mod

    real = mod._restore

    def restore(platform, res, **k):
        _seed_regression(meta, ws, sta, rb)
        return real(platform, res, **k)

    monkeypatch.setattr(mod, "_restore", restore)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    with pytest.raises(PromotionRefused) as e:
        station_default(meta, ws, sta.id)
    assert "could not be restored" in str(e.value) and res.restore_event.id in str(e.value)


def test_re_promoting_a_regressed_default_names_the_regression(abc):
    meta, ws, sta, (ra, rb, rc), task = abc
    ev = _verdict(meta, ws, sta, rc, True)
    with pytest.raises(PromotionRefused) as e:
        _promote(meta, ws, rc.checkpoint_id)
    msg = str(e.value)
    assert "already" not in msg and "has a recorded regression" in msg and ev.id in msg
    assert len(history(meta, ws, sta.id).rows) == 3


def test_re_promoting_a_clean_current_default_is_still_already_the_default(abc):
    meta, ws, sta, (ra, rb, rc), task = abc
    with pytest.raises(PromotionRefused, match="already station sim6's default"):
        _promote(meta, ws, rc.checkpoint_id)


# ---------------------------------------------------------------- 4. a used request takes no second yes


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    if request.param == "fake":
        from rplat.adapters.meta.fake import FakeMetaStore

        return FakeMetaStore()
    return Platform.ephemeral(tmp_path / "home").meta


def test_a_second_yes_on_a_used_request_is_refused_by_name(meta):
    ppl = people(meta)
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=ppl.agent_member)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    row = led.admit(estimate("7.50"), requested_by=ppl.agent_member, request=req, approval=yes)
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    assert e.value.code == "request_used" and req.id in str(e.value) and row.id in str(e.value)
    assert [a.id for a in meta.find(Event, type=APPROVAL_EVENT)] == [yes.id]


def test_a_yes_racing_the_job_that_uses_the_request_is_refused(meta):
    """Interleaving: the job is admitted on the first yes between the second yes's read of the ledger and its write.
    The write sees the ledger moved, reads again and refuses."""
    ppl = people(meta)
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=ppl.agent_member)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)

    class Racing(SignedInApprover):
        def approval(self, meta_, request):
            if not led.state().rows:
                led.admit(estimate("7.50"), requested_by=ppl.agent_member, request=req, approval=yes)
            return super().approval(meta_, request)

    with pytest.raises(ApprovalRefused) as e:
        approve(meta, Racing(ppl.access, ppl.alice), req.id, ppl.ws)
    assert e.value.code == "request_used"
    assert [a.id for a in meta.find(Event, type=APPROVAL_EVENT)] == [yes.id]


def test_an_unused_request_can_still_be_approved_again(meta):
    ppl = people(meta)
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=ppl.agent_member)
    approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    again = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    assert again.type == APPROVAL_EVENT


# ---------------------------------------------------------------- self-check (Grok) findings, red before the fix


def test_a_superseded_record_is_never_written_over_a_successor_found_regressed_meanwhile(abc, monkeypatch):
    """Interleaving: the restore decides "superseded" (the newer A row runs), then A's row is found regressed before
    the superseded event is written. The write is pinned to the history it decided on, so it reads again: the
    station now has nothing that runs, and that is the critical restore_refused."""
    meta, ws, sta, (ra, rb, rc), task = abc
    _superseded_during_restore(meta, ws, monkeypatch, ra.checkpoint_id)
    real, fired = meta.put_if_unmoved, []

    def put_if_unmoved(rec, expect):
        if getattr(rec, "type", None) == SUPERSEDED and not fired:
            fired.append(_seed_regression(meta, ws, sta, history(meta, ws, sta.id).current))
        return real(rec, expect)

    monkeypatch.setattr(meta, "put_if_unmoved", put_if_unmoved)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert fired and res.superseded_by is None and meta.find(Event, type=SUPERSEDED) == []
    assert res.restore_event.type == RESTORE_REFUSED_EVENT and res.restore_event.severity == "critical"
    with pytest.raises(PromotionRefused):
        station_default(meta, ws, sta.id)


@pytest.mark.parametrize("used_on_last_try", [False, True])
def test_a_yes_that_loses_every_try_is_named_for_what_is_true(meta, used_on_last_try):
    """Every write of the yes loses (the ledger keeps moving). The ledger still reads, so the refusal is not
    ``ledger_unreadable``: ``request_used`` if the job took the request meanwhile, else ``ledger_busy``."""
    from rplat.improve import ledger as mod
    from rplat.store.integrity import StaleVersion

    ppl = people(meta)
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=ppl.agent_member)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    real, tries = meta.put_if_unmoved, []

    def put_if_unmoved(rec, expect):
        if getattr(rec, "type", None) == APPROVAL_EVENT:
            tries.append(1)
            if used_on_last_try and len(tries) == mod._TRIES:
                led.admit(estimate("7.50"), requested_by=ppl.agent_member, request=req, approval=yes)
            raise StaleVersion("moved")
        return real(rec, expect)

    meta.put_if_unmoved = put_if_unmoved
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    assert len(tries) == mod._TRIES
    assert e.value.code == ("request_used" if used_on_last_try else "ledger_busy")
    assert [a.id for a in meta.find(Event, type=APPROVAL_EVENT)] == [yes.id]
