"""C02 final fix: a ``restore_intent`` describes only the rollback row its own ``restore_to`` wrote. One whose
restore was refused, or stopped before its row, never labels a later A11 restore of the same shape, and a
``restore_to`` whose intent another writer voided refuses by name instead of writing the row."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rplat.improve import promote as pm
from rplat.improve.checkpoint import CheckpointRefused
from rplat.platform import Platform
from rplat.schema import Event, Promotion, Station, new_id


class Stop(BaseException):
    pass


@pytest.fixture
def regressed(tmp_path):
    """A station whose newest row promoted ``candidate`` over ``good``, with a recorded regression of it."""
    p = Platform.ephemeral(tmp_path / "home")
    ws, member = new_id("ws"), new_id("mem")
    good, candidate, comp = new_id("ck"), new_id("ck"), new_id("cmp")
    s = p.meta.put(Station(workspace_id=ws, name="fake", live_checkpoint_id=candidate))
    p.meta.put(
        Promotion(
            id=pm.promotion_id(ws, s.id, 0), workspace_id=ws, station_id=s.id, checkpoint_id=good, approved_by=member
        )
    )
    r1 = p.meta.put(
        Promotion(
            id=pm.promotion_id(ws, s.id, 1),
            workspace_id=ws,
            station_id=s.id,
            checkpoint_id=candidate,
            previous_checkpoint_id=good,
            approved_by=member,
        )
    )
    v = p.meta.put(
        Event(
            id=pm.check_id(ws, s.id, 0),
            workspace_id=ws,
            station_id=s.id,
            type=pm.CHECK_EVENT,
            data={
                "promotion_id": r1.id,
                "checkpoint_id": candidate,
                "baseline_id": good,
                "comparison_id": comp,
                "regressed": True,
                "reasons": ["real regression"],
            },
        )
    )
    return SimpleNamespace(p=p, ws=ws, member=member, good=good, candidate=candidate, comp=comp, s=s, r1=r1, v=v)


def manual_restore(f):
    return pm.restore_to(
        f.p,
        f.good,
        station="fake",
        member_id=f.member,
        workspace_id=f.ws,
        replacing=f.candidate,
        expect_rows=2,
        reason="ABANDONED MANUAL REQUEST",
        comparison_id=f.comp,
        check_event_id=f.v.id,
    )


def a11_restore_killed_before_its_log(f):
    res = SimpleNamespace(
        reasons=["real regression"],
        promotion_id=f.r1.id,
        checkpoint_id=f.candidate,
        baseline_id=f.good,
        event=f.v,
        comparison=SimpleNamespace(id=f.comp),
    )
    with (
        patch.object(pm, "verify_for_station", return_value=None),
        patch.object(pm, "_log_restore", side_effect=Stop()),
        pytest.raises(Stop),
    ):
        pm._restore(f.p, res, station=f.s, workspace_id=f.ws, member_id=f.member, wiring=None, allow_fakes=True)


@pytest.mark.parametrize("how", ["refused", "stopped"])
def test_an_abandoned_restore_intent_never_labels_a_later_a11_restore(regressed, how):
    f = regressed
    if how == "refused":  # its restore was refused: the intent is voided on the way out
        with (
            patch.object(pm, "verify_for_station", side_effect=CheckpointRefused(["temporary failure"])),
            pytest.raises(pm.PromotionRefused),
        ):
            manual_restore(f)
    else:  # stopped after its intent, before its row (a kill): A11 voids it before taking the row
        with patch.object(pm, "verify_for_station", side_effect=Stop()), pytest.raises(Stop):
            manual_restore(f)
    a11_restore_killed_before_its_log(f)
    row = pm.history(f.p.meta, f.ws, f.s.id).current
    assert row.action == "rollback" and row.id == pm.promotion_id(f.ws, f.s.id, 2)
    assert pm.restore_intents(f.p.meta, f.ws, row) == []  # A11's own restore, never a caller's choice
    pm.reconcile(f.p.meta, f.s, f.ws)
    log = f.p.meta.get(Event, pm.restore_event_id(f.ws, row.id))
    assert log.data["reason"] == "real regression" and "intent_id" not in log.data
    assert log.data["baseline_id"] == f.good and log.data["regressed_promotion_id"] == f.r1.id
    assert log.data["check_event_id"] == f.v.id and log.data["recovered"] is True
    (iid,) = pm._slot_intents(f.p.meta, f.ws, row.id)
    assert f.p.meta.try_get(Event, pm._void_id(f.ws, iid)) is not None  # the abandoned intent is void


def test_a_restore_to_whose_intent_was_voided_refuses_and_writes_no_row(regressed):
    f = regressed
    slot = pm.promotion_id(f.ws, f.s.id, 2)

    def another_writer_takes_the_row(platform, ck, *, station, **kw):  # A11 voids it, then stops before its row
        for i in pm._slot_intents(platform.meta, f.ws, slot):
            assert pm._void_intent(
                platform.meta,
                workspace_id=f.ws,
                station_id=station.id,
                intent_id=i,
                slot=slot,
                why="seeded: another rollback is writing the row",
                row_free=True,
            )

    with (
        patch.object(pm, "verify_for_station", side_effect=another_writer_takes_the_row),
        pytest.raises(pm.PromotionRefused, match="voided by another writer"),
    ):
        manual_restore(f)
    assert len(pm.history(f.p.meta, f.ws, f.s.id).rows) == 2
    with patch.object(pm, "verify_for_station", return_value=None):  # tried again: a fresh intent, its own row
        row = manual_restore(f)
    assert row.id == slot and [e.id for e in pm.restore_intents(f.p.meta, f.ws, row)] == [
        pm.restore_intent_id(f.ws, slot, 1)
    ]
    log = f.p.meta.get(Event, pm.restore_event_id(f.ws, row.id))
    assert log.data["reason"] == "ABANDONED MANUAL REQUEST" and log.data["intent_id"] == pm.restore_intent_id(
        f.ws, slot, 1
    )
