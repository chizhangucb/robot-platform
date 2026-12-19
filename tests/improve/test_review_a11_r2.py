"""A11 round 2 review finding, red before its fix.

A verdict of either outcome is decisive only if its baseline was still eligible (the checkpoint of a good promotion
before the checked one, with no recorded regression) at the moment the verdict commits, checked in the same atomic
step as the append. If not, it is saved as incomplete naming the baseline that went bad: no restore or exclusion
follows from it, and the checkpoint can be checked again against an eligible baseline. Both orders of the race:
the baseline's regression lands before the verdict commits (undecided), or after it (the verdict stands, and the
restore still never brings the bad baseline back).
"""

from __future__ import annotations

import pytest
import test_review_a11_r1 as r1
from test_review_a11_r1 import RULE, _check_c, _Platform, _verdict, _Wiring

from rplat.improve.checkpoint import CheckpointRefused
from rplat.improve.promote import (
    RESTORE_EVENT,
    RESTORE_REFUSED_EVENT,
    CheckRefused,
    PromotionRefused,
    append_check,
    check_regression,
    history,
    promote,
    reconcile,
    station_default,
)
from rplat.schema import Event, Station, new_id


@pytest.fixture
def abc(monkeypatch):
    """Round 1's fake store: promotions A, B, C (each the next one's baseline), B passed against A."""
    return r1.unit.__wrapped__(monkeypatch)


def _no_trials(*a, **k):
    raise AssertionError("the verdict is recorded: no trials run again")


def _restores(meta):
    return meta.find(Event, type=RESTORE_EVENT) + meta.find(Event, type=RESTORE_REFUSED_EVENT)


def _assert_undecided(meta, ws, sta, res, ra, rb, rc):
    """C's verdict was against B after B went bad: saved incomplete, naming B; nothing restored or excluded."""
    assert res.status == "incomplete" and res.restored is None and res.restore_event is None
    assert res.event.data["regressed"] is None and res.event.data["ineligible_baseline_id"] == rb.checkpoint_id
    assert any(rb.checkpoint_id in r and "decides nothing" in r for r in res.reasons)
    h = history(meta, ws, sta.id)
    assert rc.checkpoint_id not in h.regressed_checkpoints() and h.verdict(rc.id) is None
    assert [r.action for r in h.rows] == ["promote"] * 3 and _restores(meta) == []
    reconcile(meta, meta.get(Station, sta.id), ws)  # what every start runs first: it restores nothing either
    assert [r.action for r in history(meta, ws, sta.id).rows] == ["promote"] * 3 and _restores(meta) == []
    assert station_default(meta, ws, sta.id) == rc.checkpoint_id


@pytest.mark.parametrize("candidate_regressed", [True, False])
def test_a_verdict_against_a_baseline_found_regressed_before_it_commits_decides_nothing(
    abc, monkeypatch, candidate_regressed
):
    """Order 1: B's regression lands while C is checked against B. C's verdict, either way, is incomplete; a
    re-check compares C against A and decides."""
    meta, ws, sta, (ra, rb, rc), task = abc
    res = _check_c(
        meta,
        ws,
        sta,
        task,
        monkeypatch,
        during=lambda: _verdict(meta, ws, sta, rb, True),
        baseline_only=candidate_regressed,
    )
    _assert_undecided(meta, ws, sta, res, ra, rb, rc)
    again = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=candidate_regressed)
    assert again.baseline_id == ra.checkpoint_id and again.event.data["recorded_baseline_id"] == rb.checkpoint_id
    assert again.status == ("regressed" if candidate_regressed else "passed")
    if candidate_regressed:
        assert again.restored.checkpoint_id == ra.checkpoint_id
        assert station_default(meta, ws, sta.id) == ra.checkpoint_id


def test_a_verdict_committed_before_the_baseline_regressed_stands_and_restores_a_clean_checkpoint(abc, monkeypatch):
    """Order 2: C's regression against clean B commits first; B's regression lands before C's restore. C's verdict
    was decisive when it committed, so C stays excluded; the restore, chosen under the lock, brings back A, not B."""
    import rplat.improve.promote as mod

    meta, ws, sta, (ra, rb, rc), task = abc
    real = mod._restore

    def restore(platform, res, **k):
        _verdict(meta, ws, sta, rb, True)
        return real(platform, res, **k)

    monkeypatch.setattr(mod, "_restore", restore)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert res.status == "regressed" and res.event.data["regressed"] is True
    assert res.restored.checkpoint_id == ra.checkpoint_id
    h = history(meta, ws, sta.id)
    assert {rb.checkpoint_id, rc.checkpoint_id} <= h.regressed_checkpoints()
    assert station_default(meta, ws, sta.id) == ra.checkpoint_id


def test_a_pass_committed_before_the_baseline_regressed_stands(abc, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = abc
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=False)
    _verdict(meta, ws, sta, rb, True)
    h = history(meta, ws, sta.id)
    assert res.status == "passed" and h.is_good(2) and h.last_good() == rc.checkpoint_id


def test_a_run_stopped_after_a_decisive_verdict_restores_a_clean_checkpoint_after_the_baseline_regressed(
    abc, monkeypatch
):
    """The reconcile path after kill -9: C's regression against clean B is recorded, the run dies before its
    restore, B's regression lands, and the re-check restores A without trials (the verdict was decisive)."""
    import rplat.improve.promote as mod

    class Killed(BaseException):
        pass

    meta, ws, sta, (ra, rb, rc), task = abc
    real = mod._restore
    monkeypatch.setattr(mod, "_restore", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    with pytest.raises(Killed):
        _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    monkeypatch.setattr(mod, "_restore", real)
    _verdict(meta, ws, sta, rb, True)
    res = check_regression(
        _Platform(meta),
        member_id=new_id("mem"),
        workspace_id=ws,
        rule=RULE,
        wiring=_Wiring(),
        allow_fakes=True,
        runner=_no_trials,
    )
    assert res.status == "regressed" and res.restored.checkpoint_id == ra.checkpoint_id
    assert any("already recorded" in r for r in res.reasons)
    assert station_default(meta, ws, sta.id) == ra.checkpoint_id


def test_an_unstartable_candidate_judged_against_a_baseline_found_regressed_meanwhile_decides_nothing(abc, monkeypatch):
    """The other verdict that is written without trials: the candidate fails its start verification. Its baseline
    went bad before the verdict committed, so it is incomplete too, and the re-check against A decides."""
    import rplat.improve.promote as mod

    meta, ws, sta, (ra, rb, rc), task = abc
    fired = []

    def verify(platform, ck, **k):
        if ck == rc.checkpoint_id:
            if not fired:
                fired.append(_verdict(meta, ws, sta, rb, True))
            raise CheckpointRefused(["sha256 does not match"])

    monkeypatch.setattr(mod, "verify_for_station", verify)
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    _assert_undecided(meta, ws, sta, res, ra, rb, rc)
    again = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    assert again.status == "regressed" and again.baseline_id == ra.checkpoint_id
    assert again.restored.checkpoint_id == ra.checkpoint_id


@pytest.mark.parametrize("regressed", [True, False])
@pytest.mark.parametrize("baseline", ["bad", "missing", "not_before"])
def test_every_verdict_writer_holds_the_rule(abc, regressed, baseline):
    """``append_check`` is the one writer of verdicts: a verdict naming a regressed baseline, no baseline, or one
    that is not a good promotion before the checked one is recorded as incomplete, whoever writes it."""
    meta, ws, sta, (ra, rb, rc), task = abc
    _verdict(meta, ws, sta, rb, True)
    base = {"bad": rb.checkpoint_id, "missing": None, "not_before": rc.checkpoint_id}[baseline]
    ev = append_check(
        meta,
        workspace_id=ws,
        station_id=sta.id,
        data={
            "promotion_id": rc.id,
            "checkpoint_id": rc.checkpoint_id,
            "baseline_id": base,
            "regressed": regressed,
            "reasons": ["x"],
        },
    )
    assert ev.data["regressed"] is None and ev.data["ineligible_baseline_id"] == base
    assert rc.checkpoint_id not in history(meta, ws, sta.id).regressed_checkpoints()


# ---------------------------------------------------------------- round 2 live lane, same class


def test_any_recorded_regression_is_bad_whatever_a_later_verdict_says(abc, monkeypatch):
    """Lane 1 (s_conflict.sh): a strict check records C regressed and is killed before its rollback row; a lenient
    check that started meanwhile then records a pass. C is still bad: not runnable as the default, not good, and the
    next check restores from the recorded regression without running trials again."""
    import rplat.improve.promote as mod

    class Killed(BaseException):
        pass

    meta, ws, sta, (ra, rb, rc), task = abc
    real = mod._restore
    monkeypatch.setattr(mod, "_restore", lambda *a, **k: (_ for _ in ()).throw(Killed()))
    killed = []

    def strict_check_lands():
        try:
            _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
        except Killed:
            killed.append(1)

    lenient = _check_c(meta, ws, sta, task, monkeypatch, during=strict_check_lands, baseline_only=False)
    assert killed and lenient.status == "incomplete" and lenient.restored is None
    assert any("never clears" in r for r in lenient.reasons)
    h = history(meta, ws, sta.id)
    assert h.verdict(rc.id) is True and not h.is_good(2) and rc.checkpoint_id in h.regressed_checkpoints()
    with pytest.raises(PromotionRefused, match="no restore of it is recorded"):
        station_default(meta, ws, sta.id)
    monkeypatch.setattr(mod, "_restore", real)
    res = check_regression(
        _Platform(meta),
        member_id=new_id("mem"),
        workspace_id=ws,
        rule=RULE,
        wiring=_Wiring(),
        allow_fakes=True,
        runner=_no_trials,
    )
    assert res.status == "regressed" and res.restored.checkpoint_id == rb.checkpoint_id
    assert station_default(meta, ws, sta.id) == rb.checkpoint_id


def test_a_pass_appended_after_a_regression_never_clears_it(abc):
    meta, ws, sta, (ra, rb, rc), task = abc
    _verdict(meta, ws, sta, rc, True)
    ev = _verdict(meta, ws, sta, rc, False)
    assert ev.data["regressed"] is None
    h = history(meta, ws, sta.id)
    assert h.verdict(rc.id) is True and not h.is_good(2)
    with pytest.raises(PromotionRefused, match="no restore of it is recorded"):
        station_default(meta, ws, sta.id)


def test_a_checkpoint_with_a_recorded_regression_is_never_promoted_again(abc):
    meta, ws, sta, (ra, rb, rc), task = abc
    _verdict(meta, ws, sta, rb, True)
    with pytest.raises(PromotionRefused, match=f"{rb.checkpoint_id} has a recorded regression"):
        promote(
            _Platform(meta),
            rb.checkpoint_id,
            member_id=new_id("mem"),
            workspace_id=ws,
            wiring=_Wiring(),
            allow_fakes=True,
        )
    assert len(history(meta, ws, sta.id).rows) == 3


def test_a_promotion_is_never_its_own_baseline_and_its_check_never_crashes(abc, monkeypatch):
    """Lane 2: re-promoting A after an unchecked C recorded A as its own baseline, and the check crashed ("a
    contender is listed twice"). The baseline is the previous eligible checkpoint other than itself (B here)."""
    meta, ws, sta, (ra, rb, rc), task = abc
    rec = promote(
        _Platform(meta), ra.checkpoint_id, member_id=new_id("mem"), workspace_id=ws, wiring=_Wiring(), allow_fakes=True
    )
    assert rec.previous_checkpoint_id == rb.checkpoint_id != ra.checkpoint_id
    res = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=False)
    assert res.status == "passed" and res.baseline_id == rb.checkpoint_id


def test_a_promotion_with_no_other_eligible_checkpoint_is_a_starting_point_not_its_own_baseline(abc, monkeypatch):
    meta, ws, sta, (ra, rb, rc), task = abc
    _verdict(meta, ws, sta, rb, True)  # B bad, C unchecked: only A is clean
    rec = promote(
        _Platform(meta), ra.checkpoint_id, member_id=new_id("mem"), workspace_id=ws, wiring=_Wiring(), allow_fakes=True
    )
    assert rec.previous_checkpoint_id is None
    with pytest.raises(CheckRefused, match="starting point"):
        _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=False)


def test_a_check_whose_baseline_is_the_checked_checkpoint_decides_nothing(abc):
    meta, ws, sta, (ra, rb, rc), task = abc
    ev = append_check(
        meta,
        workspace_id=ws,
        station_id=sta.id,
        data={
            "promotion_id": rc.id,
            "checkpoint_id": rc.checkpoint_id,
            "baseline_id": rc.checkpoint_id,
            "regressed": True,
            "reasons": ["x"],
        },
    )
    assert ev.data["regressed"] is None and "itself" in ev.data["reasons"][-1]


def test_the_losing_check_of_two_says_the_other_one_restored_and_is_not_critical(abc, monkeypatch):
    """Lane 3: two checks of C at once both find it regressed. The one that restores second must not write a
    critical restore_refused: it records that the other check already restored it, naming both."""
    meta, ws, sta, (ra, rb, rc), task = abc
    other = []
    first = _check_c(
        meta,
        ws,
        sta,
        task,
        monkeypatch,
        baseline_only=True,
        during=lambda: other.append(_check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)),
    )
    (winner,) = other
    assert winner.restored is not None and first.restored is None
    assert meta.find(Event, type=RESTORE_REFUSED_EVENT) == []
    assert first.restored_by.id == winner.restored.id
    ev = first.restore_event
    assert ev.type == "restore_already_done" and ev.severity == "info"
    assert ev.data["restore_promotion_id"] == winner.restored.id
    assert ev.data["restored_by_check_event_id"] == winner.event.id and ev.data["check_event_id"] == first.event.id
    assert first.to_dict()["already_restored_promotion_id"] == winner.restored.id
    assert station_default(meta, ws, sta.id) == rb.checkpoint_id


# ---------------------------------------------------------------- money settings: quoted plain digits only


@pytest.mark.parametrize(
    "text",
    [
        "total_cap: 20:00",
        "total_cap: 017",
        "total_cap: 0x14",
        "total_cap: 1_000",
        "total_cap: 20",
        "total_cap: 20.5",
        "ask_above: 3",
    ],
)
def test_an_unquoted_yaml_number_is_refused_by_name(tmp_path, text):
    from rplat.improve.ledger import SpendPolicy

    (tmp_path / "improve.yaml").write_text(f"spend: {{{text}}}\n")
    pol = SpendPolicy.load(tmp_path)
    key = text.split(":")[0]
    assert any(f"spend.{key}" in p and "quoted string" in p for p in pol.problems), pol.problems
    assert pol.paid_problems()


@pytest.mark.parametrize("v", [" 7", "7 ", "\t1", "1\n", " 1", "1 ", "\x1c5", "5\x00", " 5"])
def test_money_with_anything_around_the_digits_is_refused(v):
    from rplat.improve.ledger import SpendPolicy, money

    with pytest.raises(ValueError):
        money(v, "x")
    assert SpendPolicy.from_dict({"total_cap": v}, "t").problems


# ---------------------------------------------------------------- round 3: who restored, read from the row


def _winner_dies_before_its_log(abc, monkeypatch, *, unstartable=False):
    """Two overlapping checks regress C. The winner commits the rollback row and is killed before it logs
    ``promotion_restored``; the loser records its verdict and ``restore_already_done``."""
    import rplat.improve.promote as mod

    class Killed(BaseException):
        pass

    meta, ws, sta, (ra, rb, rc), task = abc
    real_log, winner = mod._log_restore, []

    def kill_log(*a, **kw):
        winner.append(kw["data"])
        raise Killed()

    def concurrent_winner():
        monkeypatch.setattr(mod, "_log_restore", kill_log)
        try:
            _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
        except Killed:
            pass
        monkeypatch.setattr(mod, "_log_restore", real_log)

    if (
        unstartable
    ):  # both checks find C unstartable: no comparison on either; the winner runs before the loser's verdict

        def verify(platform, ck, **k):
            if ck == rc.checkpoint_id:
                raise CheckpointRefused(["sha256 does not match"])

        monkeypatch.setattr(mod, "verify_for_station", verify)
        real_append, fired = mod.append_check, []

        def append(meta_, **k):
            if not fired:
                fired.append(1)
                concurrent_winner()
            return real_append(meta_, **k)

        monkeypatch.setattr(mod, "append_check", append)
        loser = _check_c(meta, ws, sta, task, monkeypatch, during=None, baseline_only=True)
    else:
        loser = _check_c(meta, ws, sta, task, monkeypatch, during=concurrent_winner, baseline_only=True)
    assert loser.restored_by is not None and winner
    assert meta.find(Event, type=RESTORE_EVENT) == []
    return meta, ws, sta, winner[0], loser


def test_a_recovered_restore_names_the_check_that_committed_the_rollback_row(abc, monkeypatch):
    meta, ws, sta, won, loser = _winner_dies_before_its_log(abc, monkeypatch)
    assert loser.restore_event.data["restored_by_check_event_id"] == won["check_event_id"] != loser.event.id
    reconcile(meta, meta.get(Station, sta.id), ws)
    (log,) = meta.find(Event, type=RESTORE_EVENT)
    assert (log.data["check_event_id"], log.data["comparison_id"]) == (won["check_event_id"], won["comparison_id"])
    assert log.data["recovered"] is True and log.data["baseline_id"] == won["baseline_id"]


def test_a_rollback_row_that_does_not_say_which_check_restored_it_is_logged_as_unknown_never_guessed(abc, monkeypatch):
    """Both checks found C unstartable (no comparison on either): the row cannot tell them apart, so the recovered
    log names no check and says so, rather than picking the latest verdict."""
    meta, ws, sta, won, loser = _winner_dies_before_its_log(abc, monkeypatch, unstartable=True)
    assert won["comparison_id"] is None and loser.restore_event.data["restored_by_check_event_id"] is None
    reconcile(meta, meta.get(Station, sta.id), ws)
    (log,) = meta.find(Event, type=RESTORE_EVENT)
    assert log.data["check_event_id"] is None and "not recorded" in log.data["reason"]
