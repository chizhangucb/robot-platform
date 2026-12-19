"""A11 cost ledger: estimates and actuals in exact money, a total cap, a per-job ask threshold whose yes comes only
from a signed-in person, append-only rows, and the cap check and job start in one step."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from a10_kit import WS
from a11_kit import estimate, people, policy

from rplat.improve.ledger import (
    DEFAULT_ASK_ABOVE,
    DEFAULT_TOTAL_CAP,
    ApprovalRefused,
    Ledger,
    NoSignedInMember,
    SignedInApprover,
    SpendPolicy,
    SpendRefused,
    approve,
    approver_for,
    money,
    request_approval,
)
from rplat.platform import Platform
from rplat.schema import CostEntry, Event, new_id

MEM = new_id("mem")


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    if request.param == "fake":
        from rplat.adapters.meta.fake import FakeMetaStore

        return FakeMetaStore()
    return Platform.ephemeral(tmp_path / "home").meta


# ---------------------------------------------------------------- money and settings, fail closed


@pytest.mark.parametrize("v,want", [("12.50", "12.50"), (5, "5.00"), ("0", "0.00"), ("007", "7.00")])
def test_money_is_exact_whole_cents(v, want):
    assert money(v, "x") == Decimal(want)


@pytest.mark.parametrize(
    "v", [12.5, 0.1, True, None, "", "  ", " 7 ", "NaN", "nan", "Infinity", "-1", -3, "1.005", "abc", [1], "1e9"]
)
def test_money_refuses_floats_blank_nan_negative_and_fractions_of_a_cent(v):
    with pytest.raises(ValueError):
        money(v, "x")


def test_no_settings_file_means_cap_zero_threshold_five(tmp_path):
    pol = SpendPolicy.load(tmp_path)
    assert pol.total_cap == DEFAULT_TOTAL_CAP == Decimal("0.00")
    assert pol.ask_above == DEFAULT_ASK_ABOVE == Decimal("5.00")
    assert pol.problems == ()


def test_default_cap_zero_refuses_every_paid_job_and_admits_a_free_one(meta):
    led = Ledger(meta, WS, SpendPolicy.load("/nonexistent-home"))
    with pytest.raises(SpendRefused, match="would pass the cap"):
        led.admit(estimate("0.01"), requested_by=MEM)
    row = led.admit(estimate("0", provider="local"), requested_by=MEM)
    assert row.kind == "estimate" and row.amount == Decimal("0.00")


@pytest.mark.parametrize(
    "spend,word",
    [
        ({"total_cap": ""}, "blank"),
        ({"total_cap": "-1"}, "negative"),
        ({"total_cap": "NaN"}, "finite"),
        ({"total_cap": 50.5}, "string"),
        ({"ask_above": None}, "string"),
        ({"ask_above": "-0.01"}, "negative"),
        ({"total_cap": "50", "auto_approve": True}, "unknown keys"),
        ({"currency": "usd"}, "three-letter"),
    ],
)
def test_a_broken_cap_or_threshold_refuses_paid_jobs_by_name(meta, spend, word):
    pol = SpendPolicy.from_dict(spend, "improve.yaml")
    assert any(word in p for p in pol.problems), pol.problems
    led = Ledger(meta, WS, pol)
    with pytest.raises(SpendRefused, match="paid job refused") as e:
        led.admit(estimate("1.00"), requested_by=MEM)
    assert any(word in r for r in e.value.reasons)
    assert led.state().rows == []


@pytest.mark.parametrize("text", ["spend: [1, 2]", "spend: {total_cap: 10}\nextra: {}", ": : :", "- a\n- b"])
def test_a_settings_file_that_does_not_parse_refuses_paid_jobs(tmp_path, text):
    (tmp_path / "improve.yaml").write_text(text)
    pol = SpendPolicy.load(tmp_path)
    assert pol.problems and pol.paid_problems()


def test_settings_file_sets_cap_and_threshold(tmp_path):
    (tmp_path / "improve.yaml").write_text('spend: {total_cap: "20.00", ask_above: "3"}\n')
    pol = SpendPolicy.load(tmp_path)
    assert (pol.total_cap, pol.ask_above, pol.problems) == (Decimal("20.00"), Decimal("3.00"), ())


# ---------------------------------------------------------------- cap


def test_a_job_that_would_pass_the_cap_is_refused_and_records_nothing(meta):
    led = Ledger(meta, WS, policy(cap="10.00", ask="100.00"))
    led.admit(estimate("6.00"), requested_by=MEM)
    with pytest.raises(SpendRefused, match=r"would pass the cap: 6.00 committed \+ 4.01 estimated = 10.01"):
        led.admit(estimate("4.01"), requested_by=MEM)
    assert len(led.state().rows) == 1
    led.admit(estimate("4.00"), requested_by=MEM)  # exactly at the cap fits
    assert led.state().committed == Decimal("10.00")


def test_an_actual_replaces_its_estimate_in_what_is_committed(meta):
    led = Ledger(meta, WS, policy(cap="10.00", ask="100.00"))
    e = led.admit(estimate("8.00"), requested_by=MEM)
    with pytest.raises(SpendRefused, match="would pass the cap"):
        led.admit(estimate("3.00"), requested_by=MEM)
    a = led.record_actual(e.id, "2.50", recorded_by=MEM, training_job_id=new_id("job"))
    assert json.loads(a.note)["against"] == e.id and a.basis == f"actual against {e.id}"
    st = led.state()
    assert (st.committed, st.actuals_total, st.outstanding) == (Decimal("2.50"), Decimal("2.50"), Decimal("0.00"))
    led.admit(estimate("3.00"), requested_by=MEM)


def test_one_actual_per_estimate_and_only_against_an_estimate_of_this_ledger(meta):
    led = Ledger(meta, WS, policy())
    e = led.admit(estimate("1.00"), requested_by=MEM)
    led.record_actual(e.id, "1.00", recorded_by=MEM)
    with pytest.raises(SpendRefused, match="already has its actual"):
        led.record_actual(e.id, "1.00", recorded_by=MEM)
    with pytest.raises(SpendRefused, match="no estimate"):
        led.record_actual(new_id("cost"), "1.00", recorded_by=MEM)
    with pytest.raises(ValueError):
        led.record_actual(e.id, 1.0, recorded_by=MEM)  # float money


def test_another_currency_is_refused(meta):
    led = Ledger(meta, WS, policy())
    from rplat.improve.ledger import Estimate

    with pytest.raises(SpendRefused, match="in EUR"):
        led.admit(Estimate(Decimal("1"), "EUR", "x", "y", "z"), requested_by=MEM)


# ---------------------------------------------------------------- append-only


def test_a_changed_row_refuses_the_ledger(meta):
    led = Ledger(meta, WS, policy())
    e = led.admit(estimate("1.00"), requested_by=MEM)
    meta.update(CostEntry, e.id, amount=Decimal("0.01"))
    with pytest.raises(SpendRefused, match="append-only"):
        led.admit(estimate("1.00"), requested_by=MEM)
    assert led.summary()["ok"] is False


def test_a_cost_entry_outside_the_sequence_refuses_the_ledger(meta):
    led = Ledger(meta, WS, policy())
    meta.put(CostEntry(workspace_id=WS, kind="estimate", amount=Decimal("9"), provider="p", resource="r"))
    with pytest.raises(SpendRefused, match="not in the ledger sequence"):
        led.admit(estimate("1.00"), requested_by=MEM)


def test_rows_are_separate_per_workspace(meta):
    other = new_id("ws")
    Ledger(meta, other, policy(cap="1.00")).admit(estimate("1.00"), requested_by=MEM)
    led = Ledger(meta, WS, policy(cap="1.00"))
    led.admit(estimate("1.00"), requested_by=MEM)
    assert [r.seq for r in led.state().rows] == [0]


# ---------------------------------------------------------------- the race: cap check and job start in one step


def test_two_jobs_that_each_fit_only_alone_cannot_both_pass_the_cap(meta):
    """Deterministic interleaving: job B reads, decides and commits between job A's read and its commit. Without
    the conditional append both rows land (red); with it A reads again and is refused."""
    a = Ledger(meta, WS, policy(cap="10.00", ask="100.00"))
    b = Ledger(meta.reopen(), WS, policy(cap="10.00", ask="100.00"))
    done = []

    def b_runs_in_the_gap():
        if not done:
            done.append(b.admit(estimate("6.00", resource="job b"), requested_by=MEM))

    a._before_commit = b_runs_in_the_gap
    with pytest.raises(SpendRefused, match="would pass the cap: 6.00 committed"):
        a.admit(estimate("6.00", resource="job a"), requested_by=MEM)
    rows = a.state().rows
    assert [r.entry.resource for r in rows] == ["job b"]
    assert a.state().committed == Decimal("6.00")


def test_a_lost_append_reads_again_and_lands_after_the_winner(meta):
    a = Ledger(meta, WS, policy(cap="100.00", ask="100.00"))
    b = Ledger(meta.reopen(), WS, policy(cap="100.00", ask="100.00"))
    fired = []
    a._before_commit = lambda: fired or fired.append(b.admit(estimate("1.00", resource="b"), requested_by=MEM))
    a.admit(estimate("2.00", resource="a"), requested_by=MEM)
    assert [(r.seq, r.entry.resource) for r in a.state().rows] == [(0, "b"), (1, "a")]


def test_a_store_without_row_versions_refuses_the_ledger():
    class Plain:
        def find(self, *a, **k):
            return []

    with pytest.raises(SpendRefused, match="under one lock"):
        Ledger(Plain(), WS, policy()).admit(estimate("0", provider="local"), requested_by=MEM)


# ---------------------------------------------------------------- the ask threshold: a person's yes


def test_a_job_over_the_threshold_blocks_until_a_signed_in_person_says_yes(meta):
    ppl = people(meta)
    led = Ledger(meta, ppl.ws, policy(cap="50.00", ask="5.00"))
    est = estimate("7.50")
    with pytest.raises(SpendRefused, match="above the ask threshold 5.00: it needs a person's yes first"):
        led.admit(est, requested_by=ppl.agent_member)
    req = request_approval(meta, ppl.ws, est, requested_by=ppl.agent_member)
    with pytest.raises(SpendRefused, match="needs a person's yes"):
        led.admit(est, requested_by=ppl.agent_member, request=req)
    assert led.state().rows == []
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    assert yes.data["member_id"] == ppl.alice_member and yes.data["amount"] == "7.50"
    row = led.admit(est, requested_by=ppl.agent_member, request=req, approval=yes)
    note = json.loads(row.note)
    assert (note["request_id"], note["approval_id"]) == (req.id, yes.id)


def test_at_the_threshold_no_yes_is_needed(meta):
    led = Ledger(meta, WS, policy(cap="50.00", ask="5.00"))
    led.admit(estimate("5.00"), requested_by=MEM)


def test_an_agent_key_can_never_approve(meta):
    ppl = people(meta)
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=ppl.agent_member)
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, SignedInApprover(ppl.access, ppl.agent), req.id, ppl.ws)
    assert e.value.code == "agent_cannot_approve"
    assert not [x for x in meta.find(Event, type="spend_approved")]


def test_a_person_without_the_training_role_cannot_approve(meta):
    ppl = people(meta)
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=MEM)
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, SignedInApprover(ppl.access, ppl.oscar), req.id, ppl.ws)
    assert e.value.code == "missing_role"


def test_a_plain_local_home_with_nobody_signed_in_refuses_by_name(meta):
    req = request_approval(meta, WS, estimate("7.50"), requested_by=MEM)
    for approver in (NoSignedInMember(), approver_for(None, None), approver_for(object(), "")):
        with pytest.raises(ApprovalRefused) as e:
            approve(meta, approver, req.id, WS)
        assert e.value.code == "no_signed_in_member"
        assert "B12" in str(e.value)


def test_a_bad_token_is_refused(meta):
    ppl = people(meta)
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=MEM)
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, SignedInApprover(ppl.access, "not-a-token"), req.id, ppl.ws)
    assert e.value.code == "not_signed_in"


def test_no_setting_flag_or_environment_variable_stands_in_for_the_yes(meta, monkeypatch, tmp_path):
    for k in ("RPLAT_APPROVE", "RPLAT_AUTO_APPROVE", "RPLAT_SPEND_APPROVED", "RPLAT_ASK_ABOVE"):
        monkeypatch.setenv(k, "1")
    (tmp_path / "improve.yaml").write_text('spend: {total_cap: "50", ask_above: "5", approve: true}\n')
    assert SpendPolicy.load(tmp_path).paid_problems()  # an unknown key is a problem, never a yes
    people(meta)  # a real workspace with members: the forged yes names none of them
    led = Ledger(meta, WS, policy())
    req = request_approval(meta, WS, estimate("7.50"), requested_by=MEM)
    forged = meta.put(
        Event(
            workspace_id=WS,
            type="spend_approved",
            data={
                "request_id": req.id,
                "amount": "7.50",
                "currency": "USD",
                "member_id": new_id("mem"),
                "subject": "x",
            },
        )
    )
    with pytest.raises(SpendRefused, match="its member is not in the workspace"):
        led.admit(estimate("7.50"), requested_by=MEM, request=req, approval=forged)


def test_an_approval_is_for_one_amount_and_used_once(meta):
    ppl = people(meta)
    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=MEM)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    with pytest.raises(SpendRefused, match="amount '7.50' is not the job's '9.00'"):
        led.admit(estimate("9.00"), requested_by=MEM, request=req, approval=yes)
    led.admit(estimate("7.50"), requested_by=MEM, request=req, approval=yes)
    with pytest.raises(SpendRefused, match="already used"):
        led.admit(estimate("7.50"), requested_by=MEM, request=req, approval=yes)


def test_an_approval_from_a_person_removed_since_is_refused_at_admission(meta):
    ppl = people(meta)
    from rplat.schema import Member

    led = Ledger(meta, ppl.ws, policy(cap="50.00"))
    req = request_approval(meta, ppl.ws, estimate("7.50"), requested_by=MEM)
    yes = approve(meta, SignedInApprover(ppl.access, ppl.alice), req.id, ppl.ws)
    meta.update(Member, ppl.alice_member, login_subject=None)  # removed: A13 clears the subject
    with pytest.raises(SpendRefused, match="no longer signed in"):
        led.admit(estimate("7.50"), requested_by=MEM, request=req, approval=yes)


def test_an_unknown_request_is_refused(meta):
    with pytest.raises(ApprovalRefused) as e:
        approve(meta, NoSignedInMember(), new_id("ev"), WS)
    assert e.value.code == "no_such_request"


def test_summary_shows_spend_against_the_cap(meta):
    led = Ledger(meta, WS, policy(cap="20.00", ask="100.00"))
    e = led.admit(estimate("3.00"), requested_by=MEM)
    led.record_actual(e.id, "2.00", recorded_by=MEM)
    led.admit(estimate("4.00"), requested_by=MEM)
    s = led.summary()
    assert (s["committed"], s["actuals"], s["outstanding"], s["remaining"]) == ("6.00", "2.00", "4.00", "14.00")
    assert [r["kind"] for r in s["rows"]] == ["estimate", "actual", "estimate"]
