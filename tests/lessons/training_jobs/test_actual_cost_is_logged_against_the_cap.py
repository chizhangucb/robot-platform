"""Lesson: every attempt's maximum is admitted against the cap before it starts, the job cannot charge more than was
admitted, and its actual is logged against its estimate."""

import pytest
from b14_kit import WS, cloud, home, ledger_rows, policy, run

from rplat.improve import jobs
from rplat.improve.ledger import ApprovalNeeded, Ledger


def test_no_cap_no_paid_job_and_nothing_is_journaled(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    with pytest.raises(jobs.JobsRefused, match="would pass the cap"):
        run(p, fc, policy=policy(cap="0.00"))
    assert jobs.journals(p.meta, WS) == [] and ledger_rows(p) == [] and fc.resources() == ()


def test_above_the_ask_threshold_it_waits_for_a_yes(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    with pytest.raises(ApprovalNeeded):
        run(p, fc, policy=policy(cap="5.00", ask="0.10"))
    assert fc.resources() == () and ledger_rows(p) == []


def test_each_attempt_charges_no_more_than_it_was_admitted_at(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, cmd=["sleep", "30"], max_seconds=2)
    assert r.state == "failed" and "timed out" in r.attempts[0].detail
    est, act = ledger_rows(p)
    assert act["against"] == est["id"] and float(act["amount"]) <= float(est["amount"])
    s = Ledger(p.meta, WS, policy()).summary()
    assert s["committed"] == act["amount"] and s["outstanding"] == "0.00"
