"""Compute conformance: jobs are capped before they start, tracked until they end, and failures surface."""

import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import CostEstimate, JobSpec, OverBudget, Unsupported

pytestmark = slot_targets("compute")


def job(cmd=("true",), cap=10.0, seconds=60.0):
    return JobSpec(name="conformance", command=tuple(cmd), max_cost_usd=cap, max_seconds=seconds)


def finish(adapter, spec):
    """Submit, wait, and check the one rule every job keeps: it never costs more than its cap."""
    st = adapter.wait(adapter.submit(spec), timeout=60)
    assert 0 <= st.cost_usd <= spec.max_cost_usd, f"job {st.id} cost {st.cost_usd} USD, cap {spec.max_cost_usd}"
    return st


def test_estimate_is_labeled(adapter):
    est = adapter.estimate(job())
    assert isinstance(est, CostEstimate) and est.usd >= 0


def test_a_job_runs_to_success_and_stops_being_active(adapter):
    st = finish(adapter, job())
    assert st.state == "succeeded" and st.done
    assert st.id not in adapter.active()
    assert isinstance(adapter.logs(st.id), str)


def test_a_failing_job_says_failed(adapter):
    assert finish(adapter, job(("false",))).state == "failed"


def test_a_job_costs_no_more_than_its_cap(adapter):
    est = adapter.estimate(job(seconds=600))
    finish(adapter, job(cap=est.usd, seconds=600))  # a cap equal to the estimate: the charge must stay within it


def test_over_its_cap_nothing_starts(adapter):
    before = set(adapter.active())
    est = adapter.estimate(job(seconds=3600))
    if est.usd == 0:
        assert not adapter.has("paid"), "a paid adapter cannot estimate zero: its cap would never bite"
        pytest.skip("an unpaid adapter that estimates zero cannot exceed a cap")
    with pytest.raises(OverBudget):
        adapter.submit(job(cap=est.usd / 2, seconds=3600))
    assert set(adapter.active()) == before


def test_cancel_ends_it(adapter):
    jid = adapter.submit(job())
    st = adapter.cancel(jid)
    assert st.state in ("cancelled", "succeeded", "failed")
    assert adapter.wait(jid, timeout=60).done and jid not in adapter.active()
    assert adapter.cancel(jid).state == st.state  # a finished job stays as it ended


def test_unknown_job_is_key_error(adapter):
    with pytest.raises(KeyError):
        adapter.status("no-such-job")


def test_paid_jobs_estimate_and_report_their_cost(adapter):
    needs(adapter, "paid")
    assert adapter.estimate(job()).usd > 0, "a paid adapter cannot estimate zero"
    assert finish(adapter, job()).cost_usd > 0


def test_fault_injection(adapter):
    needs(adapter, "fault_injection")
    adapter.fail_next("injected")
    st = finish(adapter, job())
    assert st.state == "failed" and "injected" in (st.detail + adapter.logs(st.id))
    assert finish(adapter, job()).state == "succeeded"


def test_no_fault_injection_is_refused(adapter):
    lacks(adapter, "fault_injection")
    with pytest.raises(Unsupported):
        adapter.fail_next("injected")
