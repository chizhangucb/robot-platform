"""Compute conformance: jobs are capped before they start, tracked until they end, and failures surface."""
import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import CostEstimate, JobSpec, OverBudget, Unsupported

pytestmark = slot_targets("compute")


def job(cmd=("true",), cap=10.0, seconds=60.0):
    return JobSpec(name="conformance", command=tuple(cmd), max_cost_usd=cap, max_seconds=seconds)


def test_estimate_is_labeled(adapter):
    est = adapter.estimate(job())
    assert isinstance(est, CostEstimate) and est.usd >= 0


def test_a_job_runs_to_success_and_stops_being_active(adapter):
    jid = adapter.submit(job())
    st = adapter.wait(jid, timeout=60)
    assert st.state == "succeeded" and st.done and st.cost_usd >= 0
    assert jid not in adapter.active()
    assert isinstance(adapter.logs(jid), str)


def test_a_failing_job_says_failed(adapter):
    st = adapter.wait(adapter.submit(job(("false",))), timeout=60)
    assert st.state == "failed"


def test_over_its_cap_nothing_starts(adapter):
    before = set(adapter.active())
    est = adapter.estimate(job(seconds=3600))
    if est.usd == 0:
        pytest.skip("this adapter estimates zero cost, so no cap can be exceeded")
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


def test_paid_jobs_report_their_cost(adapter):
    needs(adapter, "paid")
    st = adapter.wait(adapter.submit(job()), timeout=60)
    assert st.cost_usd > 0


def test_fault_injection(adapter):
    needs(adapter, "fault_injection")
    adapter.fail_next("injected")
    st = adapter.wait(adapter.submit(job()), timeout=60)
    assert st.state == "failed" and "injected" in (st.detail + adapter.logs(st.id))
    assert adapter.wait(adapter.submit(job()), timeout=60).state == "succeeded"


def test_no_fault_injection_is_refused(adapter):
    lacks(adapter, "fault_injection")
    with pytest.raises(Unsupported):
        adapter.fail_next("injected")
