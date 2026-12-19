"""local compute: a time cap that holds without polling, the exit status recorded, the whole group stopped."""
import os
import sys
import time

import pytest

from rplat import slots
from rplat.slots import JobSpec


@pytest.fixture
def compute(tmp_path):
    c = slots.create("compute", "local", root=tmp_path / "jobs")
    yield c
    c.stop_all()


def spec(*cmd, seconds=30.0, **kw):
    return JobSpec(name="t", command=tuple(cmd), max_cost_usd=0.0, max_seconds=seconds, **kw)


def test_the_exit_status_is_recorded(compute):
    jid = compute.submit(spec("sh", "-c", "echo hi; exit 3"))
    st = compute.wait(jid, timeout=30)
    assert st.state == "failed" and st.detail == "exit status 3" and compute.exit_status(jid) == 3
    assert "hi" in compute.logs(jid)


def test_the_time_cap_stops_a_job_nobody_polls(compute, tmp_path):
    marker = tmp_path / "child.pid"
    jid = compute.submit(spec("sh", "-c", f"sleep 60 & echo $! > {marker}; wait", seconds=0.5))
    time.sleep(2.5)  # nobody polls meanwhile
    with compute._lock:
        j = compute._jobs[jid]
    assert j.state == "failed" and "timed out" in j.detail
    assert jid not in compute.active()
    child = int(marker.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):  # the job's child went with it
        os.kill(child, 0)


def test_cancel_stops_it_and_says_so(compute):
    jid = compute.submit(spec(sys.executable, "-c", "import time; time.sleep(60)"))
    st = compute.cancel(jid)
    assert st.state == "cancelled" and "cancelled" in st.detail and st.done
    assert compute.cancel(jid).state == "cancelled"


@pytest.mark.parametrize("bad, why", [({"seconds": 0.0}, "max_seconds"), ({"seconds": float("inf")}, "max_seconds"),
                                      ({"gpu": "a100"}, "GPU")])
def test_bad_jobs_are_refused_before_anything_starts(compute, bad, why):
    with pytest.raises(ValueError, match=why):
        compute.submit(spec("true", **bad))
    assert compute.active() == ()
