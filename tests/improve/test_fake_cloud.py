"""fake_cloud: the provider's books outlive the process that submitted, billing stops at the cap, failures on
demand (drop, leak, a provider that ignores terminate), an instance stopped from outside ends its job."""

from __future__ import annotations

import math
import time

import pytest
from b14_kit import cloud

from rplat.adapters.compute._paid import tracking_problems
from rplat.adapters.compute.fake_cloud import FakeCloud
from rplat.slots import JobSpec, OverBudget


def job(cmd=("true",), cap=1.0, seconds=10.0, **kw):
    return JobSpec(name="t", command=tuple(cmd), max_cost_usd=cap, max_seconds=seconds, **kw)


def test_it_can_be_tracked_to_termination(tmp_path):
    assert tracking_problems(cloud(tmp_path)) == []


@pytest.mark.parametrize("rate", [0, -1, math.nan, math.inf, "x", True, None])
def test_a_bad_price_is_refused(tmp_path, rate):
    with pytest.raises(ValueError):
        FakeCloud(root=tmp_path, usd_per_hour=rate)


@pytest.mark.parametrize(
    "kw,word",
    [
        (dict(gpu="h100"), "no GPU"),
        (dict(workdir="/tmp"), "workdir"),
        (dict(cap=math.nan), "max_cost_usd"),
        (dict(seconds=0), "max_seconds"),
    ],
)
def test_a_job_it_cannot_run_is_refused_and_nothing_bills(tmp_path, kw, word):
    fc = cloud(tmp_path)
    with pytest.raises(ValueError, match=word):
        fc.submit(job(**kw))
    assert fc.resources() == ()


def test_over_its_cap_nothing_starts(tmp_path):
    fc = cloud(tmp_path)
    with pytest.raises(OverBudget):
        fc.submit(job(cap=0.001, seconds=10))
    assert fc.resources() == ()


def test_another_process_reads_the_same_books(tmp_path):
    fc = cloud(tmp_path)
    jid = fc.submit(job(("sleep", "30")))
    other = cloud(tmp_path)
    (r,) = other.resources()
    assert r.job_id == jid and r.billing and jid in other.active()
    other.terminate(r.id)  # stopped from outside: the job is reported dropped
    st = fc.wait(jid, timeout=10)
    assert st.state == "failed" and fc.dropped(jid) and "stopped by the provider" in st.detail
    assert not cloud(tmp_path).resources()[0].billing


def test_billing_stops_at_the_cap(tmp_path):
    fc = cloud(tmp_path, rate=3600.0)  # one dollar a second
    st = fc.wait(fc.submit(job(("sleep", "30"), cap=2.0, seconds=2)), timeout=20)
    assert st.state == "failed" and "timed out" in st.detail
    assert st.cost_usd <= 2.0


def test_a_drop_loses_the_disk(tmp_path):
    fc = cloud(tmp_path)
    fc.drop_next(after_s=0.2)
    jid = fc.submit(job(("sleep", "30")))
    st = fc.wait(jid, timeout=10)
    assert st.state == "failed" and fc.dropped(jid)
    assert fc.pull_checkpoints(jid, tmp_path / "out") == []
    (r,) = fc.resources()
    assert not r.billing and r.detail.startswith("lost")


@pytest.mark.parametrize("kw", [{}, {"after_s": 0}, {"after_checkpoints": 0}, {"after_checkpoints": True}])
def test_a_drop_needs_a_real_trigger(tmp_path, kw):
    with pytest.raises(ValueError):
        cloud(tmp_path).drop_next(**kw)


def test_a_leak_keeps_billing_until_terminated(tmp_path):
    fc = cloud(tmp_path)
    fc.leak_next()
    jid = fc.submit(job())
    assert fc.wait(jid, timeout=10).state == "succeeded"
    (r,) = fc.resources()
    assert r.billing and jid in fc.active()
    time.sleep(1.1)
    assert fc.resources()[0].cost_usd > r.cost_usd, "it keeps charging"
    fc.terminate(r.id)
    assert not fc.resources()[0].billing and jid not in fc.active()


def test_a_provider_that_ignores_terminate(tmp_path):
    fc = cloud(tmp_path)
    fc.leak_next(terminate_works=False)
    jid = fc.submit(job())
    fc.wait(jid, timeout=10)
    (r,) = fc.resources()
    fc.terminate(r.id)
    assert fc.resources()[0].billing
    with pytest.raises(KeyError):
        fc.terminate("i-nope")


def test_a_provider_that_ignores_only_the_first_terminate(tmp_path):
    fc = cloud(tmp_path)
    fc.leak_next(ignored_terminates=1)
    jid = fc.submit(job())
    fc.wait(jid, timeout=10)
    (r,) = fc.resources()
    fc.terminate(r.id)
    assert fc.resources()[0].billing
    fc.terminate(r.id)
    assert not fc.resources()[0].billing
    for bad in (-1, 1.5, True, "1"):
        with pytest.raises(ValueError, match="ignored_terminates"):
            fc.leak_next(ignored_terminates=bad)


def test_the_books_that_do_not_read_are_refused(tmp_path):
    fc = cloud(tmp_path)
    (fc.root / "provider.json").write_text("{not json")
    with pytest.raises(RuntimeError, match="do not read"):
        fc.resources()


def test_resume_seeds_the_checkpoint_directory(tmp_path):
    import sys

    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "step-1.json").write_text("{}")
    (seed / ".partial").write_text("x")
    fc = cloud(tmp_path)
    code = "import os;print(sorted(os.listdir(os.environ['RPLAT_CHECKPOINT_DIR'])))"
    jid = fc.submit_resumable(job((sys.executable, "-c", code)), seed)
    fc.wait(jid, timeout=10)
    assert "['step-1.json']" in fc.logs(jid)
