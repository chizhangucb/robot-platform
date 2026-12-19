"""Lesson: every paid resource is tracked until the provider says it stopped, and a leftover raises an alert."""

import time

from b14_kit import MEM, WS, cloud, home, policy, run

from rplat.improve import jobs
from rplat.improve.ledger import Ledger


def _alerts(p):
    return [e for e in jobs.leftover_alerts(p.meta, WS)]


def test_a_machine_that_keeps_billing_after_its_job_raises_an_alert_and_keeps_its_estimate(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, cmd=["true"], before_attempt=lambda a, n: a.leak_next(terminate_works=False))
    a = r.attempts[0]
    assert a.leftovers and a.actual_id is None
    (alert,) = _alerts(p)
    assert alert.severity == "error" and alert.data["resource"]["id"] == a.leftovers[0]
    s = Ledger(p.meta, WS, policy()).summary()
    assert s["outstanding"] == s["rows"][0]["amount"], "its estimate still counts against the cap"
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    assert rep.billing_leftovers == a.leftovers and len(_alerts(p)) == 1, "one alert per resource"


def test_a_new_paid_run_is_refused_while_a_leftover_bills(tmp_path):
    import pytest

    p, fc = home(tmp_path), cloud(tmp_path)
    run(p, fc, cmd=["true"], before_attempt=lambda a, n: a.leak_next(terminate_works=False))
    with pytest.raises(jobs.JobsRefused, match="still billing"):
        run(p, fc, cmd=["true"])


def test_an_interrupted_runner_still_tears_the_machine_down(tmp_path, monkeypatch):
    p, fc = home(tmp_path), cloud(tmp_path)

    class Interrupt(BaseException):
        pass

    def interrupted(*a, **k):
        raise Interrupt()

    monkeypatch.setattr(jobs, "_follow", interrupted)
    try:
        run(p, fc, cmd=["sleep", "30"], max_seconds=5)
        raise AssertionError("the interrupt must propagate")
    except Interrupt:
        pass
    (j,) = jobs.journals(p.meta, WS)
    assert j.end["state"] == "cancelled" and j.actual(1) is not None
    assert not [x for x in fc.resources() if x.billing]


def test_a_machine_left_by_a_dead_runner_is_found_stopped_and_settled(tmp_path):
    """The runner died mid-attempt (its journal has the attempt and no end) and the machine still bills. Its claim
    names the runner, whose pid no longer runs: a sweep calls the machine a leftover at once, stops it, and records
    the actual the provider charged. A runner that still runs is never ended under it, however late."""
    from rplat.improve.ledger import Ledger
    from rplat.schema import new_id
    from rplat.slots import JobSpec

    p, fc = home(tmp_path), cloud(tmp_path)
    led = Ledger(p.meta, WS, policy())
    run_id = new_id("job")
    est = led.admit(
        jobs.attempt_estimate(
            fc,
            JobSpec("x", ("sleep", "30"), 1.0, 5.0),
            target="gpu",
            run_id=run_id,
            attempt=1,
            currency="USD",
            expected=None,
        ),
        requested_by=MEM,
    )
    jid = fc.submit(JobSpec("x", ("sleep", "30"), float(est.amount), 5.0))
    jobs.append(
        p.meta,
        WS,
        run_id,
        "run",
        target="gpu",
        adapter="fake_cloud",
        name="x",
        command=["sleep", "30"],
        command_digest="d",
        gpu=None,
        max_seconds=5.0,
        max_attempts=1,
        mirror=True,
        paid=True,
        member_id=MEM,
        env_keys=[],
    )
    from b14_kit import dead_runner

    jobs.append(p.meta, WS, run_id, "claim", attempt=1, runner=dead_runner())
    jobs.append(
        p.meta,
        WS,
        run_id,
        "attempt",
        attempt=1,
        job_id=jid,
        estimate_id=est.id,
        max_cost_usd=str(est.amount),
        max_seconds=5.0,
        started_at=time.time(),
        resumed_from={},
    )
    rep = jobs.sweep(
        p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=1
    )  # a 5 s cap: room to stop, pull and tear down inside it
    assert [x["resource"]["job_id"] for x in rep.leftovers] == [jid] and rep.terminated and not rep.problems
    assert not [x for x in fc.resources() if x.billing]
    assert len(rep.actuals) == 1
    j = jobs.journal(p.meta, WS, run_id)
    assert j.end["state"] == "failed" and j.actual(1)["actual_id"] == rep.actuals[0]


def test_a_machine_no_run_names_is_a_leftover(tmp_path):
    from rplat.slots import JobSpec

    p, fc = home(tmp_path), cloud(tmp_path)
    jid = fc.submit(JobSpec("stray", ("sleep", "30"), 1.0, 5.0))
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    assert [(x["resource"]["job_id"], x["why"]) for x in rep.leftovers] == [(jid, "no run's attempt names it")]
    assert len(_alerts(p)) == 1
    fc.shutdown()
