"""J1: paid jobs and stranded estimates (CHI-1026, CHI-1070, CHI-1016).

Each test fails on main before this batch: a hand settlement of a stranded estimate (ledger and ``jobs close``),
a claim's estimate shown by ``jobs list``, exit 1 when a charge cannot be told, a resumed run listed as running, a
claim that hides leftovers only while a submit can last, a zombie runner counted gone, a cancel that is not
confirmed never ending the attempt, a sweep that keeps the state the adapter said, and the run headline."""

from __future__ import annotations

import contextlib
import json
import socket
import subprocess
import sys
from decimal import Decimal

import pytest
from b14_kit import MEM, WS, cloud, dead_runner, drop_first, ledger_rows, policy, run
from b14_kit import home as _bare_home
from typer.testing import CliRunner

from rplat.adapters.compute.fake_cloud import FakeCloud
from rplat.cli import build_app
from rplat.improve import jobs
from rplat.improve.ledger import ApprovalRefused, Estimate, Ledger, NoSignedInMember, SignedInApprover, SpendRefused
from rplat.slots import JobSpec


def _member(meta) -> None:
    """MEM, a member of WS in this home (a hand settlement is asked by a member of the workspace)."""
    from rplat.schema import Member

    if meta.try_get(Member, MEM) is None:
        meta.put(Member(id=MEM, workspace_id=WS, kind="person", display_name="settler"))


def home(tmp_path):
    p = _bare_home(tmp_path)
    _member(p.meta)
    return p


class Killed(BaseException):
    """A runner killed outright (kill -9): no handler of its own runs."""


def _estimate(amount: str = "1.00") -> Estimate:
    return Estimate(amount=Decimal(amount), currency="USD", provider="fake_cloud", resource="a job", basis="test price")


def _outstanding(p) -> Decimal:
    return Decimal(Ledger(p.meta, WS, policy()).summary()["outstanding"])


# ---------------------------------------------------------------- settling a stranded estimate (CHI-1016)


def test_a_stranded_estimate_is_settled_by_hand_at_its_estimate_and_says_so(tmp_path):
    p = home(tmp_path)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate("1.00"), requested_by=MEM)
    assert _outstanding(p) == Decimal("1.00")
    for bad in ({"reason": " "}, {"member_id": "bob"}):
        with pytest.raises(SpendRefused):
            led.settle(est.id, "1.00", **{"reason": "killed -9", "member_id": MEM, **bad})
    with pytest.raises(SpendRefused, match="no estimate"):
        led.settle("cost_0000000000000000", "1.00", reason="x", member_id=MEM)
    row = led.settle(est.id, "1.00", reason="queue job killed -9 before its actual", member_id=MEM)
    assert row.kind == "actual" and row.amount == Decimal("1.00") and row.recorded_by == MEM
    (_, act) = Ledger(p.meta, WS, policy()).summary()["rows"]
    assert act["against"] == est.id and act["settled"]["reason"] == "queue job killed -9 before its actual"
    assert act["settled"]["by"] == MEM and _outstanding(p) == 0
    with pytest.raises(SpendRefused, match="already has its actual"):
        led.settle(est.id, "1.00", reason="again", member_id=MEM)


def test_settling_below_the_estimate_frees_money_so_it_needs_a_signed_in_person(tmp_path):
    from a11_kit import people

    p = home(tmp_path)
    ppl = people(p.meta, WS)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate("2.00"), requested_by=MEM)
    with pytest.raises(SpendRefused, match="needs a person"):
        led.settle(est.id, "0.50", reason="cost from the bill", member_id=MEM)
    for approver, code in (
        (NoSignedInMember(), "no_signed_in_member"),
        (SignedInApprover(ppl.access, ppl.agent), "agent_cannot_approve"),
        (SignedInApprover(ppl.access, ppl.oscar), "missing_role"),
        (SignedInApprover(ppl.access, None), "not_signed_in"),
    ):
        with pytest.raises(ApprovalRefused) as e:
            led.settle(est.id, "0.50", reason="cost from the bill", member_id=MEM, approver=approver)
        assert e.value.code == code
    assert _outstanding(p) == Decimal("2.00"), "nothing was recorded by a refused settlement"
    row = led.settle(
        est.id, "0.50", reason="cost from the bill", member_id=MEM, approver=SignedInApprover(ppl.access, ppl.alice)
    )
    assert row.recorded_by == ppl.alice_member and row.amount == Decimal("0.50")
    settled = Ledger(p.meta, WS, policy()).summary()["rows"][-1]["settled"]
    assert settled["by"] == ppl.alice_member and settled["asked_by"] == MEM and settled["estimate"] == "2.00"


def test_an_actual_recorded_while_a_settlement_waits_for_its_person_wins(tmp_path):
    """Check then act: the settlement reads the ledger, asks its person, then writes. An actual recorded in between
    (the runner or a sweep) is the one kept; the settlement is refused under the ledger lock, not written twice."""
    p = home(tmp_path)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate("2.00"), requested_by=MEM)

    class Slow:
        def person(self, meta, workspace_id):
            Ledger(p.meta, WS, policy()).record_actual(est.id, "1.25", recorded_by=MEM)
            return {"member_id": MEM, "subject": "alice", "roles": ["admin"]}

    with pytest.raises(SpendRefused, match="already has its actual"):
        led.settle(est.id, "0.50", reason="cost from the bill", member_id=MEM, approver=Slow())
    rows = Ledger(p.meta, WS, policy()).summary()["rows"]
    assert [r["kind"] for r in rows] == ["estimate", "actual"] and rows[1]["amount"] == "1.25"


def test_an_estimate_a_compute_attempt_admitted_is_settled_only_through_jobs_close(tmp_path):
    p = home(tmp_path)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate(), requested_by=MEM, run=("job_0000000000000007", 1))
    assert Ledger(p.meta, WS, policy()).state().rows[0].run_id == "job_0000000000000007"
    with pytest.raises(SpendRefused, match="rplat jobs close job_0000000000000007 --attempt 1"):
        led.settle(est.id, "1.00", reason="x", member_id=MEM)
    with pytest.raises(SpendRefused, match="not a run id"):
        led.admit(_estimate(), requested_by=MEM, run=("ws_x", 0))


@pytest.fixture
def cli(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    (h / "compute.yaml").write_text("targets:\n  gpu:\n    adapter: fake_cloud\n    options: {usd_per_hour: 36}\n")
    (h / "improve.yaml").write_text('spend:\n  total_cap: "5.00"\n  ask_above: "5.00"\n')
    monkeypatch.setenv("RPLAT_HOME", str(h))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.delenv("RPLAT_LOGIN", raising=False)
    monkeypatch.delenv("RPLAT_TOKEN", raising=False)

    from rplat.platform import Platform

    _member(Platform().meta)

    def go(*args, code=0):
        r = CliRunner().invoke(build_app(), [str(a) for a in args])
        assert r.exit_code == code, r.output
        return r

    return go


def test_rplat_ledger_settle(cli):
    from rplat.platform import Platform
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    p = Platform()
    led = Ledger(p.meta, LOCAL_WORKSPACE_ID, policy())
    est = led.admit(_estimate("1.00"), requested_by=MEM)
    linked = led.admit(_estimate("1.00"), requested_by=MEM, run=("job_0000000000000008", 1))
    assert (
        "needs a person"
        in cli("ledger", "settle", est.id, "--amount", "0", "--reason", "x", "--member", MEM, code=2).output
    )
    assert (
        "rplat jobs close"
        in cli("ledger", "settle", linked.id, "--amount", "1.00", "--reason", "x", "--member", MEM, code=2).output
    )
    out = cli("ledger", "settle", est.id, "--amount", "1.00", "--reason", "killed", "--member", MEM).output
    assert f"settled {est.id} by hand" in out
    assert json.loads(cli("ledger", "--json").stdout)["outstanding"] == "1.00"  # the linked one only


# ---------------------------------------------------------------- jobs close (CHI-1026, CHI-1070)


def test_a_runner_killed_after_admission_shows_its_estimate_and_a_person_closes_it(tmp_path, monkeypatch):
    """CHI-1026: a runner that dies after its estimate is admitted and before it names the attempt left the
    estimate outstanding forever, named by no attempt; jobs list said spent 0.00 with nothing outstanding."""
    p, fc = home(tmp_path), cloud(tmp_path)
    monkeypatch.setattr(jobs, "_runner", dead_runner)

    def killed(*a, **k):
        raise Killed()

    monkeypatch.setattr(jobs, "_one_attempt", killed)
    with pytest.raises(Killed):
        run(p, fc, cmd=["true"])
    monkeypatch.undo()
    (est,) = ledger_rows(p)
    (row,) = jobs.list_runs(p, WS)
    assert row["outstanding"] == est["amount"] and row["spent"] == "0.00"
    assert [(a["attempt"], a["state"], a["estimate"]) for a in row["attempts"]] == [(1, "claimed", est["amount"])]
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)  # the runner is gone: the claim is closed ...
    j = jobs.journal(p.meta, WS, row["run_id"])
    assert j.attempt_end(1)["state"] == "failed" and _outstanding(p) == Decimal(est["amount"]), rep.problems
    for again in (rep, jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)):  # ... and its estimate is said each time
        assert [x for x in again.problems if est["id"] in x and "rplat jobs close" in x], again.problems
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=row["run_id"],
        attempt=1,
        amount="0",
        reason="runner killed before it submitted",
        member_id=MEM,
        adapter=fc,
        policy=policy(),
    )
    assert done.wrote_actual and done.amount == est["amount"] and _outstanding(p) == 0  # no job named: never below
    assert "at least its estimate" in done.note
    j = jobs.journal(p.meta, WS, row["run_id"])
    assert j.actual(1)["closed_by"] == MEM and j.end["state"] == "failed"  # the sweep ended the run already
    assert done.run_end is None and jobs.list_runs(p, WS)[0]["attempts"][0]["actual"] == est["amount"]
    assert jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS).problems == []
    with pytest.raises(jobs.JobsRefused, match="already ended"):
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=row["run_id"],
            attempt=1,
            amount=est["amount"],
            reason="x",
            member_id=MEM,
            adapter=fc,
            policy=policy(),
        )


def test_an_unknown_submit_is_closed_by_hand_only_once_nothing_could_be_its_machine(tmp_path, monkeypatch):
    """CHI-1070: a submit that failed without naming its job left the run unknown, its estimate outstanding, with
    no command to close it."""

    class Flaky(FakeCloud):
        def submit_resumable(self, job, resume_from):
            raise ConnectionError("timed out talking to the provider")

    p = home(tmp_path)
    flaky = Flaky(root=tmp_path / "books", usd_per_hour=36.0)
    r = run(p, flaky, cmd=["true"])
    assert r.state == "unknown"
    args = dict(
        workspace_id=WS,
        run_id=r.run_id,
        attempt=1,
        reason="the provider shows nothing for it",
        member_id=MEM,
        adapter=flaky,
        policy=policy(),
    )
    (est,) = ledger_rows(p)
    with pytest.raises(jobs.JobsRefused, match="its runner is this process"):
        jobs.close_attempt(p, amount=est["amount"], **args)
    monkeypatch.setattr(jobs, "_runner_state", lambda c: ("unknown", "its runner ran on 'other-host'"))
    stray = FakeCloud(root=tmp_path / "books", usd_per_hour=36.0)
    jid = stray.submit(JobSpec(name="stray", command=("sleep", "60"), max_cost_usd=1.0, max_seconds=60))
    try:
        with pytest.raises(jobs.JobsRefused, match="no attempt names"):
            jobs.close_attempt(p, amount=est["amount"], **args)
    finally:
        stray.cancel(jid)
        for x in stray.resources():
            stray.terminate(x.id)
    done = jobs.close_attempt(p, amount="0.00", approver=NoSignedInMember(), **args)  # Round 2: at its estimate
    assert done.amount == est["amount"] and "at least its estimate" in done.note
    j = jobs.journal(p.meta, WS, r.run_id)
    assert done.attempt_end["closed_by"] == MEM and j.end["state"] == "failed" and _outstanding(p) == 0
    assert [a["state"] for a in jobs.list_runs(p, WS)[0]["attempts"]] == ["failed"]


def test_cost_unknown_exits_1_for_run_list_and_sweep(cli, monkeypatch):
    """CHI-1026: jobs run, list and sweep all exited 0 when a charge could not be told; list printed "cannot check"
    and then "nothing"."""
    from dataclasses import replace

    real_teardown, real = jobs._teardown, FakeCloud.resources
    told = {"no": False}  # from the teardown on, the provider cannot tell what a stopped machine charged

    def unpriced(*a, **k):
        stopped, billing, problem = real_teardown(*a, **k)
        told["no"] = True
        return [replace(x, cost_usd=0.0, cost_known=False) for x in stopped], billing, problem

    def resources(self):
        return tuple(
            replace(x, cost_usd=0.0, cost_known=False) if told["no"] and not x.billing else x for x in real(self)
        )

    monkeypatch.setattr(jobs, "_teardown", unpriced)
    monkeypatch.setattr(FakeCloud, "resources", resources)
    out = cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "fit",
        "--max-seconds",
        "10",
        "--member",
        MEM,
        "--teardown-s",
        "1",
        "--",
        "true",
        code=1,
    ).stdout
    assert out.startswith("succeeded BUT COST UNKNOWN") and "rplat jobs close" in out
    listed = cli("jobs", "list", code=1).output
    assert "cannot say what" in listed and "nothing" not in listed.split("still running:")[-1]
    assert "cannot say what" in cli("jobs", "sweep", code=1).output


def test_the_headline_never_says_plain_succeeded_when_the_teardown_is_unconfirmed(cli, monkeypatch):
    monkeypatch.setattr(
        jobs,
        "_teardown",
        lambda *a, **k: ([], [], "the provider's resources could not be read: RuntimeError: injected"),
    )
    out = cli(
        "jobs",
        "run",
        "--on",
        "gpu",
        "--name",
        "fit",
        "--max-seconds",
        "10",
        "--member",
        MEM,
        "--teardown-s",
        "1",
        "--",
        "true",
        code=1,
    ).stdout
    assert out.startswith("succeeded BUT TEARDOWN UNCONFIRMED: run job_"), out


# ---------------------------------------------------------------- what jobs list and a sweep say


def test_a_run_being_resumed_lists_as_running(tmp_path):
    """CHI-1026: during a resume, jobs list showed the run failed while attempt 2 ran."""
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    assert r.state == "failed" and jobs.list_runs(p, WS)[0]["state"] == "failed"
    seen = []
    again = run(p, fc, resume_run=r.run_id, before_attempt=lambda a, n: seen.append(jobs.list_runs(p, WS)[0]))
    assert again.state == "succeeded"
    assert seen[0]["state"] == "running" and "resumed at attempt 2" in seen[0]["reason"]
    assert jobs.list_runs(p, WS)[0]["state"] == "succeeded"


def test_an_open_claim_hides_an_unnamed_resource_only_while_a_submit_can_last(tmp_path):
    """CHI-1026: an open claim hid unnamed billing resources for its cap plus 120 s, days with a 7-day cap."""
    p, fc = home(tmp_path), cloud(tmp_path)
    rid = "job_0000000000000021"
    jobs.append(p.meta, WS, rid, "run", target="gpu", max_seconds=jobs.MAX_SECONDS, mirror=True, paid=True)
    claim = jobs.append(p.meta, WS, rid, "claim", attempt=1, runner=jobs._runner())  # alive: this process
    jid = fc.submit(JobSpec(name="stray", command=("sleep", "60"), max_cost_usd=1.0, max_seconds=60))
    try:
        assert len(jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS).in_flight) == 1  # it may be the claim's
        late = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, now=claim["at"] + jobs.SUBMIT_S + jobs.STALE_S + 1)
        assert late.in_flight == [] and len(late.billing_leftovers) == 1
    finally:
        fc.cancel(jid)
        fc.shutdown()


def test_a_zombie_runner_is_gone_and_a_live_pid_is_not_called_the_runner(tmp_path):
    """CHI-1070 round 3: a zombie runner pid read as alive; a reused pid was said to be the runner that still runs."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"], stdout=subprocess.PIPE)
    try:
        assert proc.stdout.read() == b""  # EOF: it exited; never waited for, so it is a zombie until reaped
        for _ in range(200):  # ps lists it as a zombie once the exit is through
            if jobs._zombie(proc.pid):
                break
        state, why = jobs._runner_state({"runner": {"host": socket.gethostname(), "pid": proc.pid}})
        assert state == "gone" and "zombie" in why
    finally:
        proc.wait()
        proc.stdout.close()
    live = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        state, why = jobs._runner_state({"runner": {"host": socket.gethostname(), "pid": live.pid}})
        assert state == "alive" and "or one that took its pid" in why
    finally:
        live.communicate(b"")


def test_a_cancel_that_is_not_confirmed_never_ends_the_attempt(tmp_path, monkeypatch):
    """CHI-1070: past its cap, or after 20 unreadable statuses, the attempt was recorded failed after a cancel that
    may not have stopped the job, so the run ended and could be resumed beside it."""
    monkeypatch.setattr(jobs, "STATUS_FAILURES", 3)

    class Stuck(FakeCloud):
        def status(self, job_id):
            raise ConnectionError("provider unreachable")

        def cancel(self, job_id):
            raise ConnectionError("provider unreachable")

        def terminate(self, resource_id):
            return None  # the provider ignores it

    p = home(tmp_path)
    fc = Stuck(root=tmp_path / "stuck", usd_per_hour=36.0, poll_s=0.01)
    try:
        r = run(p, fc, cmd=["sleep", "30"])
        j = jobs.journal(p.meta, WS, r.run_id)
        assert r.state == "unknown" and "not confirmed stopped" in r.attempts[0].detail, r.reason
        assert j.attempt_end(1) is None and j.end is None and _outstanding(p) > 0
        with pytest.raises(jobs.JobsRefused, match="has not ended"):
            run(p, cloud(tmp_path), resume_run=r.run_id)
    finally:
        for jid in list(fc._jobs):
            with contextlib.suppress(Exception):
                FakeCloud.cancel(fc, jid)
        for x in FakeCloud.resources(fc):
            FakeCloud.terminate(fc, x.id)


def test_a_sweep_keeps_the_state_the_adapter_said_for_a_runner_killed_before_its_end(tmp_path, monkeypatch):
    """CHI-1070 round 3: a runner killed just before it wrote its attempt's end was settled failed by a sweep, so
    a resume paid again for a job that had succeeded."""
    p, fc = home(tmp_path), cloud(tmp_path)
    monkeypatch.setattr(jobs, "_runner", dead_runner)

    def killed(*a, **k):
        raise Killed()

    monkeypatch.setattr(jobs, "_finish", killed)
    monkeypatch.setattr(jobs, "_interrupted", lambda *a, **k: None)
    with pytest.raises(Killed):
        run(p, fc, cmd=["true"])
    monkeypatch.undo()
    (row,) = jobs.list_runs(p, WS)
    j = jobs.journal(p.meta, WS, row["run_id"])
    assert j.of("outcome")[0]["state"] == "succeeded" and j.attempt_end(1) is None
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    j = jobs.journal(p.meta, WS, row["run_id"])
    assert j.attempt_end(1)["state"] == "succeeded" and rep.ended == [row["run_id"]], rep.problems
    assert j.end["state"] == "succeeded" and _outstanding(p) == 0


def test_a_person_ends_a_settled_run_whose_runner_was_on_another_host(cli, monkeypatch):
    """CHI-1070 round 3: a sweep never ends what a runner on another host left, and nothing let a person override
    it. Here every attempt ended and settled and the run has no end: jobs list exits 1, jobs close ends it."""
    with monkeypatch.context() as m:
        m.setattr(jobs, "_runner", lambda: {"host": "other-host", "pid": 4242})
        m.setattr(jobs, "_end_run", lambda *a, **k: None)  # its runner died before it wrote the end
        cli(
            "jobs",
            "run",
            "--on",
            "gpu",
            "--name",
            "fit",
            "--max-seconds",
            "10",
            "--member",
            MEM,
            "--teardown-s",
            "1",
            "--",
            "true",
            code=1,
        )
    listed = json.loads(cli("jobs", "list", "--json", code=1).stdout)
    (run_,) = listed["runs"]
    assert run_["state"] == "running" and any("other-host" in x for r in listed["providers"] for x in r["problems"])
    out = cli(
        "jobs",
        "close",
        run_["run_id"],
        "--attempt",
        "1",
        "--amount",
        "0",
        "--reason",
        "the box rebooted",
        "--member",
        MEM,
    ).stdout
    assert "run ended succeeded" in out
    assert cli("jobs", "list").stdout.rstrip().endswith("nothing")
    cli(
        "jobs", "close", run_["run_id"], "--attempt", "1", "--amount", "0", "--reason", "again", "--member", MEM, code=2
    )


# ---------------------------------------------------------------- Grok self-check findings


def _orphan_claim(p, rid, *, attempt_entry: bool, est_amount: str = "1.00", runner=None, job_id="fc-settled"):
    """A paid run on gpu whose runner, on another host (or ``runner``), left attempt 1 with no end; its estimate
    linked to it."""
    import time

    est = Ledger(p.meta, WS, policy()).admit(_estimate(est_amount), requested_by=MEM, run=(rid, 1))
    jobs.append(
        p.meta,
        WS,
        rid,
        "run",
        target="gpu",
        adapter="fake_cloud",
        name="fit",
        command=["true"],
        command_digest="d",
        max_seconds=60.0,
        max_attempts=1,
        mirror=False,
        paid=True,
        member_id=MEM,
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1, runner=runner or {"host": "other-host", "pid": 4242})
    if attempt_entry:
        jobs.append(
            p.meta,
            WS,
            rid,
            "attempt",
            attempt=1,
            job_id=job_id,
            estimate_id=est.id,
            max_cost_usd=est_amount,
            max_seconds=60.0,
            submitted_at=time.time(),
            started_at=time.time(),
            resumed_from={},
        )
    return est


class _Listed:
    """A provider listing ``rs``; its job's status is ``state`` (over, by default)."""

    def __init__(self, rs=(), state="succeeded"):
        self.rs, self.state = list(rs), state

    def resources(self):
        return list(self.rs)

    def status(self, job_id):
        from rplat.slots import JobStatus

        if self.state is None:
            raise ConnectionError("provider unreachable")
        return JobStatus(job_id, self.state)


def test_a_hand_close_keeps_the_state_the_adapter_said(tmp_path):
    """A runner on another host died after the adapter said succeeded: jobs close wrote the attempt and the run
    failed, and a failed run resumes, so the job was paid for again."""
    p, rid = home(tmp_path), "job_00000000000000c1"
    _orphan_claim(p, rid, attempt_entry=True)
    jobs.append(
        p.meta,
        WS,
        rid,
        "outcome",
        attempt=1,
        state="succeeded",
        detail="exit status 0",
        cost_usd=0.01,
        unmirrored="",
        lost=None,
    )
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="1.00",
        reason="its host died",
        member_id=MEM,
        adapter=_Listed(),
        policy=policy(),
    )
    assert done.attempt_end["state"] == "succeeded" and "had said it succeeded" in done.attempt_end["detail"]
    assert done.run_end["state"] == "succeeded" and jobs.journal(p.meta, WS, rid).end["state"] == "succeeded"


def test_settling_below_the_estimate_reads_its_person_again_in_the_step_that_writes(tmp_path):
    """The person was read once, before the ledger write, and not pinned: a role removed in between still freed
    money under the cap."""
    from a11_kit import people

    from rplat.schema import Role, derived_id

    p = home(tmp_path)
    ppl = people(p.meta, WS)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate("2.00"), requested_by=MEM)
    role = p.meta.get(Role, derived_id("role", ppl.alice_member, "engineer"))
    led._before_commit = lambda: p.meta.put(role.model_copy(update={"name": "operator"}))
    with pytest.raises(SpendRefused, match="no longer holds a role with train:run"):
        led.settle(
            est.id, "0.50", reason="cost from the bill", member_id=MEM, approver=SignedInApprover(ppl.access, ppl.alice)
        )
    assert _outstanding(p) == Decimal("2.00")


def test_a_close_below_the_estimate_asks_its_person_before_it_reads_the_provider(tmp_path):
    """The provider was read, then the yes: a machine that started billing in between was missed and the estimate
    settled at 0.00. The yes comes first now; a stand-in approver that is no member is refused at the write. (Round
    2: only a runner proven gone with its job named can settle below the estimate, so that is the case here.)"""
    import time

    from rplat.adapters.compute._paid import Resource

    p, rid = home(tmp_path), "job_00000000000000c2"
    _orphan_claim(p, rid, attempt_entry=True, est_amount="2.00", runner=dead_runner())
    listed = _Listed()

    class YesThenBill:
        def person(self, meta, workspace_id):
            if not listed.rs and not getattr(self, "billed", False):
                self.billed = True
                listed.rs.append(
                    Resource(
                        id="i-late",
                        job_id="fc-settled",
                        state="running",
                        usd_per_hour=36.0,
                        cost_usd=0.0,
                        started_at=time.time(),
                    )
                )
            return {"member_id": MEM, "subject": "alice", "roles": ["engineer"]}

    yes = YesThenBill()
    with pytest.raises(jobs.JobsRefused, match="i-late"):
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="0.00",
            reason="nothing listed",
            member_id=MEM,
            approver=yes,
            adapter=listed,
            policy=policy(),
        )
    assert _outstanding(p) == Decimal("2.00")
    listed.rs[:] = [_priced("fc-settled", 0.0)]  # stopped, priced: only that lets a close go below the estimate
    with pytest.raises(jobs.JobsRefused, match="settling off the estimate"):  # no signed-in person here
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="0.00",
            reason="nothing listed",
            member_id=MEM,
            approver=yes,
            adapter=listed,
            policy=policy(),
        )
    assert _outstanding(p) == Decimal("2.00")


# ---------------------------------------------------------------- PR 112 round 1 (live lane: money past the cap)


def _alice(p):
    from a11_kit import people

    ppl = people(p.meta, WS)
    return SignedInApprover(ppl.access, ppl.alice)


def _priced(job_id: str, usd: float, state: str = "stopped"):
    from rplat.adapters.compute._paid import Resource

    return Resource(id=f"i-{job_id}", job_id=job_id, state=state, usd_per_hour=36.0, cost_usd=usd, started_at=0.0)


def test_a_runner_whose_attempt_was_closed_during_its_submit_stops_its_job_and_records_the_charge(tmp_path):
    """Round 1 blocker 1: a close (at 0.00) while a runner on another host was inside submit; the runner then
    journaled its attempt anyway, ran the job, and it billed against a 0.00 actual. Now the attempt entry is
    written only if the attempt has no end: the runner cancels and tears the job down, records what the provider
    charged beyond the 0.00, and alerts."""
    p, fc = home(tmp_path), cloud(tmp_path)
    yes = _alice(p)

    class ClosedMeanwhile(FakeCloud):
        def submit_resumable(self, job, resume_from):
            jid = super().submit_resumable(job, resume_from)
            (j,) = jobs.journals(p.meta, WS)
            led = Ledger(p.meta, WS, policy())
            est = led.state().rows[-1]
            led.settle(
                est.entry.id, "0.00", reason="closed while submitting", member_id=MEM, approver=yes, run=(j.run_id, 1)
            )
            jobs._end_attempt(
                p.meta,
                WS,
                j.run_id,
                1,
                state="failed",
                dropped=False,
                cost_usd=0.0,
                seconds=0.0,
                closed_by=MEM,
                detail="closed by hand",
            )
            return jid  # it bills (a cent per started second) before the runner sees the close

    sc = ClosedMeanwhile(root=fc.root, usd_per_hour=36.0, poll_s=0.01)
    r = run(p, sc, cmd=["sleep", "30"])
    j = jobs.journal(p.meta, WS, r.run_id)
    assert [a.get("closed") for a in j.attempts()] == [True], "its job is journaled under it, marked closed"
    assert all(not x.billing for x in sc.resources()), "its job is torn down"
    charged = sum(x.cost_usd for x in sc.resources())
    rows = ledger_rows(p)
    assert charged > 0 and rows[-1]["adds_to"] == rows[-2]["id"], rows
    assert Decimal(Ledger(p.meta, WS, policy()).summary()["actuals"]) == jobs.cents_up(charged)
    from rplat.schema import Event

    whys = [e.data.get("why", "") for e in p.meta.find(Event, type=jobs.LEFTOVER)]
    assert any("a job started under a closed attempt" in w for w in whys)
    assert any("charged more than its actual" in w for w in whys)


@pytest.mark.parametrize("job_named", [False, True])
def test_a_close_of_an_attempt_with_no_job_named_or_its_runner_elsewhere_never_frees_money_below_its_estimate(
    tmp_path, monkeypatch, job_named
):
    """Round 2 blocker 1: the 420 s wait was timed by the other host's journal clock (skewed, or a submit slower
    than the window), and once past it a close at 0.00 freed the estimate while that runner's job billed. Now no
    clock gates it: such a close records at least the estimate, even with a person signed in."""
    monkeypatch.setattr(jobs, "SUBMIT_S", 0.0)  # past any window: the other host's clock ran ahead
    monkeypatch.setattr(jobs, "STALE_S", 0.0)
    p, rid = home(tmp_path), "job_00000000000000d1"
    _orphan_claim(p, rid, attempt_entry=job_named)
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="0.00",
        reason="nothing listed",
        member_id=MEM,
        approver=_alice(p),
        adapter=_Listed(),
        policy=policy(),
    )
    s = Ledger(p.meta, WS, policy()).summary()
    assert done.amount == "1.00" and s["actuals"] == "1.00" and "at least its estimate" in done.note, (done, s)
    assert done.attempt_end["cost_usd"] == 1.0


def test_a_close_is_refused_while_the_runner_runs_here_even_after_its_attempt_ended(tmp_path):
    """Round 1 blocker 2: the live-runner check applied only while the attempt had no end; a runner between its
    attempt_end and its actual lost its actual to the hand amount."""
    import time

    p = home(tmp_path)
    rid = "job_00000000000000d2"
    est = Ledger(p.meta, WS, policy()).admit(_estimate("1.00"), requested_by=MEM, run=(rid, 1))
    jobs.append(
        p.meta,
        WS,
        rid,
        "run",
        target="gpu",
        adapter="fake_cloud",
        name="fit",
        max_seconds=60.0,
        paid=True,
        member_id=MEM,
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1, runner=jobs._runner())  # this process: alive
    jobs.append(
        p.meta,
        WS,
        rid,
        "attempt",
        attempt=1,
        job_id="fc-x",
        estimate_id=est.id,
        max_seconds=60.0,
        started_at=time.time(),
    )
    jobs._end_attempt(p.meta, WS, rid, 1, state="succeeded", dropped=False, cost_usd=0.09, seconds=1.0)
    with pytest.raises(jobs.JobsRefused, match="its runner is this process"):
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="1.00",
            reason="x",
            member_id=MEM,
            adapter=_Listed([_priced("fc-x", 0.09)]),
            policy=policy(),
        )
    assert _outstanding(p) == Decimal("1.00")


@pytest.mark.parametrize(
    "given, charge, total",
    [("0.05", 0.09, "0.09"), ("1.00", 1.004, "1.01"), ("1.00", 7.5, "7.50"), ("0.20", 0.09, "0.20")],
)
def test_a_close_records_at_least_what_the_provider_says_the_job_charged(tmp_path, given, charge, total):
    """Round 1 blocker 2 and Grok: the provider's list (read by the close) priced the stopped job above the amount
    given (0.09 against 0.05; a clamp cents up past the estimate; a leak far past it) and the close recorded the
    amount, which then stuck. It records max(amount, the charge whole cents up), the excess as a shortfall. (Its
    runner is proven gone: one elsewhere never settles below the estimate, round 2.)"""
    p, rid = home(tmp_path), "job_00000000000000d3"
    _orphan_claim(p, rid, attempt_entry=True, runner=dead_runner())
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        reason="from the bill",
        member_id=MEM,
        approver=_alice(p),
        adapter=_Listed([_priced("fc-settled", charge)]),
        policy=policy(),
        amount=given,
    )
    s = Ledger(p.meta, WS, policy()).summary()
    assert done.amount == total and s["actuals"] == total and s["outstanding"] == "0.00", (done, s)
    assert ("more than the" in done.note) == (Decimal(total) > Decimal(given))
    assert [r["amount"] for r in s["rows"] if r["kind"] == "actual"] == [total], "one write, never a low one first"
    assert jobs.list_runs(p, WS)[0]["spent"] == total


@pytest.mark.parametrize("state", ["running", "pending", None])
def test_a_close_is_refused_while_the_adapter_does_not_say_its_job_is_over(tmp_path, state):
    """Grok: close never asked the adapter, so a job running but missing from the provider's list was closed."""
    p, rid = home(tmp_path), "job_00000000000000d6"
    _orphan_claim(p, rid, attempt_entry=True)
    with pytest.raises(jobs.JobsRefused, match="stop it first|cannot be read"):
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="1.00",
            reason="x",
            member_id=MEM,
            adapter=_Listed([], state=state),
            policy=policy(),
        )
    assert _outstanding(p) == Decimal("1.00")


def test_a_charge_above_an_actual_already_written_is_recorded_and_alerted(tmp_path):
    """Round 1 blocker 2: _record_actual silently kept a hand actual below what the provider charged."""
    from rplat.schema import Event

    p, rid = home(tmp_path), "job_00000000000000d4"
    est = _orphan_claim(p, rid, attempt_entry=True)
    led = Ledger(p.meta, WS, policy())
    led.settle(est.id, "0.00", reason="looked idle", member_id=MEM, approver=_alice(p), run=(rid, 1))
    row, wrote = jobs._record_actual(led, p.meta, WS, rid, 1, est.id, 0.09, MEM, "attempt 1: succeeded")
    assert not wrote and row.amount == Decimal("0.00")
    s = Ledger(p.meta, WS, policy()).summary()
    assert s["ok"] and s["actuals"] == "0.09" and s["outstanding"] == "0.00"
    assert [r["amount"] for r in s["rows"] if r["kind"] == "actual"] == ["0.00", "0.09"]
    assert jobs.list_runs(p, WS)[0]["spent"] == "0.09"
    assert any("charged more than its actual" in e.data.get("why", "") for e in p.meta.find(Event, type=jobs.LEFTOVER))
    jobs._record_actual(led, p.meta, WS, rid, 1, est.id, 0.09, MEM, "again")  # once only
    assert Ledger(p.meta, WS, policy()).summary()["actuals"] == "0.09"


def test_a_settlement_off_the_estimate_either_way_needs_a_person_and_a_real_member(tmp_path):
    """Round 1 item 3: above the estimate needed no person and had no bound (1,000,000.00 froze all spend), and a
    well-formed member id that is no member was taken."""
    p = home(tmp_path)
    led = Ledger(p.meta, WS, policy())
    est = led.admit(_estimate("1.00"), requested_by=MEM)
    for amt in ("1.01", "1000000.00"):
        with pytest.raises(SpendRefused, match="above its estimate.*needs a person"):
            led.settle(est.id, amt, reason="x", member_id=MEM)
    with pytest.raises(SpendRefused, match="not a member of workspace"):
        led.settle(est.id, "1.00", reason="x", member_id="mem_0000000000000001")
    with pytest.raises(SpendRefused, match="settled amount"):
        led.settle(est.id, "1,000", reason="x", member_id=MEM)
    assert _outstanding(p) == Decimal("1.00")
    assert led.settle(est.id, "1.20", reason="the bill", member_id=MEM, approver=_alice(p)).amount == Decimal("1.20")


def test_rplat_ledger_settle_with_a_bad_amount_is_refused_not_a_traceback(cli):
    from rplat.platform import Platform
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    p = Platform()
    est = Ledger(p.meta, LOCAL_WORKSPACE_ID, policy()).admit(_estimate("1.00"), requested_by=MEM)
    out = cli("ledger", "settle", est.id, "--amount", "abc", "--reason", "x", "--member", MEM, code=2).output
    assert "refused" in out and "Traceback" not in out


def test_a_close_of_an_estimate_already_settled_says_its_amount_is_not_used_and_journals_the_ledger_figure(tmp_path):
    """Round 1 item 5: the given amount was ignored without a word, and the attempt end said that amount, not the
    ledger's."""
    p, rid = home(tmp_path), "job_00000000000000d5"
    est = _orphan_claim(p, rid, attempt_entry=True)
    Ledger(p.meta, WS, policy()).settle(est.id, "1.00", reason="first", member_id=MEM, run=(rid, 1))
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="0.30",
        reason="second",
        member_id=MEM,
        adapter=_Listed(),
        policy=policy(),
    )
    assert "already settled at 1.00" in done.note and "0.30 given is not used" in done.note
    assert done.attempt_end["cost_usd"] == 1.0 and done.amount == "1.00"


def test_an_interrupted_runner_whose_cancel_is_not_confirmed_writes_no_end(tmp_path):
    """Grok: _interrupted wrote attempt_end and the run's end after a cancel nothing confirmed (the cap-cancel path
    already did not): the run could be resumed beside a job that still ran."""
    p, fc = home(tmp_path), cloud(tmp_path)

    class Stuck(FakeCloud):
        def cancel(self, job_id):
            raise ConnectionError("provider unreachable")

        def terminate(self, resource_id):
            raise ConnectionError("provider unreachable")

    sc = Stuck(root=fc.root, usd_per_hour=36.0, poll_s=0.01)

    def interrupt(adapter, n):  # the runner is interrupted (Ctrl-C) while it follows the job
        def status(job_id):
            raise KeyboardInterrupt()

        adapter.status = status

    try:
        with pytest.raises(KeyboardInterrupt):
            run(p, sc, cmd=["sleep", "30"], before_attempt=interrupt, teardown_s=0.2)
        (j,) = jobs.journals(p.meta)
        assert j.attempt_end(1) is None and j.end is None and j.actual(1) is None, j.entries
        assert _outstanding(p) > 0
        assert any(e.get("problem", "").count("not confirmed stopped") for e in j.of("leftover"))
    finally:
        for r in FakeCloud.resources(sc):
            FakeCloud.terminate(sc, r.id)


# ---------------------------------------------------------------- PR 112 round 2 (live lane)


def test_a_job_started_under_a_closed_attempt_that_will_not_stop_is_journaled_so_a_sweep_stops_and_charges_it(tmp_path):
    """Round 2 blocker 2: the runner cancelled a job that ignored the cancel, its teardown found it billing and
    stopped there, and no attempt named the job: a sweep terminated it as an unnamed leftover and never charged it,
    so the ledger kept the 0.00 close below what the provider billed (and jobs list said job None)."""
    p, fc = home(tmp_path), cloud(tmp_path)
    yes = _alice(p)

    class Deaf(FakeCloud):
        deaf = True

        def submit_resumable(self, job, resume_from):
            jid = super().submit_resumable(job, resume_from)
            (j,) = jobs.journals(p.meta, WS)  # a close at 0.00, as jobs close writes it, while the submit ran
            led = Ledger(p.meta, WS, policy())
            est = led.state().rows[-1]
            row = led.settle(
                est.entry.id, "0.00", reason="closed while submitting", member_id=MEM, approver=yes, run=(j.run_id, 1)
            )
            jobs.append(
                p.meta,
                WS,
                j.run_id,
                "actual",
                attempt=1,
                actual_id=row.id,
                amount="0.00",
                provider_usd=None,
                closed_by=MEM,
            )
            jobs._end_attempt(
                p.meta,
                WS,
                j.run_id,
                1,
                state="failed",
                dropped=False,
                cost_usd=0.0,
                seconds=0.0,
                closed_by=MEM,
                detail="closed by hand",
            )
            return jid

        def cancel(self, job_id):
            return self.status(job_id) if self.deaf else super().cancel(job_id)

        def terminate(self, resource_id):
            if not self.deaf:
                super().terminate(resource_id)

    sc = Deaf(root=fc.root, usd_per_hour=36.0, poll_s=0.01)
    try:
        r = run(p, sc, cmd=["sleep", "30"], teardown_s=0.2)
        (a,) = jobs.journal(p.meta, WS, r.run_id).attempts()
        assert a.get("closed") and a["job_id"] in {x.job_id for x in sc.resources() if x.billing}
        assert jobs.list_runs(p, WS)[0]["attempts"][0]["job_id"] == a["job_id"]
        sc.deaf = False
        rep = jobs.sweep(p, "gpu", adapter=sc, workspace_id=WS, terminate=True, teardown_s=5.0)
        assert [x["run_id"] for x in rep.leftovers] == [r.run_id] and rep.terminated, rep
        assert all(not x.billing for x in sc.resources())
        charged = jobs.cents_up(sum(x.cost_usd for x in sc.resources()))
        s = Ledger(p.meta, WS, policy()).summary()
        assert charged > 0 and Decimal(s["actuals"]) == charged and s["outstanding"] == "0.00", (charged, s)
        assert jobs.list_runs(p, WS)[0]["spent"] == str(charged)
        jobs.sweep(p, "gpu", adapter=sc, workspace_id=WS)  # once only
        assert Decimal(Ledger(p.meta, WS, policy()).summary()["actuals"]) == charged
    finally:
        sc.deaf = False
        for jid in list(sc._jobs):
            with contextlib.suppress(Exception):
                sc.cancel(jid)
        for x in sc.resources():
            sc.terminate(x.id)


def test_a_close_refuses_to_end_an_attempt_whose_journal_moved_while_it_ran(tmp_path, monkeypatch):
    """Round 2 blocker 3: the close read the journal once and ended the attempt if it had no end yet, so a job the
    runner journaled meanwhile (its submit returned) was ended unseen. The end goes only onto the journal as read."""
    monkeypatch.setattr(jobs, "SUBMIT_S", 0.0)  # no window (round 2 dropped it): the race itself is what is shown
    monkeypatch.setattr(jobs, "STALE_S", 0.0)
    p, rid = home(tmp_path), "job_00000000000000e1"
    _orphan_claim(p, rid, attempt_entry=False)
    est = Ledger(p.meta, WS, policy()).state().rows[0].entry

    class Meanwhile(_Listed):
        def resources(self):  # the runner elsewhere journals its job while the close reads the provider
            if not jobs.journal(p.meta, WS, rid).attempts():
                jobs.append(
                    p.meta,
                    WS,
                    rid,
                    "attempt",
                    attempt=1,
                    job_id="fc-late",
                    estimate_id=est.id,
                    max_cost_usd="1.00",
                    max_seconds=60.0,
                    started_at=0.0,
                    resumed_from={},
                )
            return super().resources()

    with pytest.raises(jobs.JobsRefused, match=r"journal moved.*attempt \(entry 2\)"):
        jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="1.00",
            reason="nothing listed",
            member_id=MEM,
            adapter=Meanwhile(),
            policy=policy(),
        )
    j = jobs.journal(p.meta, WS, rid)
    assert j.attempt_end(1) is None and j.end is None
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="1.00",
        reason="again",
        member_id=MEM,
        adapter=_Listed(),
        policy=policy(),
    )  # judged again, with fc-late seen
    assert done.attempt_end["closed_by"] == MEM and _outstanding(p) == 0


def test_a_close_with_a_fresh_adapter_falls_back_to_the_providers_list_for_a_job_it_cannot_name(tmp_path):
    """Round 2 item 4: jobs close opens its own adapter, which cannot name a job another process started (status
    raises KeyError), so every close of a named job was refused forever. It now goes by the provider's list: refused
    only while that lists the job billing."""
    p, fc = home(tmp_path), cloud(tmp_path)
    jid = fc.submit(JobSpec(name="other", command=("sleep", "60"), max_cost_usd=1.0, max_seconds=60))
    try:
        rid = "job_00000000000000e2"
        _orphan_claim(p, rid, attempt_entry=True, job_id=jid)
        args = dict(
            workspace_id=WS, run_id=rid, attempt=1, amount="1.00", reason="host died", member_id=MEM, policy=policy()
        )
        with pytest.raises(jobs.JobsRefused, match="still billing"):
            jobs.close_attempt(p, adapter=FakeCloud(root=fc.root, usd_per_hour=36.0), **args)
        fc.cancel(jid)
        fresh = FakeCloud(root=fc.root, usd_per_hour=36.0)  # as the CLI opens it: knows the books, not the job
        with pytest.raises(KeyError):
            fresh.status(jid)
        done = jobs.close_attempt(p, adapter=fresh, **args)
        assert done.wrote_actual and _outstanding(p) == 0
    finally:
        with contextlib.suppress(Exception):
            fc.cancel(jid)
        for x in fc.resources():
            fc.terminate(x.id)


# ---------------------------------------------------------------- PR 112 round 3 (live lane)


@pytest.mark.parametrize("listed", [False, True])
def test_a_close_through_an_adapter_that_cannot_name_the_job_frees_money_only_on_a_list_that_prices_it(
    tmp_path, listed
):
    """Round 3 blocker: with status raising KeyError the list alone decided, and a lagging list that showed nothing
    for a job still billing let a close at 0.00 free the estimate (spent 5.48 of 5.00). Now only a list showing the
    job's resources stopped with a known charge lets it go below the estimate; showing nothing, it records the
    estimate."""
    p, fc = home(tmp_path), cloud(tmp_path)
    jid = fc.submit(JobSpec(name="other", command=("true",), max_cost_usd=1.0, max_seconds=60))
    try:
        fc.wait(jid)
        rid = "job_00000000000000f1"
        _orphan_claim(p, rid, attempt_entry=True, job_id=jid, runner=dead_runner())
        fresh = FakeCloud(root=fc.root if listed else tmp_path / "lagging", usd_per_hour=36.0)  # as the CLI opens it
        done = jobs.close_attempt(
            p,
            workspace_id=WS,
            run_id=rid,
            attempt=1,
            amount="0.00",
            reason="host died",
            member_id=MEM,
            approver=_alice(p),
            adapter=fresh,
            policy=policy(),
        )
        charge = jobs.cents_up(sum(x.cost_usd for x in fc.resources()))
        assert done.amount == (str(charge) if listed else "1.00"), done
        assert ("at least its estimate" in done.note) == (not listed)
    finally:
        for x in fc.resources():
            fc.terminate(x.id)


def test_a_close_below_the_charge_writes_the_charge_once_so_no_estimate_slips_in_between(tmp_path, monkeypatch):
    """Grok round 3, 1: the close wrote the low actual, then a shortfall row. Between the two the ledger showed only
    the low figure, so another estimate was admitted and the shortfall then took the workspace past its cap."""
    p, rid = home(tmp_path), "job_00000000000000f2"
    _orphan_claim(p, rid, attempt_entry=True, runner=dead_runner())
    admitted = []

    def then_fill_the_cap(real):
        def wrapped(self, *a, **k):
            row = real(self, *a, **k)
            free = Decimal("5.00") - Ledger(p.meta, WS, policy()).state().committed
            if not admitted and free > 0:  # another run admits all the cap the ledger now shows free
                admitted.append(Ledger(p.meta, WS, policy()).admit(_estimate(str(free)), requested_by=MEM))
            return row

        return wrapped

    monkeypatch.setattr(Ledger, "settle", then_fill_the_cap(Ledger.settle))
    monkeypatch.setattr(Ledger, "record_actual", then_fill_the_cap(Ledger.record_actual))
    jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="0.05",
        reason="from the bill",
        member_id=MEM,
        approver=_alice(p),
        adapter=_Listed([_priced("fc-settled", 0.09)]),
        policy=policy(),
    )
    monkeypatch.undo()
    s = Ledger(p.meta, WS, policy()).summary()
    assert s["actuals"] == "0.09" and Decimal(s["committed"]) <= Decimal("5.00"), s


@pytest.mark.parametrize("cost_known", [False, True])
def test_a_close_below_the_estimate_needs_the_provider_to_have_priced_the_stopped_job(tmp_path, cost_known):
    """Grok round 3, 2: a stopped resource the provider had not priced yet counted 0, so a named job with its runner
    gone closed at 0.00 and freed its estimate before the charge was known."""
    from dataclasses import replace

    p, rid = home(tmp_path), "job_00000000000000f3"
    _orphan_claim(p, rid, attempt_entry=True, runner=dead_runner())
    stopped = replace(_priced("fc-settled", 0.09 if cost_known else 0.0), cost_known=cost_known)
    done = jobs.close_attempt(
        p,
        workspace_id=WS,
        run_id=rid,
        attempt=1,
        amount="0.00",
        reason="from the bill",
        member_id=MEM,
        approver=_alice(p),
        adapter=_Listed([stopped]),
        policy=policy(),
    )
    assert done.amount == ("0.09" if cost_known else "1.00"), done
