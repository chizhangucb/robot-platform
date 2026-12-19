"""B14 job runner: targets by config (fail closed), attempts through the ledger, mirror and resume, a person's yes
per attempt above the threshold, the journal's one writer per entry, and honest endings."""

from __future__ import annotations

import math
import sys
import time
from decimal import Decimal

import pytest
from a11_kit import people
from b14_kit import MEM, WS, cloud, dead_runner, drop_first, home, ledger_rows, policy, run, train_cmd

from rplat.adapters.compute.fake_cloud import FakeCloud
from rplat.improve import jobs
from rplat.improve.ledger import ApprovalNeeded, SignedInApprover, approve


# ---------------------------------------------------------------- targets


def write(home_dir, text):
    (home_dir / "compute.yaml").write_text(text)


def test_no_file_means_local_only(tmp_path):
    assert jobs.load_targets(tmp_path) == {"local": jobs.Target("local", "local")}


@pytest.mark.parametrize(
    "text,word",
    [
        ("[]", "one key, targets"),
        ("targets: {}", "one key, targets"),
        ("targets: {gpu: {adapter: fake_cloud}}\nextra: 1", "one key, targets"),
        ("targets: {Bad: {adapter: fake_cloud}}", "must match"),
        ("targets: {gpu: {adapter: nope}}", "no compute adapter"),
        ("targets: {gpu: {adapter: fake_cloud, price: 1}}", "must be a mapping with adapter"),
        ("targets: {gpu: {options: {}}}", "must be a mapping with adapter"),
        ("targets: {gpu: {adapter: fake_cloud, options: [1]}}", "options must be a mapping"),
        ("targets: [", "cannot read"),
        ("targets:\n  gpu: {adapter: fake_cloud}\n  gpu: {adapter: local}", "duplicate key 'targets.gpu'"),
    ],
)
def test_a_malformed_target_file_is_refused_by_name(tmp_path, text, word):
    write(tmp_path, text)
    with pytest.raises(jobs.JobsRefused, match=word):
        jobs.load_targets(tmp_path)


def test_a_named_settings_file_that_is_missing_is_refused(tmp_path):
    with pytest.raises(jobs.JobsRefused, match="no such compute settings file"):
        jobs.load_targets(tmp_path, tmp_path / "nope.yaml")


def test_a_fake_target_needs_allow_fakes(tmp_path, monkeypatch):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    p = home(tmp_path)
    p.config.allow_fakes = False
    with pytest.raises(jobs.JobsRefused, match="is a fake"):
        jobs.open_target(p, jobs.Target("gpu", "fake_cloud"))
    p.config.allow_fakes = True
    fc = jobs.open_target(p, jobs.Target("gpu", "fake_cloud", {"usd_per_hour": 1}))
    assert isinstance(fc, FakeCloud) and fc.root == p.home / "work" / "compute" / "gpu"


def test_an_unavailable_adapter_and_unknown_options_are_refused_by_name(tmp_path, monkeypatch):
    p = home(tmp_path)
    p.config.allow_fakes = True
    monkeypatch.delenv("RPLAT_SSH_HOST", raising=False)
    with pytest.raises(jobs.JobsRefused, match="missing env RPLAT_SSH_HOST"):
        jobs.open_target(p, jobs.Target("box", "ssh"))
    with pytest.raises(jobs.JobsRefused, match=r"takes no options \['colour'\]"):
        jobs.open_target(p, jobs.Target("gpu", "fake_cloud", {"colour": "red"}))
    with pytest.raises(jobs.JobsRefused, match="refused its options"):
        jobs.open_target(p, jobs.Target("gpu", "fake_cloud", {"usd_per_hour": "nan"}))


def test_a_paid_adapter_that_cannot_be_tracked_is_refused(tmp_path):
    from rplat.adapters.compute.fake import FakeCompute

    p = home(tmp_path)
    with pytest.raises(jobs.JobsRefused, match="cannot be tracked to termination"):
        run(p, FakeCompute(), cmd=["true"])
    assert jobs.journals(p.meta) == [] and ledger_rows(p) == []


# ---------------------------------------------------------------- arguments and money


@pytest.mark.parametrize(
    "kw,word",
    [
        (dict(name=" "), "name"),
        (dict(command=[]), "command"),
        (dict(command=["ok", ""]), "command"),
        (dict(max_seconds=math.nan), "max_seconds"),
        (dict(max_seconds=0), "max_seconds"),
        (dict(max_seconds=True), "max_seconds"),
        (dict(gpu=""), "gpu"),
        (dict(env={"A": 1}), "env"),
        (dict(max_attempts=0), "max_attempts"),
        (dict(max_attempts=11), "max_attempts"),
        (dict(workspace_id="local"), "workspace"),
        (dict(member_id="alice"), "member"),
    ],
)
def test_bad_arguments_are_refused_before_anything(tmp_path, kw, word):
    p, fc = home(tmp_path), cloud(tmp_path)
    with pytest.raises(jobs.JobsRefused, match=word):
        run(p, fc, **kw)
    assert fc.resources() == () and ledger_rows(p) == []


@pytest.mark.parametrize(
    "usd,want", [(0, "0.00"), (0.001, "0.01"), (0.01, "0.01"), (0.010000001, "0.02"), (1.0, "1.00")]
)
def test_charges_round_up_to_the_cent(usd, want):
    assert jobs.cents_up(usd) == Decimal(want)


@pytest.mark.parametrize("usd", [math.nan, math.inf, -0.01, True, "1"])
def test_a_charge_that_is_not_a_number_is_refused(usd):
    with pytest.raises(ValueError):
        jobs.cents_up(usd)


def test_the_job_is_capped_at_what_the_ledger_admitted(tmp_path):
    seen = []

    class Spy(FakeCloud):
        def submit_resumable(self, job, resume_from):
            seen.append(job.max_cost_usd)
            return super().submit_resumable(job, resume_from)

    p = home(tmp_path)
    r = run(p, Spy(root=tmp_path / "spy", usd_per_hour=36.0, poll_s=0.01), cmd=["true"], max_seconds=10)
    assert r.state == "succeeded" and seen == [float(ledger_rows(p)[0]["amount"])] == [0.1]


# ---------------------------------------------------------------- local by config, mirrored


def test_a_local_target_mirrors_and_records_free_attempts(tmp_path):
    p = home(tmp_path)
    r = jobs.run_job(
        p,
        target="local",
        name="fit",
        command=train_cmd(20, 5, 0.0),
        max_seconds=30,
        workspace_id=WS,
        member_id=MEM,
        policy=policy(cap="0.00"),
        poll_s=0.01,
        mirror_every_s=0.01,
    )
    assert r.state == "succeeded" and "final.json" in r.mirrored
    assert [(x["kind"], x["amount"], x["provider"]) for x in ledger_rows(p)] == [
        ("estimate", "0.00", "local"),
        ("actual", "0.00", "local"),
    ]


# ---------------------------------------------------------------- resume


def test_a_run_out_of_attempts_resumes_later_from_its_mirror(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    assert r.state == "failed" and "no attempts are left" in r.reason
    again = run(p, fc, resume_run=r.run_id)
    assert again.run_id == r.run_id and again.state == "succeeded"
    (a2,) = again.attempts
    assert a2.number == 2 and a2.resumed_from
    with pytest.raises(jobs.JobsRefused, match="ended succeeded"):
        run(p, fc, resume_run=r.run_id)


def test_a_resume_with_another_command_or_an_unknown_run_is_refused(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    with pytest.raises(jobs.JobsRefused, match="another command"):
        run(p, fc, cmd=train_cmd(61), resume_run=r.run_id)
    with pytest.raises(jobs.JobsRefused, match="no such run"):
        run(p, fc, resume_run="job_0000000000000000")


def test_a_mirror_that_does_not_verify_refuses_the_resume_and_costs_nothing(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    f = next(iter(jobs.journal(p.meta, WS, r.run_id).mirror().values()))
    p.blob.delete(f["key"])
    p.blob.put(f["key"], b"not the checkpoint")
    before = len(fc.resources())
    again = run(p, fc, resume_run=r.run_id)
    assert again.state == "failed" and "does not verify" in again.reason
    assert len(fc.resources()) == before, "no machine was started"
    assert ledger_rows(p)[-1]["kind"] == "actual" and ledger_rows(p)[-1]["amount"] == "0.00"


# ---------------------------------------------------------------- a person's yes, per attempt


def test_each_attempt_above_the_threshold_needs_its_own_yes(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    ppl = people(p.meta, WS)
    pol = policy(cap="5.00", ask="0.10")
    with pytest.raises(ApprovalNeeded) as e:
        run(p, fc, policy=pol)
    with pytest.raises(ApprovalNeeded, match="no approval yet"):
        run(p, fc, policy=pol, request_id=e.value.request_id)
    approve(p.meta, SignedInApprover(ppl.access, ppl.alice), e.value.request_id, WS)
    with pytest.raises(jobs.JobsRefused, match="another attempt"):
        run(p, fc, policy=pol, request_id=e.value.request_id, max_seconds=61)
    r = run(p, fc, policy=pol, request_id=e.value.request_id, before_attempt=drop_first(2))
    assert r.state == "waiting_approval" and r.request_id and r.request_id != e.value.request_id
    assert len(r.attempts) == 1 and r.attempts[0].dropped
    approve(p.meta, SignedInApprover(ppl.access, ppl.alice), r.request_id, WS)
    again = run(p, fc, policy=pol, request_id=r.request_id, resume_run=r.run_id)
    assert again.state == "succeeded" and again.attempts[0].resumed_from
    with pytest.raises(jobs.JobsRefused, match="names no new run"):
        run(p, fc, policy=pol, request_id=e.value.request_id)


def test_an_agent_cannot_say_yes(tmp_path):
    from rplat.improve.ledger import ApprovalRefused

    p, fc = home(tmp_path), cloud(tmp_path)
    ppl = people(p.meta, WS)
    with pytest.raises(ApprovalNeeded) as e:
        run(p, fc, policy=policy(cap="5.00", ask="0.10"))
    with pytest.raises(ApprovalRefused, match="agent"):
        approve(p.meta, SignedInApprover(ppl.access, ppl.agent), e.value.request_id, WS)


# ---------------------------------------------------------------- honest endings


def test_a_status_that_cannot_be_read_stops_the_job_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "STATUS_FAILURES", 3)

    class Blind(FakeCloud):
        def status(self, job_id):
            raise ConnectionError("provider unreachable")

    p = home(tmp_path)
    fc = Blind(root=tmp_path / "blind", usd_per_hour=36.0, poll_s=0.01)
    r = run(p, fc, cmd=["sleep", "30"])
    assert r.state == "failed" and "could not be read 3 times" in r.attempts[0].detail
    assert not [x for x in fc.resources() if x.billing]


def test_a_submit_that_fails_unknowably_keeps_its_estimate_outstanding(tmp_path):
    class Flaky(FakeCloud):
        def submit_resumable(self, job, resume_from):
            raise ConnectionError("timed out talking to the provider")

    p = home(tmp_path)
    r = run(p, Flaky(root=tmp_path / "flaky", usd_per_hour=36.0), cmd=["true"])
    assert r.state == "unknown" and "submit outcome unknown" in r.reason
    assert [x["kind"] for x in ledger_rows(p)] == ["estimate"], "it may have started: the estimate stays counted"
    j = jobs.journal(p.meta, WS, r.run_id)
    assert j.end is None and j.attempt_end(1) is None and j.attempts()[0].get("submit_unknown")
    assert any("submit outcome unknown" in a.data["why"] for a in jobs.leftover_alerts(p.meta, WS))


def test_an_adapter_that_refuses_the_job_costs_nothing(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, cmd=["true"], gpu="h100")
    assert r.state == "failed" and "did not start" in r.reason and "no GPU 'h100'" in r.reason
    assert [(x["kind"], x["amount"]) for x in ledger_rows(p)][-1] == ("actual", "0.00")


# ---------------------------------------------------------------- the journal


def test_two_writers_never_write_the_same_entry(tmp_path, monkeypatch):
    p = home(tmp_path)
    rid = "job_0000000000000001"
    jobs.append(p.meta, WS, rid, "run", target="gpu")
    real = jobs.journal
    calls = {"n": 0}

    def stale(meta, ws, run_id):
        j = real(meta, ws, run_id)
        calls["n"] += 1
        if calls["n"] == 1:  # another writer took entry 1 after this one read the journal
            jobs.append(meta, ws, run_id, "mirror", files={})
            return j
        return j

    monkeypatch.setattr(jobs, "journal", stale)
    jobs.append(p.meta, WS, rid, "end", state="failed")
    monkeypatch.setattr(jobs, "journal", real)
    j = jobs.journal(p.meta, WS, rid)
    assert [e["entry"] for e in j.entries] == ["run", "mirror", "end"] and not j.problems


def test_a_journal_with_a_foreign_entry_is_broken_not_guessed(tmp_path):
    from rplat.schema import Event

    p = home(tmp_path)
    rid = "job_0000000000000002"
    jobs.append(p.meta, WS, rid, "run", target="gpu")
    p.meta.put(Event(workspace_id=WS, type=jobs.JOURNAL, data={"run_id": rid, "seq": 1, "entry": "end"}))
    (row,) = jobs.list_runs(p, WS)
    assert row["state"] == "broken" and "not in the run's sequence" in row["problems"][0]


def test_list_shows_state_attempts_and_cost_so_far(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(3))
    (row,) = jobs.list_runs(p, WS)
    assert row["run_id"] == r.run_id and row["state"] == "succeeded" and row["target"] == "gpu"
    assert [a["state"] for a in row["attempts"]] == ["failed", "succeeded"] and row["attempts"][0]["dropped"]
    assert Decimal(row["spent"]) == sum(Decimal(x["amount"]) for x in ledger_rows(p) if x["kind"] == "actual")
    assert row["outstanding"] == "0.00"


# ---------------------------------------------------------------- one runner per attempt


def test_a_run_that_has_not_ended_does_not_resume(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    j = jobs.journal(p.meta, WS, r.run_id)
    rid = "job_0000000000000003"  # the same run entry with no end yet: a runner may still follow it
    jobs.append(
        p.meta, WS, rid, "run", **{k: v for k, v in j.head.items() if k not in ("run_id", "seq", "entry", "at")}
    )
    with pytest.raises(jobs.JobsRefused, match="has not ended"):
        run(p, fc, resume_run=rid)


def test_two_resumers_never_both_run_the_same_attempt(tmp_path, monkeypatch):
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    rows = len(ledger_rows(p))
    real = jobs.measured

    def other_runner_claims_first(meta, ws, *a, **k):
        jobs.append(meta, ws, r.run_id, "claim", attempt=2)  # the other resumer, between our checks and our claim
        return real(meta, ws, *a, **k)

    monkeypatch.setattr(jobs, "measured", other_runner_claims_first)
    with pytest.raises(jobs.JobsRefused, match="claimed by another runner"):
        run(p, fc, resume_run=r.run_id)
    assert len(ledger_rows(p)) == rows, "nothing was admitted for the attempt it lost"
    monkeypatch.setattr(jobs, "measured", real)
    with pytest.raises(jobs.JobsRefused, match="with no end yet"):
        run(p, fc, resume_run=r.run_id)


def test_a_claim_whose_runner_died_is_closed_by_a_sweep(tmp_path):
    import time

    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    jobs.append(p.meta, WS, r.run_id, "claim", attempt=2, runner=jobs._runner())  # this process: alive
    late = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, now=time.time() + 60 + jobs.STALE_S + 1)
    assert jobs.journal(p.meta, WS, r.run_id).attempt_end(2) is None, "its runner runs: time is no proof"
    assert any("not closed here" in x for x in late.problems)
    j = jobs.journal(p.meta, WS, r.run_id)
    jobs.append(
        p.meta, WS, r.run_id, "end", state="failed", reason="test: the claim above is withdrawn", request_id=None
    )
    jobs.append(
        p.meta,
        WS,
        r.run_id,
        "attempt_end",
        attempt=2,
        state="failed",
        detail="withdrawn",
        dropped=False,
        cost_usd=0.0,
        seconds=0.0,
    )
    jobs.append(p.meta, WS, r.run_id, "claim", attempt=3, runner=dead_runner())
    jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)  # proven gone: closed at once, no window
    j = jobs.journal(p.meta, WS, r.run_id)
    assert j.attempt_end(3)["state"] == "failed" and "no longer runs" in j.attempt_end(3)["detail"]
    assert j.attempt_end(2)["state"] == "failed" and j.end["state"] == "failed"
    again = run(p, fc, resume_run=r.run_id)
    assert again.state == "succeeded" and again.attempts[0].number == 4


def test_a_provider_whose_list_cannot_be_read_takes_no_new_paid_run(tmp_path):
    class Dark(FakeCloud):
        def resources(self):
            raise ConnectionError("provider unreachable")

    p = home(tmp_path)
    with pytest.raises(jobs.JobsRefused, match="could not be read"):
        run(p, Dark(root=tmp_path / "dark", usd_per_hour=36.0), cmd=["true"])
    assert ledger_rows(p) == []


def test_a_sweep_while_an_attempt_is_inside_submit_leaves_its_resource_alone(tmp_path):
    import threading

    class Slow(FakeCloud):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.inside, self.release = threading.Event(), threading.Event()

        def submit_resumable(self, job, resume_from):
            jid = super().submit_resumable(job, resume_from)
            self.inside.set()
            assert self.release.wait(30)
            return jid

    p = home(tmp_path)
    fc = Slow(root=tmp_path / "slow", usd_per_hour=36.0)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", run(p, fc, cmd=["true"])))
    t.start()
    try:
        assert fc.inside.wait(20)
        rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=0.2)
        assert rep.billing_leftovers == [] and rep.terminated == [] and len(rep.in_flight) == 1
        assert [r.id for r in fc.resources() if r.billing] == rep.in_flight
    finally:
        fc.release.set()
        t.join(30)
    assert out["r"].state == "succeeded"
    import time

    late = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, now=time.time() + 60 + jobs.STALE_S + 1)
    assert late.in_flight == [] and late.billing_leftovers == []


# ---------------------------------------------------------------- a charge no one can tell


class Unpriced(FakeCloud):
    """Stops its resources but cannot say what they charged (a provider that reports no price or start time)."""

    def resources(self):
        from dataclasses import replace

        return tuple(replace(r, cost_usd=0.0, cost_known=False) for r in super().resources())


def _outstanding(p):
    from rplat.improve.ledger import Ledger

    return Decimal(Ledger(p.meta, WS, policy()).summary()["outstanding"])


def test_an_attempt_whose_charge_is_unknown_keeps_its_estimate_outstanding(tmp_path):
    p = home(tmp_path)
    r = run(p, Unpriced(root=tmp_path / "u", usd_per_hour=36.0), cmd=["true"])
    assert [x["kind"] for x in ledger_rows(p)] == ["estimate"] and _outstanding(p) > 0
    assert any("cannot say what" in a.data["why"] for a in jobs.leftover_alerts(p.meta, WS))
    assert jobs.journal(p.meta, WS, r.run_id).actual(1) is None


def test_a_sweep_never_settles_an_unknown_charge_at_zero(tmp_path):
    """A fresh process sees a finished job the provider lists with no start time and no price (a cloud job API that
    reports neither)."""
    from rplat.adapters.compute._paid import Resource

    class NoPrice(FakeCloud):
        def resources(self):
            return (
                Resource(
                    id="job-1",
                    job_id="job-1",
                    state="stopped",
                    usd_per_hour=0.0,
                    cost_usd=0.0,
                    started_at=0.0,
                    cost_known=False,
                ),
            )

    p = home(tmp_path)
    fc = cloud(tmp_path)
    r = run(p, fc, cmd=["true"])
    j = jobs.journal(p.meta, WS, r.run_id)
    row = jobs.Ledger(p.meta, WS, policy()).admit(
        jobs.Estimate(
            amount=Decimal("1.00"),
            currency="USD",
            provider="cloud_jobs",
            resource="attempt",
            basis="estimate: at most 1.00",
        ),
        requested_by=MEM,
    )
    rid = "job_0000000000000009"
    jobs.append(
        p.meta, WS, rid, "run", **{k: v for k, v in j.head.items() if k not in ("run_id", "seq", "entry", "at")}
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1, runner=dead_runner())
    jobs.append(
        p.meta,
        WS,
        rid,
        "attempt",
        attempt=1,
        job_id="job-1",
        estimate_id=row.id,
        max_cost_usd="1.00",
        max_seconds=60.0,
        started_at=0.0,
        resumed_from={},
    )
    rep = jobs.sweep(p, "gpu", adapter=NoPrice(root=tmp_path / "noprice", usd_per_hour=36.0), workspace_id=WS)
    assert rep.actuals == [] and any("cannot say what job-1 charged" in x for x in rep.problems)
    assert jobs.journal(p.meta, WS, rid).actual(1) is None


# ---------------------------------------------------------------- round 1 fixes (PR 77)


def test_a_sweep_beside_the_runner_never_strands_the_run(tmp_path, monkeypatch):
    """Live lane p1_settle_race: a sweep (another process) recorded the actual between the runner's teardown and its
    own record_actual; the runner raised SpendRefused and the run never got its end."""
    from rplat.adapters.compute.fake_cloud import FakeCloud

    p, fc = home(tmp_path), cloud(tmp_path)
    other = FakeCloud(root=fc.root, usd_per_hour=fc.usd_per_hour)  # another process: the same books
    real = jobs._teardown
    seen = []

    def with_a_sweep_beside_it(adapter, job_id, s, **kw):
        out = real(adapter, job_id, s, **kw)
        seen.append(jobs.sweep(p, "gpu", adapter=other, workspace_id=WS).actuals)
        return out

    monkeypatch.setattr(jobs, "_teardown", with_a_sweep_beside_it)
    r = run(p, fc, before_attempt=drop_first(2))
    assert r.state == "succeeded" and all(seen), "the sweep got there first each time"
    j = jobs.journal(p.meta, WS, r.run_id)
    assert j.end["state"] == "succeeded" and [a.actual_id for a in r.attempts] == [x for (x,) in seen]
    assert [x["kind"] for x in ledger_rows(p)] == ["estimate", "actual", "estimate", "actual"]
    assert len(j.of("actual")) == 2, "each actual journaled once"
    assert [x["state"] for x in jobs.list_runs(p, WS)] == ["succeeded"]


class _Killed(BaseException):
    """kill -9 of the runner, at a chosen step."""


def _dead_pid() -> int:
    import subprocess
    import sys

    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_a_run_whose_runner_died_after_its_last_attempt_ended_gets_its_end_from_a_sweep(tmp_path, monkeypatch):
    """Live lane f_reconcile kill-attempt_end: the runner died right after attempt_end; a sweep settled the attempt
    but never ended the run, so jobs list said running forever and resume was refused forever."""
    import socket

    p, fc = home(tmp_path), cloud(tmp_path)
    monkeypatch.setattr(jobs, "_runner", lambda: {"host": socket.gethostname(), "pid": _dead_pid()})

    def killed(*a, **k):
        raise _Killed()

    monkeypatch.setattr(jobs, "_settle", killed)
    with pytest.raises(_Killed):
        run(p, fc, cmd=["true"])
    monkeypatch.undo()
    (j,) = jobs.journals(p.meta, WS)
    assert j.end is None and j.attempt_end(1)["state"] == "succeeded"
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=1.0)
    j = jobs.journal(p.meta, WS, j.run_id)
    assert rep.ended == [j.run_id] and j.end["state"] == "succeeded" and j.actual(1) is not None
    assert [x["state"] for x in jobs.list_runs(p, WS)] == ["succeeded"]
    assert jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS).ended == [], "ended once"


def test_a_failed_run_whose_runner_died_before_its_end_resumes_after_a_sweep(tmp_path, monkeypatch):
    """The runner died between its last actual and the end entry: the next sweep ends it, then resume works."""
    import socket

    p, fc = home(tmp_path), cloud(tmp_path)
    monkeypatch.setattr(jobs, "_runner", lambda: {"host": socket.gethostname(), "pid": _dead_pid()})
    real = jobs.append

    def dies_at_the_end(meta, ws, rid, entry, **kw):
        if entry == "end":
            raise _Killed()
        return real(meta, ws, rid, entry, **kw)

    monkeypatch.setattr(jobs, "append", dies_at_the_end)
    with pytest.raises(_Killed):
        run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    monkeypatch.undo()
    (j,) = jobs.journals(p.meta, WS)
    assert j.end is None and j.actual(1) is not None
    assert [x["state"] for x in jobs.list_runs(p, WS)] == ["running"]
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    assert rep.ended == [j.run_id] and jobs.journal(p.meta, WS, j.run_id).end["state"] == "failed"
    again = run(p, fc, resume_run=j.run_id)
    assert again.state == "succeeded" and again.attempts[0].number == 2 and again.attempts[0].resumed_from


def test_a_live_runner_is_never_ended_under_it(tmp_path, monkeypatch):
    """Every attempt settled and no end yet, but the runner still runs (this process): a sweep leaves the run alone,
    and a runner whose run was ended by someone else claims nothing more."""
    p, fc = home(tmp_path), cloud(tmp_path)
    real = jobs.append
    ended = []

    def sweep_before_each_claim(meta, ws, rid, entry, **kw):
        if entry == "claim" and kw.get("attempt") == 2:
            ended.append(jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS).ended)
        return real(meta, ws, rid, entry, **kw)

    monkeypatch.setattr(jobs, "append", sweep_before_each_claim)
    r = run(p, fc, before_attempt=drop_first(2))
    assert r.state == "succeeded" and ended == [[]]
    monkeypatch.undo()
    r2 = run(p, fc, before_attempt=drop_first(2), max_attempts=1)
    real_append = jobs.append

    def someone_ends_it_first(meta, ws, rid, entry, **kw):
        if entry == "claim" and kw.get("unless") is not None:
            real_append(meta, ws, rid, "end", state="failed", reason="ended by a sweep", request_id=None)
        return real_append(meta, ws, rid, entry, **kw)

    monkeypatch.setattr(jobs, "append", someone_ends_it_first)
    with pytest.raises(jobs.JobsRefused, match="ended by someone else"):
        run(p, fc, resume_run=r2.run_id)


def test_a_resource_another_target_owns_is_never_swept_here(tmp_path):
    """Codex probe cross_target: two targets on one provider account; sweeping gpu-b --terminate cancelled gpu-a's
    live paid job, because ownership was looked up in gpu-b's journals only."""
    import time

    p = home(tmp_path)
    fc = cloud(tmp_path)
    shared = FakeCloud(root=fc.root, usd_per_hour=fc.usd_per_hour)  # gpu-b: the same account
    from rplat.slots import JobSpec

    spec = JobSpec("live fit", ("sleep", "30"), 1.0, 60.0)
    rid = "job_00000000000000a1"
    est = jobs.attempt_estimate(fc, spec, target="gpu-a", run_id=rid, attempt=1, currency="USD", expected=None)
    row = jobs.Ledger(p.meta, WS, policy()).admit(est, requested_by=MEM)
    jobs.append(
        p.meta,
        WS,
        rid,
        "run",
        target="gpu-a",
        adapter="fake_cloud",
        name="live fit",
        paid=True,
        max_seconds=60.0,
        member_id=MEM,
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1)
    jid = fc.submit(spec)
    try:
        jobs.append(
            p.meta,
            WS,
            rid,
            "attempt",
            attempt=1,
            job_id=jid,
            estimate_id=row.id,
            max_seconds=60.0,
            started_at=time.time(),
        )
        assert jobs.sweep(p, "gpu-a", adapter=fc, workspace_id=WS).in_flight != []
        other = jobs.sweep(p, "gpu-b", adapter=shared, workspace_id=WS, terminate=True, teardown_s=0.2)
        assert other.terminated == [] and other.leftovers == [] and other.billing_leftovers == []
        assert [x["target"] for x in other.elsewhere] == ["gpu-a"]
        assert fc.status(jid).state == "running"
        # its attempt ended: still gpu-a's to judge, never gpu-b's
        jobs.append(
            p.meta,
            WS,
            rid,
            "attempt_end",
            attempt=1,
            state="succeeded",
            detail="",
            dropped=False,
            cost_usd=0.0,
            seconds=1.0,
        )
        late = jobs.sweep(
            p,
            "gpu-b",
            adapter=shared,
            workspace_id=WS,
            terminate=True,
            teardown_s=0.2,
            now=time.time() + 60 + jobs.STALE_S + 1,
        )
        assert late.terminated == [] and late.leftovers == [] and fc.status(jid).state == "running"
    finally:
        fc.cancel(jid)


def test_a_claim_on_another_target_keeps_an_unnamed_resource_in_flight(tmp_path):
    """The same defect one step earlier: while gpu-a's runner is inside submit (claimed, not yet named), gpu-b's
    sweep --terminate must not stop the resource it is starting."""
    p = home(tmp_path)
    fc = cloud(tmp_path)
    shared = FakeCloud(root=fc.root, usd_per_hour=fc.usd_per_hour)
    from rplat.slots import JobSpec

    rid = "job_00000000000000a2"
    jobs.append(
        p.meta,
        WS,
        rid,
        "run",
        target="gpu-a",
        adapter="fake_cloud",
        name="fit",
        paid=True,
        max_seconds=60.0,
        member_id=MEM,
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1)
    jid = fc.submit(JobSpec("fit", ("sleep", "30"), 1.0, 60.0))
    try:
        rep = jobs.sweep(p, "gpu-b", adapter=shared, workspace_id=WS, terminate=True, teardown_s=0.2)
        assert rep.terminated == [] and rep.billing_leftovers == [] and len(rep.in_flight) == 1
        assert fc.status(jid).state == "running"
    finally:
        fc.cancel(jid)


def _unpullable(tmp_path, fails_after_done: int | None = None, names=None):
    """A fake whose pulls fail once its job ended (all of them, or the first ``fails_after_done``)."""

    class Unpullable(FakeCloud):
        failed = 0

        def pull_checkpoints(self, job_id, dest):
            if self.status(job_id).done and (fails_after_done is None or self.failed < fails_after_done):
                self.failed += 1
                if names is not None:
                    from rplat.adapters.compute._paid import CheckpointsUnmirrored

                    raise CheckpointsUnmirrored("rsync could not read the checkpoint directory", names=names)
                raise RuntimeError("rsync could not read the checkpoint directory")
            return super().pull_checkpoints(job_id, dest)

    return Unpullable(root=tmp_path / "u", usd_per_hour=36.0, poll_s=0.01)


def test_checkpoints_the_last_pull_could_not_mirror_keep_their_machine_only_inside_the_cap(tmp_path):
    """R2: a last pull that failed after the job ended keeps the machine (alerted) and tries again, but only inside
    the cap. At the cap the machine is stopped, the loss is journaled and alerted by name, the run ends failed
    (round 1 terminated nothing and left the loss to a later sweep)."""
    import time

    p = home(tmp_path)
    fc = _unpullable(tmp_path, names=["final.ckpt"])
    t0 = time.time()
    r = run(p, fc, cmd=["true"], max_seconds=3, mirror_every_s=0.2)
    took = time.time() - t0
    (a,) = r.attempts
    assert r.state == "failed" and "lost ['final.ckpt']" in r.reason, r.reason
    assert a.lost == ["final.ckpt"] and "kept no longer" in a.unmirrored and fc.failed > 1, "kept and pulled again"
    assert took < 3 + 1.0 + 1.0, f"stopped inside its cap ({took:.2f} s)"
    assert a.actual_id is not None and not [x for x in fc.resources() if x.billing]
    whys = [x.data["why"] for x in jobs.leftover_alerts(p.meta, WS)]
    assert any(w.startswith("its checkpoints are not mirrored yet") for w in whys), whys
    assert any(w.startswith("checkpoints lost") and "final.ckpt" in w for w in whys), whys
    j = jobs.journal(p.meta, WS, r.run_id)
    assert j.attempt_end(1)["lost"] == ["final.ckpt"] and j.end["state"] == "failed"
    assert [x["lost"] for x in jobs.list_runs(p, WS)[0]["attempts"]] == [["final.ckpt"]]


def test_a_pull_that_recovers_inside_the_cap_loses_nothing(tmp_path):
    p = home(tmp_path)
    fc = _unpullable(tmp_path, fails_after_done=2)
    r = run(p, fc, max_seconds=30, mirror_every_s=0.05)
    (a,) = r.attempts
    assert r.state == "succeeded" and not a.unmirrored and a.lost is None, r.reason
    assert fc.failed == 2 and "final.json" in jobs.journal(p.meta, WS, r.run_id).mirror()


def test_checkpoints_that_cannot_be_named_are_said_lost_not_hidden(tmp_path):
    p = home(tmp_path)
    fc = _unpullable(tmp_path)
    r = run(p, fc, cmd=["true"], max_seconds=2, mirror_every_s=0.2)
    assert r.state == "failed" and "which files were lost cannot be told" in r.reason, r.reason


def test_a_kept_machine_that_bills_is_stopped_before_it_passes_what_was_admitted(tmp_path):
    """Lane kept.sh: with a leak, a kept machine billed 0.31 against a 0.15 cap while the ledger said 0.10. Now it
    is kept only while what it charged plus a teardown stays under its estimate, and the runner's teardown asks
    again when the provider ignores the first terminate."""
    p = home(tmp_path)
    fc = _unpullable(tmp_path)
    r = run(
        p,
        fc,
        cmd=["true"],
        max_seconds=8,
        mirror_every_s=0.2,
        before_attempt=lambda a, n: a.leak_next(ignored_terminates=1),
    )
    (a,) = r.attempts
    assert r.state == "failed" and a.unmirrored and a.leftovers == [], r.reason
    (res,) = [x for x in fc.resources() if x.job_id == a.job_id]
    assert not res.billing, "asked again: stopped"
    rows = ledger_rows(p)
    est = next(x for x in rows if x["kind"] == "estimate")
    act = next(x for x in rows if x["kind"] == "actual")
    assert res.cost_usd <= float(est["amount"]) and Decimal(act["amount"]) <= Decimal(est["amount"]), (res, est)


# ---------------------------------------------------------------- round 2: never ended while it could run; one writer


def test_a_slow_runner_is_never_ended_by_a_sweep(tmp_path):
    """Lane slow4 / slow_s1: a sweep ended a live but slow runner's attempt (quiet 120 s, or its claim stale):
    a succeeded attempt saved as failed, two attempt_end and two end entries. Time is no proof: its runner (this
    process) runs, so a sweep, however late it thinks it is, writes no end for it."""
    import threading
    import time

    p, fc = home(tmp_path), cloud(tmp_path)
    gate, done = threading.Event(), threading.Event()

    class Slow(FakeCloud):
        def status(self, job_id):
            st = super().status(job_id)
            if st.done and threading.current_thread() is not threading.main_thread():
                done.set()
                gate.wait(20)  # the job succeeded; its runner is slow to notice
            return st

    sc = Slow(root=fc.root, usd_per_hour=36.0, poll_s=0.01)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", run(p, sc, cmd=["true"], max_seconds=60)), daemon=True)
    t.start()
    assert done.wait(20)
    # past the old 120 s quiet window; past its cap plus STALE_S (there a billing machine would be stopped: R1)
    for later, stop in ((130.0, True), (60 + jobs.STALE_S + 5, False)):
        jobs.sweep(p, "gpu", adapter=sc, workspace_id=WS, terminate=stop, now=time.time() + later)
        j = jobs.journals(p.meta)[0]
        assert j.attempt_end(1) is None and j.end is None and j.actual(1) is None, "an end under a live runner"
    gate.set()
    t.join(30)
    r = out["r"]
    j = jobs.journal(p.meta, WS, r.run_id)
    assert r.state == "succeeded" and j.attempt_end(1)["state"] == "succeeded", r.reason
    assert len(j.of("attempt_end")) == 1 and len(j.of("end")) == 1 and len(j.of("actual")) == 1


def test_each_ending_is_written_once(tmp_path):
    """R4: attempt_end and end are each written once; a second writer sees the first and writes nothing, and a
    runner whose run was ended under it reports that end, not its own."""
    p, fc = home(tmp_path), cloud(tmp_path)
    r = run(p, fc, cmd=["true"])
    assert (
        jobs._end_attempt(
            p.meta, WS, r.run_id, 1, state="failed", detail="late", dropped=False, cost_usd=0.0, seconds=0.0
        )
        is None
    )
    j = jobs.journal(p.meta, WS, r.run_id)
    assert jobs._end_run(p.meta, WS, r.run_id, -1, state="failed", reason="late", request_id=None) is None
    j = jobs.journal(p.meta, WS, r.run_id)
    assert len(j.of("attempt_end")) == 1 and len(j.of("end")) == 1 and j.end["state"] == "succeeded"


def _orphan(p, fc, cmd):
    """An attempt whose runner died mid-attempt: journaled, its machine billing, its claim naming a dead pid."""
    import time

    from rplat.improve.ledger import Ledger
    from rplat.schema import new_id
    from rplat.slots import JobSpec

    run_id = new_id("job")
    est = Ledger(p.meta, WS, policy()).admit(
        jobs.attempt_estimate(
            fc,
            JobSpec("x", tuple(cmd), 1.0, 30.0),
            target="gpu",
            run_id=run_id,
            attempt=1,
            currency="USD",
            expected=None,
        ),
        requested_by=MEM,
    )
    jid = fc.submit_resumable(JobSpec("x", tuple(cmd), float(est.amount), 30.0), None)
    jobs.append(
        p.meta,
        WS,
        run_id,
        "run",
        target="gpu",
        adapter="fake_cloud",
        name="x",
        command=list(cmd),
        command_digest="d",
        gpu=None,
        max_seconds=30.0,
        max_attempts=1,
        mirror=True,
        paid=True,
        member_id=MEM,
        env_keys=[],
    )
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
        max_seconds=30.0,
        started_at=time.time(),
        resumed_from={},
    )
    for _ in range(100):
        if list(fc.root.rglob("a.ckpt")):
            break
        time.sleep(0.05)
    return run_id


WRITES = ["sh", "-c", 'echo w > "$RPLAT_CHECKPOINT_DIR/a.ckpt"; sleep 30']


def test_a_sweep_mirrors_a_dead_runners_checkpoints_before_it_stops_the_machine(tmp_path):
    p, fc = home(tmp_path), cloud(tmp_path)
    run_id = _orphan(p, fc, WRITES)
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=5)
    j = jobs.journal(p.meta, WS, run_id)
    assert rep.terminated and "a.ckpt" in j.mirror() and not j.of("mirror_failed"), rep.problems
    assert j.attempt_end(1)["state"] == "failed" and not j.attempt_end(1).get("unmirrored")


def test_a_sweep_that_cannot_mirror_before_it_stops_says_what_was_lost(tmp_path, monkeypatch):
    p, fc = home(tmp_path), cloud(tmp_path)
    run_id = _orphan(p, fc, WRITES)
    from rplat.adapters.compute._paid import CheckpointsUnmirrored

    def broken(job_id, dest):
        raise CheckpointsUnmirrored("the copy failed", names=["a.ckpt"])

    monkeypatch.setattr(fc, "pull_checkpoints", broken)
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=5)
    j = jobs.journal(p.meta, WS, run_id)
    assert rep.terminated and any("lost ['a.ckpt']" in x for x in rep.problems), rep.problems
    assert j.attempt_end(1)["lost"] == ["a.ckpt"] and j.end["state"] == "failed"
    whys = [e.data["why"] for e in jobs.leftover_alerts(p.meta, WS)]
    assert sum(w.startswith("checkpoints lost") for w in whys) == 1, whys
    jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=5)
    assert sum(e.data["why"].startswith("checkpoints lost") for e in jobs.leftover_alerts(p.meta, WS)) == 1


def test_a_sweep_in_another_process_mirrors_a_dead_runners_checkpoints(tmp_path):
    """Live proof C: the sweep runs in a new process, whose adapter never started the job; its pull failed (no job)
    and the checkpoints were called lost. The fake finds the job's disk through the provider's books."""
    p, fc = home(tmp_path), cloud(tmp_path)
    run_id = _orphan(p, fc, ["sh", "-c", 'echo w > "$RPLAT_CHECKPOINT_DIR/b.ckpt"; sleep 30'])
    fresh = FakeCloud(root=fc.root, usd_per_hour=36.0, poll_s=0.01)
    rep = jobs.sweep(p, "gpu", adapter=fresh, workspace_id=WS, terminate=True, teardown_s=5)
    j = jobs.journal(p.meta, WS, run_id)
    assert rep.terminated and "b.ckpt" in j.mirror() and not j.of("mirror_failed"), rep.problems
    fc.shutdown()


# ---------------------------------------------------------------- round 3 fixes (PR 77)


def test_a_sweep_pulls_again_while_the_cap_has_room_before_it_calls_checkpoints_lost(tmp_path, monkeypatch):
    """Round 3 probe_sweep_transient_mirror: one failed pull 30 s before the cap and the sweep destroyed the machine
    and called a.ckpt lost. The pull is tried again while the cap has room."""
    p, fc = home(tmp_path), cloud(tmp_path)
    run_id = _orphan(p, fc, WRITES)
    from rplat.adapters.compute._paid import CheckpointsUnmirrored

    real, pulls = fc.pull_checkpoints, []

    def flaky(job_id, dest):
        pulls.append(job_id)
        if len(pulls) == 1:
            raise CheckpointsUnmirrored("a transient copy failure", names=["a.ckpt"])
        return real(job_id, dest)

    monkeypatch.setattr(fc, "pull_checkpoints", flaky)
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=1)
    j = jobs.journal(p.meta, WS, run_id)
    assert len(pulls) == 2 and rep.terminated and "a.ckpt" in j.mirror(), rep.problems
    assert not j.of("mirror_failed") and not j.attempt_end(1).get("unmirrored")
    fc.shutdown()


def test_a_sweep_stops_the_job_before_its_last_pull_so_a_save_on_sigterm_is_mirrored(tmp_path):
    """Round 3 ssh_sweep_race (here on the fake cloud): the sweep pulled, then terminated, so what the job wrote after
    the pull (a save in its SIGTERM handler) was never mirrored and no loss was recorded. Now it stops the job first,
    then pulls."""
    p, fc = home(tmp_path), cloud(tmp_path)
    writer = (
        "import os, signal, sys, time\nd = os.environ['RPLAT_CHECKPOINT_DIR']\n"
        "def save(n):\n    open(os.path.join(d, '.t'), 'w').write(n)\n"
        "    os.replace(os.path.join(d, '.t'), os.path.join(d, n))\n"
        "signal.signal(signal.SIGTERM, lambda *a: (save('on-term.ckpt'), sys.exit(0)))\n"
        "save('a.ckpt')\ntime.sleep(30)\n"
    )
    run_id = _orphan(p, fc, [sys.executable, "-c", writer])
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, terminate=True, teardown_s=1)
    j = jobs.journal(p.meta, WS, run_id)
    assert rep.terminated and {"a.ckpt", "on-term.ckpt"} <= set(j.mirror()), (sorted(j.mirror()), rep.problems)
    assert not j.of("mirror_failed")
    fc.shutdown()


def test_a_kept_machines_slow_pull_is_cut_off_inside_what_was_admitted(tmp_path, monkeypatch):
    """Round 3 r1_slow_kept: the job ended, its last pull failed, the machine was kept (it bills: a leak) and a pull
    with no time limit ran past the cap: 0.62 charged against 0.60 admitted. Every pull on a kept machine now gets
    the time the money left allows; when it runs out the machine is stopped and the loss recorded."""
    import threading

    p, fc = home(tmp_path), cloud(tmp_path)
    release, calls = threading.Event(), []
    real = fc.pull_checkpoints

    def slow_after_the_end(job_id, dest):
        if fc.status(job_id).done:
            calls.append(job_id)
            if len(calls) > 1:
                release.wait(30)  # a copy that hangs
            raise RuntimeError("checkpoint pull failed (injected, after the job ended)")
        return real(job_id, dest)

    monkeypatch.setattr(fc, "pull_checkpoints", slow_after_the_end)
    t0 = time.monotonic()
    try:
        r = run(
            p,
            fc,
            cmd=train_cmd(steps=10, every=5, sleep_s=0.01),
            max_seconds=4,
            before_attempt=lambda ad, n: ad.leak_next(),
        )
    finally:
        release.set()
    took = time.monotonic() - t0
    (a,) = r.attempts
    (inst,) = [x for x in fc.resources() if x.job_id == a.job_id]
    admitted = Decimal(ledger_rows(p)[0]["amount"])
    assert r.state == "failed" and a.unmirrored and not inst.billing, r.reason
    assert Decimal(str(inst.cost_usd)) <= admitted and took < 4 + 2, (inst.cost_usd, admitted, took)
    fc.shutdown()


def test_a_submit_whose_answer_is_lost_follows_the_job_it_names(tmp_path):
    """Round 3 ssh_slow_supervisor, the runner side: a submit that raised was called failed with no job while the
    job could still start, and a resume then ran a second copy. A submit that names its job is followed to its end."""
    from rplat.adapters.compute._paid import SubmitUnknown

    class LostAnswer(FakeCloud):
        def submit_resumable(self, job, resume_from):
            jid = super().submit_resumable(job, resume_from)
            raise SubmitUnknown("the provider's answer was lost", job_id=jid)

    p = home(tmp_path)
    fc = LostAnswer(root=tmp_path / "lost", usd_per_hour=36.0, poll_s=0.01)
    r = run(p, fc, cmd=train_cmd(steps=20, every=5, sleep_s=0.01))
    (a,) = r.attempts
    j = jobs.journal(p.meta, WS, r.run_id)
    assert r.state == "succeeded" and a.job_id and j.attempts()[0]["job_id"] == a.job_id, r.reason
    assert j.attempts()[0].get("submit_unknown") and "final.json" in j.mirror()
    assert not [x for x in fc.resources() if x.billing]
    fc.shutdown()


def test_a_submit_whose_job_cannot_be_named_is_never_ended_by_a_sweep_or_resumed(tmp_path):
    """The rule behind ssh_slow_supervisor for an adapter that cannot name the job: no end, no resume, and a sweep
    after its runner died does not end it either (a free target, where no charge needs settling, included)."""

    class Flaky(FakeCloud):
        def submit_resumable(self, job, resume_from):
            raise ConnectionError("timed out talking to the provider")

    p, fc = home(tmp_path), Flaky(root=tmp_path / "flaky", usd_per_hour=36.0)
    r = run(p, fc, cmd=["true"])
    assert jobs.list_runs(p, WS)[0]["attempts"][0]["state"] == "unknown"
    with pytest.raises(jobs.JobsRefused, match="has not ended"):
        run(p, cloud(tmp_path), cmd=["true"], resume_run=r.run_id)
    rid = "job_0000000000000055"  # the same, on a free target, its runner proven gone
    jobs.append(
        p.meta,
        WS,
        rid,
        "run",
        target="gpu",
        adapter="ssh",
        name="x",
        command=["true"],
        command_digest="d",
        gpu=None,
        max_seconds=60.0,
        max_attempts=1,
        mirror=True,
        paid=False,
        member_id=MEM,
        env_keys=[],
    )
    jobs.append(p.meta, WS, rid, "claim", attempt=1, runner=dead_runner())
    jobs.append(
        p.meta,
        WS,
        rid,
        "attempt",
        attempt=1,
        job_id=None,
        estimate_id="cost_0000000000000001",
        max_cost_usd="0.00",
        max_seconds=60.0,
        submitted_at=0.0,
        started_at=0.0,
        resumed_from={},
        submit_unknown="ConnectionError: lost",
    )
    rep = jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    j = jobs.journal(p.meta, WS, rid)
    assert j.attempt_end(1) is None and j.end is None and any("outcome is unknown" in x for x in rep.problems)
