"""B14 job runner: targets by config (fail closed), attempts through the ledger, mirror and resume, a person's yes
per attempt above the threshold, the journal's one writer per entry, and honest endings."""
from __future__ import annotations

import math
from decimal import Decimal

import pytest
from a11_kit import people
from b14_kit import MEM, WS, cloud, drop_first, home, ledger_rows, policy, run, train_cmd

from rplat.adapters.compute.fake_cloud import FakeCloud
from rplat.improve import jobs
from rplat.improve.ledger import ApprovalNeeded, SignedInApprover, approve


# ---------------------------------------------------------------- targets


def write(home_dir, text):
    (home_dir / "compute.yaml").write_text(text)


def test_no_file_means_local_only(tmp_path):
    assert jobs.load_targets(tmp_path) == {"local": jobs.Target("local", "local")}


@pytest.mark.parametrize("text,word", [
    ("[]", "one key, targets"),
    ("targets: {}", "one key, targets"),
    ("targets: {gpu: {adapter: fake_cloud}}\nextra: 1", "one key, targets"),
    ("targets: {Bad: {adapter: fake_cloud}}", "must match"),
    ("targets: {gpu: {adapter: nope}}", "no compute adapter"),
    ("targets: {gpu: {adapter: fake_cloud, price: 1}}", "must be a mapping with adapter"),
    ("targets: {gpu: {options: {}}}", "must be a mapping with adapter"),
    ("targets: {gpu: {adapter: fake_cloud, options: [1]}}", "options must be a mapping"),
    ("targets: [", "cannot read"),
])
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


@pytest.mark.parametrize("kw,word", [
    (dict(name=" "), "name"), (dict(command=[]), "command"), (dict(command=["ok", ""]), "command"),
    (dict(max_seconds=math.nan), "max_seconds"), (dict(max_seconds=0), "max_seconds"),
    (dict(max_seconds=True), "max_seconds"), (dict(gpu=""), "gpu"), (dict(env={"A": 1}), "env"),
    (dict(max_attempts=0), "max_attempts"), (dict(max_attempts=11), "max_attempts"),
    (dict(workspace_id="local"), "workspace"), (dict(member_id="alice"), "member"),
])
def test_bad_arguments_are_refused_before_anything(tmp_path, kw, word):
    p, fc = home(tmp_path), cloud(tmp_path)
    with pytest.raises(jobs.JobsRefused, match=word):
        run(p, fc, **kw)
    assert fc.resources() == () and ledger_rows(p) == []


@pytest.mark.parametrize("usd,want", [(0, "0.00"), (0.001, "0.01"), (0.01, "0.01"), (0.010000001, "0.02"),
                                      (1.0, "1.00")])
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
    r = jobs.run_job(p, target="local", name="fit", command=train_cmd(20, 5, 0.0), max_seconds=30, workspace_id=WS,
                     member_id=MEM, policy=policy(cap="0.00"), poll_s=0.01, mirror_every_s=0.01)
    assert r.state == "succeeded" and "final.json" in r.mirrored
    assert [(x["kind"], x["amount"], x["provider"]) for x in ledger_rows(p)] == [
        ("estimate", "0.00", "local"), ("actual", "0.00", "local")]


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
    assert r.state == "failed" and "submit failed" in r.reason
    assert [x["kind"] for x in ledger_rows(p)] == ["estimate"], "it may have started: the estimate stays counted"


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
    jobs.append(p.meta, WS, rid, "run", **{k: v for k, v in j.head.items()
                                           if k not in ("run_id", "seq", "entry", "at")})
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
    jobs.append(p.meta, WS, r.run_id, "claim", attempt=2)
    jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS)
    assert jobs.journal(p.meta, WS, r.run_id).attempt_end(2) is None, "within its cap it may still start"
    jobs.sweep(p, "gpu", adapter=fc, workspace_id=WS, now=time.time() + 60 + jobs.STALE_S + 1)
    j = jobs.journal(p.meta, WS, r.run_id)
    assert j.attempt_end(2)["state"] == "failed" and j.end["state"] == "failed"
    again = run(p, fc, resume_run=r.run_id)
    assert again.state == "succeeded" and again.attempts[0].number == 3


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
    """Stops its resources but cannot say what they charged (as hf_jobs, for a job with no price or start time)."""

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
    """The hf_jobs case: a fresh process sees a finished labelled job with no created_at and no price."""
    from types import SimpleNamespace

    from rplat.adapters.compute.hf_jobs import HFJobs

    class Hub:
        def list_jobs_hardware(self):
            return [SimpleNamespace(name="t4-small", unit_cost_usd=0.01, unit_label="minute",
                                    availability="available")]

        def list_jobs(self):
            return [SimpleNamespace(id="job-1", labels={"rplat": "1"}, flavor="t4-small",
                                    status=SimpleNamespace(stage="COMPLETED", message=None))]

        def inspect_job(self, job_id):
            return self.list_jobs()[0]

    hf = HFJobs(Hub(), token="hf_canary_token_0123456789")
    (res,) = hf.resources()
    assert res.cost_known is False and res.state == "stopped"
    p = home(tmp_path)
    fc = cloud(tmp_path)
    r = run(p, fc, cmd=["true"])
    j = jobs.journal(p.meta, WS, r.run_id)
    row = jobs.Ledger(p.meta, WS, policy()).admit(
        jobs.Estimate(amount=Decimal("1.00"), currency="USD", provider="hf_jobs", resource="attempt",
                      basis="estimate: at most 1.00"), requested_by=MEM)
    rid = "job_0000000000000009"
    jobs.append(p.meta, WS, rid, "run", **{k: v for k, v in j.head.items() if k not in ("run_id", "seq", "entry", "at")})
    jobs.append(p.meta, WS, rid, "claim", attempt=1)
    jobs.append(p.meta, WS, rid, "attempt", attempt=1, job_id="job-1", estimate_id=row.id, max_cost_usd="1.00",
                max_seconds=60.0, started_at=0.0, resumed_from={})
    rep = jobs.sweep(p, "gpu", adapter=hf, workspace_id=WS)
    assert rep.actuals == [] and any("cannot say what job-1 charged" in x for x in rep.problems)
    assert jobs.journal(p.meta, WS, rid).actual(1) is None
