"""A11 training queue: preflight, then the ledger (cap and a person's yes), then A10's training, then the actual."""

from __future__ import annotations

import json
from decimal import Decimal

import pytest
from a10_kit import WS
from a11_kit import estimate, people, policy

from rplat.improve.checkpoint import TrainingFailed
from rplat.improve.ladder import RUNGS
from rplat.improve.ledger import ApprovalNeeded, Ledger, SignedInApprover, approve
from rplat.improve.queue import JobRefused, submit
from rplat.improve.recipe import RecipeConfig
from rplat.schema import Recipe, TrainingJob


def cfg(rung=0, **train):
    d = dict(RUNGS[rung].default_recipe)
    d["train"] = {**d["train"], "steps": 20, **train}
    return RecipeConfig.from_dict(d)


def jobs(p):
    return len(p.meta.find(TrainingJob))


def test_a_free_local_job_runs_and_records_estimate_and_actual(trained):
    p = trained.platform
    res = submit(
        p,
        cfg(),
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(cap="0"),
    )  # the default cap 0 still admits free local work
    assert res.status == "succeeded" and res.outcome.checkpoint.id
    assert (res.estimate.amount, res.actual.amount) == (Decimal("0.00"), Decimal("0.00"))
    assert json.loads(res.actual.note)["against"] == res.estimate.id
    assert res.actual.training_job_id == res.training_job_id == res.outcome.job.id
    assert p.meta.get(Recipe, res.recipe.id).rung == "bc"


def test_rung_two_runs_locally_too(trained):
    res = submit(
        trained.platform,
        cfg(1, hidden=[256, 256]),
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(),
    )
    assert res.status == "succeeded" and res.recipe.rung == "bc_large" and res.actual.amount == 0


def test_a_failed_job_still_records_its_actual(trained):
    def broken(platform, **kw):
        raise TrainingFailed("the trainer exited 1", job_id="job_0000000000000001")

    res = submit(
        trained.platform,
        cfg(),
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(),
        train=broken,
    )
    assert res.status == "failed" and "exited 1" in res.error
    assert res.actual.training_job_id == "job_0000000000000001"
    assert Ledger(trained.platform.meta, WS, policy()).state().outstanding == 0


def test_an_interrupted_job_records_its_actual_and_the_interrupt_propagates(trained):
    def interrupted(platform, **kw):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        submit(
            trained.platform,
            cfg(),
            revision_id=trained.revised.revision.id,
            member_id=trained.member,
            workspace_id=WS,
            policy=policy(),
            train=interrupted,
        )
    st = Ledger(trained.platform.meta, WS, policy()).state()
    assert [r.entry.kind for r in st.rows] == ["estimate", "actual"]


def test_a_job_over_the_threshold_blocks_until_a_yes_then_runs(trained):
    p = trained.platform
    ppl = people(p.meta, WS)
    before = jobs(p)
    kw = dict(
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(cap="50.00", ask="5.00"),
        quote=estimate("7.50", provider="local"),
    )
    with pytest.raises(ApprovalNeeded) as e:
        submit(p, cfg(), **kw)
    req = e.value.request_id
    with pytest.raises(ApprovalNeeded, match="no approval yet"):
        submit(p, cfg(), request_id=req, **kw)
    assert jobs(p) == before and Ledger(p.meta, WS, policy()).state().rows == []
    approve(p.meta, SignedInApprover(ppl.access, ppl.alice), req, WS)
    res = submit(p, cfg(), request_id=req, **kw)
    assert res.status == "succeeded" and jobs(p) == before + 1
    assert json.loads(res.estimate.note)["request_id"] == req
    with pytest.raises(JobRefused, match="already used"):  # one yes, one job
        submit(p, cfg(), request_id=req, **kw)


def test_a_yes_is_for_the_job_it_was_asked_for(trained):
    p = trained.platform
    ppl = people(p.meta, WS)
    kw = dict(
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(cap="50.00", ask="5.00"),
        quote=estimate("7.50", provider="local"),
    )
    with pytest.raises(ApprovalNeeded) as e:
        submit(p, cfg(), **kw)
    approve(p.meta, SignedInApprover(ppl.access, ppl.alice), e.value.request_id, WS)
    with pytest.raises(JobRefused, match="for another job"):
        submit(p, cfg(steps=40), request_id=e.value.request_id, **kw)


def test_an_agent_key_cannot_unblock_a_job(trained):
    p = trained.platform
    ppl = people(p.meta, WS)
    kw = dict(
        revision_id=trained.revised.revision.id,
        member_id=trained.member,
        workspace_id=WS,
        policy=policy(cap="50.00", ask="5.00"),
        quote=estimate("7.50", provider="local"),
    )
    with pytest.raises(ApprovalNeeded) as e:
        submit(p, cfg(), **kw)
    from rplat.improve.ledger import ApprovalRefused

    with pytest.raises(ApprovalRefused, match="agent"):
        approve(p.meta, SignedInApprover(ppl.access, ppl.agent), e.value.request_id, WS)
    with pytest.raises(ApprovalNeeded):
        submit(p, cfg(), request_id=e.value.request_id, **kw)


def test_a_job_that_would_pass_the_cap_is_refused_before_it_starts(trained):
    p = trained.platform
    before, recipes = jobs(p), len(p.meta.find(Recipe))
    with pytest.raises(JobRefused, match="ledger: would pass the cap"):
        submit(
            p,
            cfg(),
            revision_id=trained.revised.revision.id,
            member_id=trained.member,
            workspace_id=WS,
            policy=policy(cap="2.00", ask="100.00"),
            quote=estimate("2.01", provider="local"),
        )
    assert jobs(p) == before and Ledger(p.meta, WS, policy()).state().rows == []
    assert len(p.meta.find(Recipe)) == recipes  # a refused job stores no recipe version either


def test_a_quote_cannot_lower_the_estimate_or_change_the_compute(trained):
    for q in (estimate("1.00", provider="gpu_cloud"), "7.50"):
        with pytest.raises(JobRefused, match="quote"):
            submit(
                trained.platform,
                cfg(),
                revision_id=trained.revised.revision.id,
                member_id=trained.member,
                workspace_id=WS,
                policy=policy(),
                quote=q,
            )


@pytest.mark.parametrize("member,ws", [("alice", WS), (None, WS), ("mem_0000000000000001", "nope")])
def test_ids_are_checked_first(trained, member, ws):
    with pytest.raises(JobRefused, match="preflight"):
        submit(
            trained.platform,
            cfg(),
            revision_id=trained.revised.revision.id,
            member_id=member,
            workspace_id=ws,
            policy=policy(),
        )
