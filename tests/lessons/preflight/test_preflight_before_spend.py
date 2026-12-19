"""Lesson: preflight before spend. Smoke-load the model, fail on a silent fallback init, check gated access, tokens
and the dataset revision, show the cost, and require a yes above the threshold. A job that fails preflight never
reaches the ledger."""

from __future__ import annotations

import pytest
from a10_kit import WS
from a11_kit import estimate, policy

from rplat.improve.ladder import RUNGS
from rplat.improve.ledger import ApprovalNeeded, Ledger
from rplat.improve.preflight import LOCAL_BASIS, preflight
from rplat.improve.queue import JobRefused, submit
from rplat.improve.recipe import RecipeConfig
from rplat.schema import CostEntry, DatasetRevision, NormStats, TrainingJob, new_id

MEM = new_id("mem")


def cfg(**over):
    d = {**dict(RUNGS[0].default_recipe), **over}
    d["train"] = {**d["train"], "steps": 20}
    return RecipeConfig.from_dict(d)


def by_name(pf):
    return {c.name: c for c in pf.checks}


def test_preflight_names_every_check_and_shows_the_cost(trained):
    pf = preflight(trained.platform, cfg(), trained.revised.revision.id, workspace_id=WS)
    assert pf.ok, pf.problems
    assert list(by_name(pf)) == [
        "recipe",
        "revision",
        "stats",
        "audit",
        "model",
        "base",
        "access",
        "compute",
        "estimate",
    ]
    assert pf.estimate.amount == 0 and pf.estimate.basis == LOCAL_BASIS  # labelled with how it was made
    assert "no remote model, dataset or token" in by_name(pf)["access"].detail
    assert "0.00 USD" in pf.text().replace("estimate 0.00 USD", "0.00 USD")


def test_a_silent_fallback_init_fails_the_smoke_load(trained, monkeypatch):
    from rplat import slots

    real = slots.create

    def create(slot, name, **kw):
        p = real(slot, name, **kw)
        if slot == "policy":
            p.artifact_sha256 = "f" * 64  # claims weights nobody loaded
        return p

    monkeypatch.setattr(slots, "create", create)
    pf = preflight(trained.platform, cfg(), trained.revised.revision.id, workspace_id=WS)
    assert not pf.ok and "reports an artifact before any was loaded" in by_name(pf)["model"].detail


def test_a_revision_that_is_missing_elsewhere_or_without_fresh_stats_fails(trained):
    p = trained.platform
    for rid, word in ((new_id("ds"), "no dataset revision"), ("not-an-id", "not a dataset revision id")):
        pf = preflight(p, cfg(), rid, workspace_id=WS)
        assert not pf.ok and word in by_name(pf)["revision"].detail
    pf = preflight(p, cfg(), trained.revised.revision.id, workspace_id=new_id("ws"))
    assert not pf.ok and "in this workspace" in by_name(pf)["revision"].detail
    rev = p.meta.get(DatasetRevision, trained.revised.revision.id)
    for ns in p.meta.find(NormStats, dataset_revision_id=rev.id):
        p.blob.put(ns.artifact_key, b"{}")  # stats bytes no longer match their digest
    pf = preflight(p, cfg(), rev.id, workspace_id=WS)
    assert not pf.ok and not by_name(pf)["stats"].ok


def test_a_compute_with_no_estimator_is_refused_never_guessed(trained):
    from rplat.improve.preflight import estimate_for

    c = cfg()
    object.__setattr__(c.train, "compute", "skypilot")
    with pytest.raises(ValueError, match="no cost estimator"):
        estimate_for(c)


def test_a_job_that_fails_preflight_never_reaches_the_ledger(trained):
    p = trained.platform
    jobs = len(p.meta.find(TrainingJob))
    with pytest.raises(JobRefused, match="preflight"):
        submit(p, cfg(), revision_id=new_id("ds"), member_id=MEM, workspace_id=WS, policy=policy())
    assert p.meta.find(CostEntry) == [] and len(p.meta.find(TrainingJob)) == jobs


def test_above_the_threshold_preflight_shows_the_cost_and_the_job_waits_for_a_yes(trained):
    p = trained.platform
    jobs = len(p.meta.find(TrainingJob))
    with pytest.raises(ApprovalNeeded) as e:
        submit(
            p,
            cfg(),
            revision_id=trained.revised.revision.id,
            member_id=MEM,
            workspace_id=WS,
            policy=policy(cap="50.00", ask="5.00"),
            quote=estimate("7.50", provider="local"),
        )
    assert "7.50 USD, above the ask threshold 5.00" in str(e.value)
    assert len(p.meta.find(TrainingJob)) == jobs  # nothing started
    assert Ledger(p.meta, WS, policy()).state().rows == []
