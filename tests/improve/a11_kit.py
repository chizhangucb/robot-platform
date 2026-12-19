"""What the A11 tests share: people who sign in (fake login, A13's Access), a ledger, and a home with two trained
checkpoints measured on this host, the second one deliberately worse."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from a10_kit import WS, recipe_dict, train_small

from rplat.adapters.login.fake import FakeLogin
from rplat.api.auth import Access
from rplat.improve.ledger import Estimate, SpendPolicy
from rplat.platform import Platform
from rplat.schema import Member, Role, Workspace, derived_id


def policy(cap: str = "50.00", ask: str = "5.00") -> SpendPolicy:
    return SpendPolicy.from_dict({"total_cap": cap, "ask_above": ask}, "test")


def estimate(amount: str, provider: str = "gpu_cloud", resource: str = "gpu job") -> Estimate:
    return Estimate(
        amount=Decimal(amount),
        currency="USD",
        provider=provider,
        resource=resource,
        basis="test price, labelled as such",
    )


@dataclass
class People:
    login: Any
    access: Any
    ws: str
    alice: str  # a person, Engineer and Admin in ws
    alice_member: str
    oscar: str  # a person, Operator only in ws
    agent: str  # an agent key with the Engineer role in ws
    agent_member: str


def sign_in(login: FakeLogin, email: str) -> str:
    ch = login.start_email_link(email)
    return login.complete_email_link(ch, login.inbox(email)).token


def people(meta: Any, ws: str = WS) -> People:
    """Alice (person, Admin and Engineer), Oscar (person, Operator) and an Engineer agent in workspace ``ws``,
    written as A13 writes them (``ensure_home`` style records, then ``add_agent`` through the membership log)."""
    login = FakeLogin()
    access = Access(meta, login, cache_s=0)
    if meta.try_get(Workspace, ws) is None:
        meta.put(Workspace(id=ws, workspace_id=ws, name="test"))
    alice = sign_in(login, "alice@example.com")
    oscar = sign_in(login, "oscar@example.com")
    ids = {}
    for who, roles in (("alice@example.com", ("admin", "engineer")), ("oscar@example.com", ("operator",))):
        sub = f"user:{who}"
        mid = derived_id("mem", ws, sub)
        meta.put(Member(id=mid, workspace_id=ws, kind="person", display_name=who, login_subject=sub))
        for r in roles:
            meta.put(Role(id=derived_id("role", mid, r), workspace_id=ws, member_id=mid, name=r, granted_by=mid))
        ids[who] = mid
    access.invalidate()
    agent = access.add_agent(alice, ws, display_name="bot", roles=["engineer"])
    return People(login, access, ws, alice, ids["alice@example.com"], oscar, agent["key"], agent["member_id"])


# ---------------------------------------------------------------- canned A08 comparisons


class Canned:
    """A stored plan, its trials and the comparison A08 computes from them, in ``meta`` (a fresh fake store by
    default)."""

    def __init__(self, n: int, outcome: Any, sequential: bool = True, meta: Any = None, ws: str | None = None):
        from rplat.adapters.meta.fake import FakeMetaStore
        from rplat.eval.compare import compare, save_comparison
        from rplat.eval.plan import build_plan, freeze
        from rplat.schema import InitialCondition, Judge, Trial, new_id

        self.meta = meta if meta is not None else FakeMetaStore()
        self.ws, self.a, self.b = ws or new_id("ws"), new_id("ck"), new_id("ck")
        # a real, stored judge (C09): sim truth is a reference, so its verdicts count as they are
        self.judge = self.meta.put(
            Judge(workspace_id=self.ws, name="sim_truth", kind="ground_truth", adapter="sim_truth")
        ).id
        ics = [InitialCondition(arm_start={"follower": [0.01 * i] * 6}, seed=i) for i in range(n)]
        self.plan = freeze(
            self.meta,
            build_plan(
                workspace_id=self.ws,
                task_id=new_id("task"),
                task_version=1,
                station_id=new_id("sta"),
                initial_conditions=ics,
                checkpoint_ids=[self.a, self.b],
                judge_id=self.judge,
                sequential=sequential,
            ),
        )
        self.trials = [
            self.meta.put(
                Trial(
                    workspace_id=self.ws,
                    plan_id=self.plan.id,
                    index=s.index,
                    checkpoint_id=s.checkpoint_id,
                    station_id=s.station_id,
                    initial_condition=s.initial_condition,
                    judge_id=self.judge,
                    success=outcome(s.checkpoint_id == self.b, s.pair),
                )
            )
            for s in self.plan.trials
        ]
        self.result = compare(self.plan, self.trials, self.a, self.b, meta=self.meta)
        self.c = save_comparison(self.meta, self.result)


def better(**kw: Any) -> Canned:  # candidate 0.8 against 0.3
    return Canned(60, lambda cand, p: (p % 10 < 8) if cand else (p % 10 < 3), **kw)


def same(**kw: Any) -> Canned:  # both 0.5, 200 pairs: powered, no gain
    return Canned(200, lambda cand, p: p % 2 == 0, sequential=False, **kw)


def worse(**kw: Any) -> Canned:  # candidate 0.2 against 0.8
    return Canned(60, lambda cand, p: (p % 10 < 2) if cand else (p % 10 < 8), **kw)


# ---------------------------------------------------------------- two trained checkpoints on one home


@dataclass
class Pair:
    home: Path
    good: str  # checkpoint id
    worse: str
    revision: str
    member: str


def _measure(p: Platform, ck_id: str) -> None:
    from rplat.improve import latency as lat
    from rplat.improve.checkpoint import open_checkpoint

    op = open_checkpoint(p.meta, p.blob, ck_id)
    res = lat.benchmark(op.policy, artifact_sha256=op.checkpoint.execution.extra["artifact_sha256"], calls=200)
    lat.record(p.meta, ck_id, res)


@pytest.fixture(scope="session")
def pair_golden(tmp_path_factory) -> Pair:
    """A home with a trained checkpoint and a worse one (5 training steps), both with latency on this host."""
    from rplat.improve.checkpoint import TrainRecipe, train_checkpoint
    from rplat.safety import reset_stations

    reset_stations()
    t = train_small(tmp_path_factory.mktemp("a11") / "home")
    worse = train_checkpoint(
        t.platform,
        revision_id=t.revised.revision.id,
        recipe=TrainRecipe.from_dict(recipe_dict(name="worse", steps=5)),
        member_id=t.member,
    )
    for ck in (t.outcome.checkpoint.id, worse.checkpoint.id):
        _measure(t.platform, ck)
    reset_stations()
    return Pair(t.platform.home, t.outcome.checkpoint.id, worse.checkpoint.id, t.revised.revision.id, t.member)


@pytest.fixture
def pair(pair_golden, tmp_path) -> tuple[Platform, Pair]:
    home = tmp_path / "home"
    shutil.copytree(pair_golden.home, home)
    p = Platform.ephemeral(home)
    return p, Pair(home, pair_golden.good, pair_golden.worse, pair_golden.revision, pair_golden.member)
