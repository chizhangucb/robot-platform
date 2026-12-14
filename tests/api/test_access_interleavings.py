"""Every pair of membership operations, in every interleaving with one switch, gives a serial result (ADR 0012).

Two ``Access`` objects (two processes) share one in-memory store. Operation A runs on a store that counts its
calls; before its k-th call, operation B runs whole. Doing that for every k, for every ordered pair of operations,
covers every point where B can land inside A, from "B first" (k = 0) to "A first" (k past A's last call). No
threads: B runs inside A's call, so each schedule is exact and repeats.

Each run must end the way running A then B, or B then A, ends: the same outcome for each operation and the same
access afterwards (what each login may do and on which stations, and how many members are live). A start token
that is refused because access changed while it was issued counts as the token's caller asking again, so it may
stand in for a token that was issued.
"""
from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from rplat.adapters.login.fake import FakeLogin
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.api.auth import ENGINEER, OPERATOR, Access, Forbidden, NotFound
from rplat.schema import Member, Station
from rplat.slots import Identity

_STORE_CALLS = ("get", "try_get", "find", "all", "put", "update", "get_versioned", "put_expecting")


class Stepper:
    """A meta store that runs ``interrupt`` once, just before its ``at``-th call."""

    def __init__(self, inner: Any, at: int, interrupt: Callable[[], None]):
        self.inner, self.at, self.interrupt, self.calls = inner, at, interrupt, 0

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.inner, name)
        if name not in _STORE_CALLS:
            return attr

        def call(*a: Any, **kw: Any) -> Any:
            if self.interrupt is not None and self.calls == self.at:
                run, self.interrupt = self.interrupt, None
                run()
            self.calls += 1
            return attr(*a, **kw)
        return call


def world() -> SimpleNamespace:
    """Owner (Admin), Alice (Operator on s1, signed in and claimed), Bob (added as Operator on s1, signed in,
    not claimed yet)."""
    meta, login = FakeMetaStore(), FakeLogin()
    setup = Access(meta, login)

    def sign(subject: str, email: str) -> str:
        return login._issue(Identity(subject=subject, kind="person", email=email)).token

    w = SimpleNamespace(meta=meta, login=login)
    w.owner = sign("owner", "owner@example.com")
    w.ws = setup.ensure_home(w.owner)
    w.s1 = meta.put(Station(workspace_id=w.ws, name="s1")).id
    w.s2 = meta.put(Station(workspace_id=w.ws, name="s2")).id
    w.names = {w.s1: "s1", w.s2: "s2"}
    w.alice, w.bob = sign("alice", "alice@example.com"), sign("bob", "bob@example.com")
    w.alice_mid = setup.add_member(w.owner, w.ws, email="alice@example.com", roles=[OPERATOR],
                                   station_ids=[w.s1])["member_id"]
    setup.authorize(w.alice, w.ws, "workspace:read", fresh=True)
    w.bob_mid = setup.add_member(w.owner, w.ws, email="bob@example.com", roles=[OPERATOR],
                                 station_ids=[w.s1])["member_id"]
    return w


OPS: dict[str, Callable[[Access, SimpleNamespace], Any]] = {
    "bob claims": lambda a, w: a.authorize(w.bob, w.ws, "workspace:read", fresh=True),
    "alice starts": lambda a, w: a.issue_start_token(w.alice, w.ws, w.s1, method="station_button"),
    "bob starts": lambda a, w: a.issue_start_token(w.bob, w.ws, w.s1, method="station_button"),
    "remove alice": lambda a, w: a.remove_member(w.owner, w.ws, w.alice_mid),
    "remove bob": lambda a, w: a.remove_member(w.owner, w.ws, w.bob_mid),
    "clear alice": lambda a, w: a.assign_stations(w.owner, w.ws, w.alice_mid, OPERATOR, []),
    "grant alice s2": lambda a, w: a.grant_role(w.owner, w.ws, w.alice_mid, OPERATOR, [w.s2]),
    "add bob engineer": lambda a, w: a.add_member(w.owner, w.ws, email="bob@example.com", roles=[ENGINEER]),
    "add agent": lambda a, w: a.add_agent(w.owner, w.ws, display_name="bot", roles=[OPERATOR]),
}
STARTS = {"alice starts", "bob starts"}


def outcome(op: str, fn: Callable[[], Any]) -> str:
    try:
        fn()
        return "ok"
    except Forbidden as e:
        if op in STARTS and "changed while the start token was issued" in str(e):
            return "asked again"
        return "Forbidden"
    except NotFound:
        return "NotFound"


def access_after(w: SimpleNamespace) -> tuple:
    """What everyone may do afterwards, without ids (they differ from run to run)."""
    look = Access(w.meta.reopen(), w.login)
    out: list[Any] = []
    for name, token in (("alice", w.alice), ("bob", w.bob), ("owner", w.owner)):
        try:
            p = look.authorize(token, w.ws, "workspace:read", fresh=True)
            out.append((name, p.roles, tuple(sorted(w.names[s] for s in p.start_stations))))
        except NotFound:
            out.append((name, None))
    live = [m for m in w.meta.find(Member, workspace_id=w.ws) if m.login_subject is not None]
    out.append(("live", sorted((m.kind, m.login_subject.split(":")[0]) for m in live)))
    return tuple(out)


def serial(first: str, second: str) -> tuple:
    w = world()
    a, b = Access(w.meta.reopen(), w.login), Access(w.meta.reopen(), w.login)
    return outcome(first, lambda: OPS[first](a, w)), outcome(second, lambda: OPS[second](b, w)), access_after(w)


def matches(got: tuple, want: tuple, first: str, second: str) -> bool:
    if got[2] != want[2]:
        return False
    for op, g, s in ((first, got[0], want[0]), (second, got[1], want[1])):
        if g != s and not (g == "asked again" and op in STARTS):
            return False
    return True


@pytest.mark.parametrize("first,second", list(itertools.product(OPS, repeat=2)))
def test_every_interleaving_of_two_operations_is_serial(first: str, second: str) -> None:
    a_then_b = serial(first, second)
    b_then_a = serial(second, first)
    b_then_a = (b_then_a[1], b_then_a[0], b_then_a[2])  # as (first's outcome, second's outcome, access)
    for k in itertools.count():
        w = world()
        landed: list[str] = []
        b = Access(w.meta.reopen(), w.login)
        step = Stepper(w.meta.reopen(), k, lambda: landed.append(outcome(second, lambda: OPS[second](b, w))))
        a = Access(step, w.login)
        got_first = outcome(first, lambda: OPS[first](a, w))
        if not landed:  # A finished before its k-th call: every point inside A is covered
            break
        got = (got_first, landed[0], access_after(w))
        assert matches(got, a_then_b, first, second) or matches(got, b_then_a, first, second), (
            f"{second!r} inside {first!r} before store call {k}: {got}\n"
            f"  {first} then {second}: {a_then_b}\n  {second} then {first}: {b_then_a}")
    assert k > 0
