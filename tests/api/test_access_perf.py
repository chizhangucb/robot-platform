"""Perf: the auth check per request (login, membership, roles) with a cached key. Fails above 5 ms median.

Probe: ``Access.authorize`` 2,000 times after a warm-up, garbage collection off while timing, on the default
store (SQLite), once behind the fake login and once behind the Supabase adapter with its key cached (the stub
proves no call leaves the process). A whole request through the app is timed too and printed, not asserted.
"""

import gc
import statistics
import time

import pytest
from fastapi.testclient import TestClient

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.supabase import SupabaseLogin
from rplat.api import create_app
from rplat.api.auth import Access

BUDGET_S = 0.005
N = 2000


def _time(fn, n=N):
    for _ in range(200):
        fn()
    gc.disable()
    try:
        out = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            out.append(time.perf_counter() - t0)
    finally:
        gc.enable()
    out.sort()
    return statistics.median(out), out[int(len(out) * 0.99)]


def _report(name, med, p99):
    print(f"\nperf {name}: median {med * 1e6:.1f} us, p99 {p99 * 1e6:.1f} us (budget {BUDGET_S * 1e3:.0f} ms median)")


def test_auth_check_with_a_cached_key_fake_login(people, access):
    alice, bob, ws = people["alice"], people["bob"], people["ws"]
    access.add_member(alice, ws, email="bob@example.com", roles=["operator"], station_ids=[people["s1"]])
    med, p99 = _time(lambda: access.authorize(bob, ws, "workspace:read"))
    _report("authorize, fake login, sqlite", med, p99)
    assert med < BUDGET_S


def test_auth_check_with_a_cached_key_supabase_adapter(plat, sign_in, home_of):
    stub = SupabaseStub()
    sb = SupabaseLogin(
        url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.service_key, transport=stub.transport()
    )
    access = Access(plat.meta, sb)
    token = sign_in(
        "ann@example.com",
        via=type(
            "V",
            (),
            {
                "start_email_link": sb.start_email_link,
                "complete_email_link": sb.complete_email_link,
                "inbox": lambda self, e: stub.outbox[e],
            },
        )(),
    )
    ws = next(w["workspace_id"] for w in access.me(token)["workspaces"] if w["home"])
    key = access.add_agent(token, ws, display_name="bot", roles=["engineer"])["key"]
    for who in (token, key):
        access.authorize(who, ws, "workspace:read")
        calls = len(stub.calls)
        med, p99 = _time(lambda: access.authorize(who, ws, "data:read"))
        assert len(stub.calls) == calls, "a cached key must not call Supabase"
        _report(f"authorize, supabase adapter, {'agent key' if who == key else 'user token'}", med, p99)
        assert med < BUDGET_S


def test_whole_request_time_is_recorded(plat, login, people):
    c = TestClient(create_app(plat, login))
    h = {"Authorization": f"Bearer {people['alice']}"}
    url = f"/workspaces/{people['ws']}"
    assert c.get(url, headers=h).status_code == 200
    med, p99 = _time(lambda: c.get(url, headers=h), n=300)
    _report("GET /workspaces/{id} end to end (TestClient, not budgeted)", med, p99)


@pytest.mark.parametrize("n_members", [500])
def test_a_cache_miss_is_recorded(plat, login, people, n_members):
    """Not budgeted: the first check after the cache window reads the store (members found by login subject)."""
    from rplat.schema import Member

    for i in range(n_members):
        plat.meta.put(
            Member(
                workspace_id=people["bob_ws"],
                kind="person",
                display_name=f"m{i}",
                login_subject=f"email:m{i}@example.com",
            )
        )
    access = Access(plat.meta, login, cache_s=0.0)
    med, p99 = _time(lambda: access.authorize(people["alice"], people["ws"], "workspace:read"), n=100)
    _report(f"authorize, cache miss, {n_members} members stored (not budgeted)", med, p99)
