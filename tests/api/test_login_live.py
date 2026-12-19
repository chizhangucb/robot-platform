"""Live, PARKED until Chi says yes: two test logins in the real Supabase project, one adds the other as Operator.

Skipped unless ``RPLAT_A13_LIVE=1``, ``SUPABASE_URL``, ``SUPABASE_ANON_KEY`` and ``SUPABASE_SERVICE_ROLE_KEY`` are
set and the run has ``--force-enable-socket``. Run from the Mac with the keys from 1Password:

    RPLAT_A13_LIVE=1 secret-run robot-platform -- uv run pytest tests/api/test_login_live.py --force-enable-socket -s

Before it: ``supabase/migrations/20261215000000_login.sql`` applied to the project (it makes
``rplat_agent_keys`` and turns on row level security). Without the table the test stops at its first check.

What it creates in the Supabase project, and removes at the end (also when it fails):

- two Auth users, ``rplat-a13-live-<random>-a@example.com`` and ``...-b@example.com``. Their sign-in links come
  from the admin API (``generate_link``), so no mail is sent to anyone.
- one row in ``rplat_agent_keys`` (an agent key for the Operator check).
- Nothing else. Workspaces, members and roles go to a throwaway SQLite file under pytest's tmp dir, not to the
  project's database.

Removal: both users through ``DELETE /auth/v1/admin/users/<id>``, the key row through the REST API; the test then
checks both users are gone. Not proven here: that a real mail arrives (that needs a person reading the inbox).
"""
import os
import secrets

import pytest

LIVE = os.environ.get("RPLAT_A13_LIVE") == "1"
NEEDS = ("SUPABASE_URL", "SUPABASE_ANON_KEY", "SUPABASE_SERVICE_ROLE_KEY")
pytestmark = pytest.mark.skipif(not LIVE or not all(os.environ.get(k) for k in NEEDS),
                                reason="parked: needs RPLAT_A13_LIVE=1 and the Supabase env (Chi's yes)")


@pytest.fixture
def sb(request):
    if not request.config.getoption("--force-enable-socket"):
        pytest.skip("talks to a real service; run with --force-enable-socket")
    from rplat.adapters.login.supabase import SupabaseLogin

    a = SupabaseLogin(send_mail=False, cache_s=0.0)
    try:
        yield a
    finally:
        made = [i for k, i in a._made if k == "user"]
        a.delete_made()
        for uid in made:  # gone, not just hidden
            r = a._call("GET", f"/auth/v1/admin/users/{uid}", key=a._service)
            assert r.status_code == 404, f"test user {uid} was not removed"


def test_access_appears_only_after_the_admin_adds_the_operator(sb, tmp_path):
    from rplat.api.auth import Access, NotFound
    from rplat.platform import Platform
    from rplat.schema import Station

    tag = f"rplat-a13-live-{secrets.token_hex(4)}"
    plat = Platform.ephemeral(tmp_path)
    access = Access(plat.meta, sb, cache_s=0.0)

    def sign_in(email):
        ch = sb.start_email_link(email)
        return sb.complete_email_link(ch, sb.inbox(email)).token

    a, b = sign_in(f"{tag}-a@example.com"), sign_in(f"{tag}-b@example.com")
    ws = next(w["workspace_id"] for w in access.me(a)["workspaces"] if w["home"])
    sta = plat.meta.put(Station(workspace_id=ws, name="live-bench")).id
    with pytest.raises(NotFound):
        access.authorize(b, ws, "workspace:read")
    access.add_member(a, ws, email=f"{tag}-b@example.com", roles=["operator"], station_ids=[sta])
    p = access.authorize(b, ws, "workspace:read")
    assert p.roles == ("operator",) and p.start_stations == {sta}
    assert access.issue_start_token(b, ws, sta, method="live_test").member_id == p.member_id

    key = access.add_agent(a, ws, display_name="live-agent", roles=["operator"])["key"]
    assert access.authorize(key, ws, "workspace:read").kind == "agent"
    sb.revoke(key)
    from rplat.slots import AuthError
    with pytest.raises(AuthError):
        sb.verify(key)
