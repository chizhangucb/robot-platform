"""The Supabase login adapter against a local stand-in for Supabase: what conformance does not cover.

Caching, failing closed when Supabase is down, keys kept as hashes, links pasted whole, no mail in test mode,
and the migration that keeps every table away from Supabase's REST API.
"""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rplat.adapters.login._supabase_stub import SupabaseStub
from rplat.adapters.login.supabase import LoginUnavailable, SupabaseLogin
from rplat.api import create_app
from rplat.slots import AuthError

MIGRATIONS = Path(__file__).resolve().parents[2] / "supabase" / "migrations"


@pytest.fixture
def stub():
    return SupabaseStub()


def make(stub, **kw):
    return SupabaseLogin(url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.service_key,
                         transport=stub.transport(), **kw)


@pytest.fixture
def sb(stub):
    return make(stub)


def signin(sb, stub, email="ann@example.com"):
    ch = sb.start_email_link(email)
    return sb.complete_email_link(ch, stub.outbox[email])


def test_a_sign_in_mails_a_code_and_the_session_names_the_supabase_user(sb, stub):
    s = signin(sb, stub)
    assert stub.mails_sent == 1
    (uid,) = stub.users
    assert s.identity.subject == f"supabase:{uid}" and s.identity.email == "ann@example.com"
    assert sb.verify(s.token) == s.identity


def test_the_whole_link_pasted_back_works_once(sb, stub):
    ch = sb.start_email_link("ann@example.com")
    link = f"https://x.supabase.co/auth/v1/verify?token_hash={stub.codes['ann@example.com'][1]}&type=email"
    assert sb.complete_email_link(ch, link).identity.email == "ann@example.com"
    ch = sb.start_email_link("ann@example.com")
    with pytest.raises(AuthError):
        sb.complete_email_link(ch, "https://x.supabase.co/auth/v1/verify?type=email")


def test_a_cached_key_costs_no_call_and_expires(stub):
    t = [1000.0]
    stub.clock = lambda: t[0]
    sb = make(stub, cache_s=30.0, clock=lambda: t[0])
    s = signin(sb, stub)
    before = len(stub.calls)
    for _ in range(50):
        sb.verify(s.token)
    assert len(stub.calls) == before  # every check came from the cache
    t[0] += 31
    sb.verify(s.token)
    assert len(stub.calls) == before + 1


def test_supabase_down_is_not_a_pass(sb, stub):
    s = signin(sb, stub)
    other = make(stub)  # a process with nothing cached
    stub.down = True
    with pytest.raises(LoginUnavailable):
        other.verify(s.token)
    assert not isinstance(LoginUnavailable("x"), AuthError)
    assert sb.verify(s.token)  # still cached here: no call needed


def test_supabase_down_refuses_api_callers_and_is_logged(stub, tmp_path, caplog):
    from rplat.platform import Platform
    sb = make(stub)
    s = signin(sb, stub)
    fresh = make(stub)
    c = TestClient(create_app(Platform.ephemeral(tmp_path), fresh), raise_server_exceptions=False)
    stub.down = True
    with caplog.at_level("ERROR", logger="rplat.api"):
        assert c.get("/me", headers={"Authorization": f"Bearer {s.token}"}).status_code == 401
    assert "HTTP 503" in caplog.text
    stub.down = False
    assert c.get("/me", headers={"Authorization": f"Bearer {s.token}"}).status_code == 200


def test_revoke_works_at_once_here_and_signs_out_at_supabase(sb, stub):
    s = signin(sb, stub)
    sb.verify(s.token)
    sb.revoke(s.token)
    with pytest.raises(AuthError):
        sb.verify(s.token)
    with pytest.raises(AuthError):
        make(stub).verify(s.token)  # another process: Supabase itself no longer knows it


def test_agent_keys_are_kept_as_hashes_and_revoked_everywhere(stub):
    t = [0.0]
    sb, other = make(stub, clock=lambda: t[0]), make(stub, clock=lambda: t[0], cache_s=5.0)
    key = sb.issue_agent_key("agent:mem_0000000000000000")
    assert re.fullmatch(r"rpk_[0-9a-f]{16}_[A-Za-z0-9_-]{43}", key)
    (row,) = stub.keys.values()
    assert key.split("_", 2)[2] not in str(row) and len(row["secret_sha256"]) == 64
    assert other.verify(key).kind == "agent"
    sb.revoke(key)
    with pytest.raises(AuthError):
        sb.verify(key)
    assert other.verify(key)  # cached there for up to cache_s
    t[0] += 6
    with pytest.raises(AuthError):
        other.verify(key)


@pytest.mark.parametrize("bad", ["rpk_", "rpk_0123456789abcdef_short", "rpk_zz23456789abcdef_" + "a" * 43,
                                 "x" * 9000])
def test_malformed_keys_and_huge_tokens_are_refused_without_a_lookup(sb, stub, bad):
    with pytest.raises(AuthError):
        sb.verify(bad)
    assert not any(p.startswith("/rest") for _, p in stub.calls)
    assert all(p != "/auth/v1/user" for _, p in stub.calls) or not bad.startswith("rpk_")


def test_a_guessed_key_id_with_the_wrong_secret_is_refused(sb, stub):
    key = sb.issue_agent_key("agent:a")
    kid = key.split("_")[1]
    with pytest.raises(AuthError):
        make(stub).verify(f"rpk_{kid}_" + "A" * 43)


def test_only_the_service_key_reaches_the_keys_table(stub):
    anon_only = SupabaseLogin(url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.anon_key,
                              transport=stub.transport())
    with pytest.raises(LoginUnavailable):
        anon_only.issue_agent_key("agent:a")
    key = make(stub).issue_agent_key("agent:a")
    with pytest.raises(AuthError):
        anon_only.verify(key)  # row level security: the anon key sees no rows


def test_test_mode_makes_links_without_mail(stub):
    sb = make(stub, send_mail=False)
    ch = sb.start_email_link("ann@example.com")
    assert stub.mails_sent == 0
    assert sb.complete_email_link(ch, sb.inbox("ann@example.com")).identity.email == "ann@example.com"
    sb.issue_agent_key("agent:a")
    sb.delete_made()
    assert stub.users == {} and stub.keys == {}


def test_keys_never_show_in_repr(sb):
    assert "stub-anon" not in repr(sb) and "stub-service" not in repr(sb)


def test_api_keys_are_not_secrets_in_the_repo_but_env_names():
    from rplat.adapters.login.supabase import SupabaseLogin as S
    assert S.REQUIRES == ("env:SUPABASE_URL", "env:SUPABASE_ANON_KEY", "env:SUPABASE_SERVICE_ROLE_KEY")


@pytest.mark.skip(reason="Google sign-in waits for Chi to approve the OAuth client (build plan, gates). "
                         "The login slot already knows the flag-only capability 'google'; no adapter declares it.")
def test_google_sign_in():
    pass


def _migration_sql():
    return "\n".join(f.read_text() for f in sorted(MIGRATIONS.glob("*.sql"))).lower()


def test_every_table_in_the_migrations_has_row_level_security():
    sql = _migration_sql()
    tables = re.findall(r"create table if not exists (\w+)", sql)
    assert "rplat_agent_keys" in tables and "records" in tables
    for t in tables:
        assert re.search(rf"alter table {t}\s+enable row level security", sql), f"{t} is open to Supabase's REST API"


def test_the_keys_table_matches_what_the_adapter_sends():
    sql = _migration_sql()
    body = re.search(r"create table if not exists rplat_agent_keys \((.*?)\n\);", sql, re.S).group(1)
    for col in ("key_id", "subject", "secret_sha256", "revoked_at"):
        assert re.search(rf"\b{col}\b", body)
