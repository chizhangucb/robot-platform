"""Conformance harness: every adapter of a slot runs that slot's test.

- Each ``test_<slot>.py`` sets ``pytestmark = slot_targets("<slot>")``: one run per registered adapter (built in
  or found by entry point), plus any extra targets below, through the ``adapter`` fixture.
- An adapter whose ``REQUIRES`` are unmet is skipped with the unmet need as the reason.
- An adapter that talks to a real service (it has ``env:`` or ``service:`` requirements) also needs the network,
  which pytest blocks: it is skipped unless the run has ``--force-enable-socket``.
- Sections that depend on a capability call ``needs(adapter, cap)`` and skip when it is not declared; the
  ``lacks`` side checks that an undeclared capability is refused, so a manifest cannot under- or over-claim.
"""

from __future__ import annotations

import contextlib
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager

import pytest

from offline_env import offline_env
from rplat import slots


@dataclass(frozen=True)
class Target:
    id: str
    cls: type
    factory: Callable[[Path], ContextManager[Any]]
    network: bool  # talks to a real service
    available: Callable[[], tuple[bool, str]] | None = None  # default: the adapter's own REQUIRES

    def ready(self) -> tuple[bool, str]:
        return (self.available or self.cls.available)()


def _network(cls: type) -> bool:
    return any(r.split(":", 1)[0] in ("env", "service") for r in cls.REQUIRES)


@contextlib.contextmanager
def _s3_under_moto(workdir: Path):
    import boto3
    from moto import mock_aws

    from rplat.adapters.blob.s3 import S3BlobStore

    with offline_env(), mock_aws():
        client = boto3.client("s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test")
        client.create_bucket(Bucket="rplat-conformance")
        store = S3BlobStore(
            bucket="rplat-conformance", client=client, prefix=f"conformance-test/{secrets.token_hex(4)}"
        )
        try:
            yield store
        finally:
            store.delete_all_under_prefix()
            assert client.list_objects_v2(Bucket="rplat-conformance").get("KeyCount", 0) == 0


@contextlib.contextmanager
def _s3_b2_style_under_moto(workdir: Path):
    """The real constructor path (no injected client) with B2 settings: provider b2, path style, s3v4, checksums only
    when required. No B2 endpoint: moto only intercepts AWS hosts, a custom host would reach the real network."""
    from moto import mock_aws

    from rplat.adapters.blob.s3 import S3BlobStore

    env = {
        "RPLAT_S3_BUCKET": "rplat-b2-conformance",
        "RPLAT_S3_PROVIDER": "b2",
        "RPLAT_S3_REGION": "us-east-1",
        "RPLAT_S3_ACCESS_KEY_ID": "test",
        "RPLAT_S3_SECRET_ACCESS_KEY": "test",
    }
    with offline_env(**env), mock_aws():
        store = S3BlobStore(prefix=f"conformance-test/{secrets.token_hex(4)}")
        store.s3.create_bucket(Bucket=store.bucket)
        try:
            yield store
        finally:
            store.delete_all_under_prefix()


def _behind_quota(cls: type, inner_factory: Callable[[Path], ContextManager[Any]]):
    """The same adapter wrapped by the storage cap (SQLite usage ledger, cap far above what a test writes)."""

    @contextlib.contextmanager
    def factory(workdir: Path):
        from rplat.adapters.meta.sqlite import SQLiteStore
        from rplat.store.quota import wrap

        with inner_factory(workdir) as inner:
            yield wrap(inner, SQLiteStore(str(workdir / "usage.sqlite")), cap=10**9)

    return factory


def extra_targets(slot: str) -> list[Target]:
    """Extra ways to run an adapter offline, beside its own ``for_conformance``."""
    if slot == "blob":
        from rplat.adapters.blob.s3 import S3BlobStore
        from rplat.slots import unmet

        def moto_ready() -> tuple[bool, str]:
            why = unmet("pkg:moto")
            return not why, why

        out = [
            Target("s3_moto", S3BlobStore, _s3_under_moto, network=False, available=moto_ready),
            Target("s3_moto_b2", S3BlobStore, _s3_b2_style_under_moto, network=False, available=moto_ready),
        ]
        for name, cls in sorted(slots.adapters("blob").items()):
            if not _network(cls):  # the real-service run of s3 is checked live, not here
                out.append(Target(f"{name}+quota", cls, _behind_quota(cls, cls.for_conformance), network=False))
        out.append(
            Target(
                "s3_moto+quota",
                S3BlobStore,
                _behind_quota(S3BlobStore, _s3_under_moto),
                network=False,
                available=moto_ready,
            )
        )
        return out
    if slot == "login":
        return [
            Target("supabase_stub", _supabase_cls(), _supabase_under_stub, network=False, available=lambda: (True, ""))
        ]
    return []


def _supabase_cls() -> type:
    from rplat.adapters.login.supabase import SupabaseLogin

    return SupabaseLogin


@contextlib.contextmanager
def _supabase_under_stub(workdir: Path):
    """The Supabase login adapter against a local stand-in for Supabase (no socket); mail lands in its outbox."""
    from rplat.adapters.login._supabase_stub import SupabaseStub
    from rplat.adapters.login.supabase import SupabaseLogin

    stub = SupabaseStub()
    a = SupabaseLogin(
        url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.service_key, transport=stub.transport()
    )
    a.inbox = lambda email: stub.outbox[email]
    yield a


def targets(slot: str) -> list[Target]:
    out = [Target(name, cls, cls.for_conformance, _network(cls)) for name, cls in sorted(slots.adapters(slot).items())]
    return out + extra_targets(slot)


def slot_targets(slot: str):
    return pytest.mark.parametrize("adapter", [pytest.param(t, id=t.id) for t in targets(slot)], indirect=True)


@pytest.fixture
def adapter(request, tmp_path):
    t: Target = request.param
    ok, why = t.ready()
    if t.network and ok and not request.config.getoption("--force-enable-socket"):
        ok, why = False, "talks to a real service; run with --force-enable-socket"
    if not ok:
        pytest.skip(f"{t.cls.SLOT}:{t.cls.ADAPTER_NAME} skipped: {why}")
    with t.factory(tmp_path) as a:
        shadowed = slots.base.CLASS_ONLY & set(vars(a))
        assert not shadowed, (
            f"{t.cls.SLOT}:{t.cls.ADAPTER_NAME} sets manifest attributes {sorted(shadowed)} on an instance"
        )
        yield a


def needs(adapter: Any, capability: str) -> None:
    """Skip only when the capability is not declared. A declared one runs its section or fails."""
    if not adapter.has(capability):
        pytest.skip(f"{adapter.SLOT}:{adapter.ADAPTER_NAME} does not declare {capability!r}")


def lacks(adapter: Any, capability: str) -> None:
    if adapter.has(capability):
        pytest.skip(f"{adapter.SLOT}:{adapter.ADAPTER_NAME} declares {capability!r}")


MOTION_SKIP = "writes to motors run only on fakes here; real motion needs a person at the arm (ADR 0005)"


def may_move(adapter: Any) -> bool:
    """True only when the adapter's own class states ``FAKE = True`` (never inherited). Every conformance write to
    a motor goes through ``assert_may_move`` first."""
    return slots.is_fake(type(adapter))


def assert_may_move(adapter: Any) -> None:
    if not may_move(adapter):
        raise AssertionError(f"refusing a motor write to non-fake {type(adapter).__qualname__}: {MOTION_SKIP}")


def needs_motion(adapter: Any) -> None:
    if not may_move(adapter):
        pytest.skip(MOTION_SKIP)
