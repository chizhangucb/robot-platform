"""Byte quota on the blob layer.

Cloudflare cannot hard-cap R2 spend, so the platform does: every blob store the platform builds is wrapped in a
``QuotaBlobStore`` (``Platform`` does it, so no adapter choice skips it). A write that would pass the cap is
refused before any byte is uploaded, and a write whose usage cannot be read is refused too (fail closed).

- Usage lives in the meta store: a total and one size per key, kept by a ledger (``meta.usage_ledger()``).
- A write reserves its size delta in the ledger in one transaction before the upload and gives it back if the
  upload fails, so two writers cannot both pass the cap. An overwrite counts only the size difference; a delete
  releases the key's bytes.
- The write path never lists the bucket. ``reconcile`` compares the ledger with a real listing and corrects it
  (``rplat storage check``).
- Crossing 80 percent of the cap raises one warning event; a refused write raises one too.

R2 free tier: 10 GB-month of Standard storage, 1M Class A and 10M Class B operations a month
(https://developers.cloudflare.com/r2/pricing/, confirmed 2026-12-14). The default cap sits under it.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any, Callable

from rplat.slots import BlobStore, check_key

log = logging.getLogger("rplat.quota")

GB = 10**9
R2_FREE_TIER_BYTES = 10 * GB  # Standard storage free per month
DEFAULT_CAP_BYTES = 8 * GB
DEFAULT_WARN_FRACTION = 0.8
ROOT_PREFIX = "(root)"
SYSTEM_WORKSPACE_ID = "ws_" + "0" * 16  # platform-level events (alerts) belong to no customer workspace

Emit = Callable[[str, str, dict[str, Any]], None]  # (event type, severity, data)


class QuotaError(RuntimeError):
    """A write was refused by the quota layer."""


class QuotaExceeded(QuotaError):
    def __init__(self, key: str, requested: int, used: int, cap: int):
        self.key, self.requested, self.used, self.cap = key, requested, used, cap
        super().__init__(f"storage cap: writing {key!r} (+{requested} bytes) would pass the cap "
                         f"({used} of {cap} bytes used); refused before upload")


class QuotaUnavailable(QuotaError):
    """Usage could not be read or recorded, so writes are blocked."""


def prefix_of(key: str) -> str:
    """The top-level prefix a key is counted under."""
    head, sep, _ = key.partition("/")
    return head + "/" if sep else ROOT_PREFIX


@dataclass(frozen=True)
class Reservation:
    key: str
    size: int
    old: int | None  # the size the ledger held for this key before, None when absent
    delta: int
    used_before: int
    used_after: int


class UsageLedger:
    """What a meta store keeps for the quota: total bytes plus one size per key. Atomic on ``reserve``."""

    def reserve(self, key: str, size: int, cap: int) -> Reservation:
        """Count ``size`` for ``key`` against ``cap`` or raise ``QuotaExceeded``. One atomic step."""
        raise NotImplementedError

    def revert(self, r: Reservation) -> None:
        """Undo a reservation whose upload failed (only if the key still holds its reserved size)."""
        raise NotImplementedError

    def release(self, key: str) -> int:
        """Forget ``key``; returns the bytes given back."""
        raise NotImplementedError

    def used(self) -> int:
        raise NotImplementedError

    def by_prefix(self) -> dict[str, int]:
        raise NotImplementedError

    def replace(self, sizes: dict[str, int]) -> None:
        """Make the ledger equal to ``sizes`` (a real listing)."""
        raise NotImplementedError

    def sizes(self) -> dict[str, int]:
        raise NotImplementedError


class MemoryLedger(UsageLedger):
    """In-process ledger for fake meta stores (tests only)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sizes: dict[str, int] = {}
        self._total = 0

    def reserve(self, key: str, size: int, cap: int) -> Reservation:
        with self._lock:
            old = self._sizes.get(key)
            delta = size - (old or 0)
            if delta > 0 and self._total + delta > cap:
                raise QuotaExceeded(key, size, self._total, cap)
            before = self._total
            self._total = max(0, self._total + delta)
            self._sizes[key] = size
            return Reservation(key, size, old, delta, before, self._total)

    def revert(self, r: Reservation) -> None:
        with self._lock:
            if self._sizes.get(r.key) != r.size:
                return
            if r.old is None:
                del self._sizes[r.key]
            else:
                self._sizes[r.key] = r.old
            self._total = max(0, self._total - r.delta)

    def release(self, key: str) -> int:
        with self._lock:
            n = self._sizes.pop(key, 0)
            self._total = max(0, self._total - n)
            return n

    def used(self) -> int:
        with self._lock:
            return self._total

    def by_prefix(self) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {}
            for k, n in self._sizes.items():
                out[prefix_of(k)] = out.get(prefix_of(k), 0) + n
            return out

    def replace(self, sizes: dict[str, int]) -> None:
        with self._lock:
            self._sizes = dict(sizes)
            self._total = sum(sizes.values())

    def sizes(self) -> dict[str, int]:
        with self._lock:
            return dict(self._sizes)


class QuotaBlobStore:
    """Marker mixin: see ``wrap``. Instances are real ``BlobStore`` subclasses of the wrapped adapter's kind."""


def _make_class(inner_cls: type) -> type:
    """A BlobStore class that declares exactly the wrapped adapter's capabilities, so manifests and ``has`` agree."""

    class _Quota(QuotaBlobStore, BlobStore):
        def __init__(self, inner: BlobStore, ledger: UsageLedger, cap: int = DEFAULT_CAP_BYTES,
                     warn_fraction: float = DEFAULT_WARN_FRACTION, emit: Emit | None = None):
            if not isinstance(cap, int) or isinstance(cap, bool) or cap <= 0:
                raise ValueError(f"storage cap must be a positive number of bytes, got {cap!r}")
            if not 0 < warn_fraction <= 1:
                raise ValueError(f"warn fraction must be in (0, 1], got {warn_fraction!r}")
            self.inner, self.ledger, self.cap = inner, ledger, cap
            self.warn_fraction, self._emit = warn_fraction, emit

        # ---- events ----
        def _event(self, type: str, severity: str, **data: Any) -> None:
            if self._emit is None:
                return
            try:
                self._emit(type, severity, data)
            except Exception:  # an alert that cannot be stored must never decide whether a write happens
                log.exception("could not record storage event %s", type)

        # ---- writes ----
        def put(self, key: str, data: bytes) -> None:
            check_key(key)
            data = bytes(data)
            try:
                res = self.ledger.reserve(key, len(data), self.cap)
            except QuotaExceeded as e:
                log.warning("%s", e)
                self._event("storage_write_refused", "warn", key=key, requested=len(data), used=e.used, cap=e.cap)
                raise
            except Exception as e:
                log.error("storage usage unreadable, write of %r blocked: %s", key, e)
                self._event("storage_usage_unreadable", "error", key=key, error=f"{type(e).__name__}: {e}")
                raise QuotaUnavailable(f"storage usage cannot be read, so writing {key!r} is blocked "
                                       f"({type(e).__name__}: {e})") from e
            try:
                self.inner.put(key, data)
            except BaseException:
                try:
                    self.ledger.revert(res)
                except Exception:
                    log.exception("could not give back %d reserved bytes for %r; run `rplat storage check`",
                                  res.delta, key)
                raise
            warn_at = self.cap * self.warn_fraction
            if res.used_before < warn_at <= res.used_after:
                self._event("storage_quota_warning", "warn", used=res.used_after, cap=self.cap,
                            percent=round(100 * res.used_after / self.cap, 1))

        def delete(self, key: str) -> None:
            check_key(key)
            self.inner.delete(key)
            try:
                self.ledger.release(key)
            except Exception:
                log.exception("could not release bytes for deleted %r; run `rplat storage check`", key)

        # ---- pass-through reads ----
        def get(self, key: str) -> bytes:
            return self.inner.get(key)

        def exists(self, key: str) -> bool:
            return self.inner.exists(key)

        def list(self, prefix: str = "") -> list[str]:
            return self.inner.list(prefix)

        def sizes(self, prefix: str = "") -> dict[str, int]:
            return self.inner.sizes(prefix)

        def path(self, key: str) -> str:
            return self.inner.path(key)

        # ---- reading and fixing usage ----
        def status(self, top: int = 5) -> dict[str, Any]:
            used = self.ledger.used()
            by = sorted(self.ledger.by_prefix().items(), key=lambda kv: (-kv[1], kv[0]))[:top]
            return {"used_bytes": used, "cap_bytes": self.cap, "percent": round(100 * used / self.cap, 2),
                    "warn_at_percent": round(100 * self.warn_fraction, 1),
                    "largest_prefixes": [{"prefix": p, "bytes": n} for p, n in by]}

        def reconcile(self, apply: bool = True) -> dict[str, Any]:
            return reconcile(self, apply)

    _Quota.__name__ = _Quota.__qualname__ = f"Quota{inner_cls.__name__}"
    _Quota.__doc__ = f"{inner_cls.__name__} behind the storage cap."
    _Quota.__module__ = inner_cls.__module__  # manifests and origin point at the adapter that does the storing
    _Quota.ADAPTER_NAME, _Quota.SLOT = inner_cls.ADAPTER_NAME, inner_cls.SLOT
    _Quota.CAPABILITIES = frozenset(inner_cls.CAPABILITIES)
    _Quota.REQUIRES, _Quota.BLOCKS = tuple(inner_cls.REQUIRES), inner_cls.BLOCKS
    return _Quota


_CLASSES: dict[type, type] = {}


def wrap(inner: BlobStore, meta: Any, *, cap: int = DEFAULT_CAP_BYTES, warn_fraction: float = DEFAULT_WARN_FRACTION,
         emit: Emit | None = None) -> BlobStore:
    """``inner`` behind the cap, with usage kept in ``meta``. Already wrapped stores are returned unchanged."""
    if isinstance(inner, QuotaBlobStore):
        return inner
    make = getattr(meta, "usage_ledger", None)
    if make is None:
        raise ValueError(f"meta adapter {type(meta).__name__} cannot keep storage usage (no usage_ledger()); "
                         "the cap cannot be enforced, so it is refused")
    cls = _CLASSES.setdefault(type(inner), _make_class(type(inner)))
    return cls(inner, make(), cap, warn_fraction, emit)


def reconcile(store: Any, apply: bool = True) -> dict[str, Any]:
    """Compare the ledger with a real listing of the bucket. With ``apply`` the ledger is made to match it.

    Run when nothing is writing: a write that lands between the listing and the correction can be lost from the
    count until the next check.
    """
    real = store.inner.sizes()
    ledger = store.ledger.sizes()
    before = store.ledger.used()
    real_total = sum(real.values())
    drift = {
        "missing_from_ledger": sorted(k for k in real if k not in ledger),
        "not_in_bucket": sorted(k for k in ledger if k not in real),
        "size_differs": sorted(k for k in real if k in ledger and real[k] != ledger[k]),
    }
    if apply:
        store.ledger.replace(real)
    return {"ledger_bytes_before": before, "real_bytes": real_total, "drift_bytes": real_total - before,
            "objects": len(real), "drift": drift, "corrected": apply, "cap_bytes": store.cap}
