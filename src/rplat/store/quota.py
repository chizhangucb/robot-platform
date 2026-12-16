"""Byte quota on the blob layer.

Cloudflare cannot hard-cap R2 spend, so the platform does: every blob store the platform builds is wrapped in a
``QuotaBlobStore`` (``Platform`` does it, so no adapter choice skips it). A write that would pass the cap is
refused before any byte is uploaded, and a write whose usage cannot be read is refused too (fail closed).

- Usage lives in the meta store, kept per blob store (adapter plus bucket plus prefix, or root path): a total and
  one row per key. Two stores on one database never share a total, keys or a reconcile.
- A write reserves in the ledger, under the store's write lock, before the upload: a key holds the larger of its
  stored size and any size in flight, and bytes are given back only after an upload has succeeded. If an upload
  errors, the object is looked at: landed means the new size counts, untouched means the reservation is undone,
  anything else keeps the larger size until ``rplat storage check``. Two writers cannot both pass the cap.
- The cap applies to remote adapters by default (8 GB); a local folder store has none unless configured.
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
DEFAULT_CAP_BYTES = 8 * GB  # applies to remote adapters; a local folder store has none unless configured
MAX_CAP_BYTES = 2**63 - 1  # the ledger column is a signed 64-bit integer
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
    old: int | None  # the stored size the ledger held for this key before, None when it knew of none
    delta: int  # bytes added to the total by this reservation
    used_before: int
    used_after: int


@dataclass(frozen=True)
class Row:
    """One key in the ledger. ``held`` is what the total counts for it: at least ``size`` and any size in flight."""

    size: int | None  # last stored size, None when nothing is stored yet
    held: int
    inflight: int


# The rules for a row, shared by every ledger so memory and SQL cannot differ.
def row_reserve(row: Row | None, size: int) -> Row:
    row = row or Row(None, 0, 0)
    return Row(row.size, max(row.held, size), row.inflight + 1)


def row_commit(row: Row, size: int) -> Row:
    infl = max(row.inflight - 1, 0)
    return Row(size, row.held if infl else size, infl)


def row_rollback(row: Row) -> Row | None:
    infl = max(row.inflight - 1, 0)
    if infl:
        return Row(row.size, row.held, infl)
    return None if row.size is None else Row(row.size, row.size, 0)


def row_keep(row: Row, size: int) -> Row:
    """Unsure what is stored: count the larger of the two until a reconcile."""
    infl = max(row.inflight - 1, 0)
    big = max(row.size or 0, size)
    return Row(big, max(row.held, big) if infl else big, infl)


def row_release(row: Row) -> Row | None:
    return Row(None, row.held, row.inflight) if row.inflight else None


def merge_listing(rows: dict[str, Row], gens: dict[str, int], real: dict[str, int], since: int,
                  force: bool = False) -> dict[str, Row]:
    """The rows after applying a bucket listing taken when the store's generation was ``since``.

    A key with an upload in flight, or changed after the listing started, is never lowered: the larger of the
    ledger and the listing is kept. Every other key becomes what the listing says; keys only in the ledger go.
    ``force`` skips the protection: the listing wins (for reservations a crashed process left behind).
    """
    out: dict[str, Row] = {}
    for k, row in rows.items():
        if not force and (row.inflight > 0 or gens.get(k, 0) > since):
            seen = real.get(k, 0)
            size = row.size if row.size is not None and row.size >= seen else (seen if k in real else row.size)
            out[k] = Row(size, max(row.held, seen, size or 0), row.inflight)
        elif k in real:
            out[k] = Row(real[k], real[k], 0)
    for k, n in real.items():
        out.setdefault(k, Row(n, n, 0))
    return out


class UsageLedger:
    """What a meta store keeps for the quota of ONE blob store: its total plus one row per key."""

    def reserve(self, key: str, size: int, cap: int | None) -> Reservation:
        """Count ``size`` for ``key`` against ``cap`` (None: no cap) or raise ``QuotaExceeded``. One atomic step."""
        raise NotImplementedError

    def commit(self, r: Reservation) -> None:
        """The upload landed at ``r.size``."""
        raise NotImplementedError

    def rollback(self, r: Reservation) -> None:
        """The upload did not happen: give the reservation back."""
        raise NotImplementedError

    def keep(self, r: Reservation) -> None:
        """Unsure whether the upload landed: count the larger size."""
        raise NotImplementedError

    def release(self, key: str) -> int:
        """Forget ``key``'s stored bytes after a delete; returns the bytes given back."""
        raise NotImplementedError

    def used(self) -> int:
        raise NotImplementedError

    def by_prefix(self) -> dict[str, int]:
        raise NotImplementedError

    def generation(self) -> int:
        """A counter that rises on every change to this store. Read it before taking a bucket listing."""
        raise NotImplementedError

    def replace(self, sizes: dict[str, int], since: int, force: bool = False) -> None:
        """Apply a real listing taken when ``generation()`` was ``since`` (see ``merge_listing``). Only this
        store's rows change, and nothing reserved or written since the listing began is lowered."""
        raise NotImplementedError

    def audit(self) -> tuple[int, int]:
        """(the total, the sum of every row's held bytes): equal unless the ledger is corrupt."""
        raise NotImplementedError

    def sizes(self) -> dict[str, int]:
        """Key -> stored size, for keys with something stored."""
        raise NotImplementedError


class MemoryLedger(UsageLedger):
    """In-process ledger for fake meta stores (tests only)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, Row] = {}
        self._gens: dict[str, int] = {}
        self._gen = 0
        self._total = 0

    def _set(self, key: str, new: Row | None) -> None:
        old = self._rows.get(key)
        self._gen += 1
        self._gens[key] = self._gen
        self._total = max(0, self._total + (new.held if new else 0) - (old.held if old else 0))
        if new is None:
            self._rows.pop(key, None)
        else:
            self._rows[key] = new

    def reserve(self, key: str, size: int, cap: int | None) -> Reservation:
        with self._lock:
            old = self._rows.get(key)
            new = row_reserve(old, size)
            delta = new.held - (old.held if old else 0)
            if cap is not None and delta > 0 and self._total + delta > cap:
                raise QuotaExceeded(key, size, self._total, cap)
            before = self._total
            self._set(key, new)
            return Reservation(key, size, old.size if old else None, delta, before, self._total)

    def _apply(self, r: Reservation, fn: Callable[..., Row | None], *args: Any) -> None:
        with self._lock:
            row = self._rows.get(r.key)
            if row is not None:
                self._set(r.key, fn(row, *args))

    def commit(self, r: Reservation) -> None:
        self._apply(r, row_commit, r.size)

    def rollback(self, r: Reservation) -> None:
        self._apply(r, row_rollback)

    def keep(self, r: Reservation) -> None:
        self._apply(r, row_keep, r.size)

    def release(self, key: str) -> int:
        with self._lock:
            row = self._rows.get(key)
            if row is None:
                return 0
            self._set(key, row_release(row))
            return row.size or 0

    def used(self) -> int:
        with self._lock:
            return self._total

    def by_prefix(self) -> dict[str, int]:
        with self._lock:
            out: dict[str, int] = {}
            for k, row in self._rows.items():
                out[prefix_of(k)] = out.get(prefix_of(k), 0) + row.held
            return out

    def generation(self) -> int:
        with self._lock:
            return self._gen

    def replace(self, sizes: dict[str, int], since: int, force: bool = False) -> None:
        with self._lock:
            self._rows = merge_listing(self._rows, self._gens, sizes, since, force)
            self._gen += 1
            self._gens = {k: self._gens.get(k, 0) if k in self._gens and self._gens[k] > since else self._gen
                          for k in self._rows}
            self._total = sum(r.held for r in self._rows.values())

    def audit(self) -> tuple[int, int]:
        with self._lock:
            return self._total, sum(r.held for r in self._rows.values())

    def sizes(self) -> dict[str, int]:
        with self._lock:
            return {k: r.size for k, r in self._rows.items() if r.size is not None}


class QuotaBlobStore:
    """Marker mixin: see ``wrap``. Instances are real ``BlobStore`` subclasses of the wrapped adapter's kind."""


_UNKNOWN = object()


def check_cap(cap: Any) -> int | None:
    """A cap is None (no cap) or a positive whole number of bytes that fits a signed 64-bit column."""
    if cap is None:
        return None
    if isinstance(cap, bool) or not isinstance(cap, int) or not 0 < cap <= MAX_CAP_BYTES:
        raise ValueError(f"storage cap must be a whole number of bytes from 1 to {MAX_CAP_BYTES}, got {cap!r}")
    return cap


def _make_class(inner_cls: type) -> type:
    """A BlobStore class that declares exactly the wrapped adapter's capabilities, so manifests and ``has`` agree."""

    class _Quota(QuotaBlobStore, BlobStore):
        def __init__(self, inner: BlobStore, ledger: UsageLedger, cap: int | None = DEFAULT_CAP_BYTES,
                     warn_fraction: float = DEFAULT_WARN_FRACTION, emit: Emit | None = None):
            if not 0 < warn_fraction <= 1:
                raise ValueError(f"warn fraction must be in (0, 1], got {warn_fraction!r}")
            self._inner, self._ledger, self.cap = inner, ledger, check_cap(cap)
            self.warn_fraction, self._emit = warn_fraction, emit

        # ---- events ----
        def _event(self, type: str, severity: str, **data: Any) -> None:
            if self._emit is None:
                return
            try:
                self._emit(type, severity, data)
            except Exception:  # an alert that cannot be stored must never decide whether a write happens
                log.exception("could not record storage event %s", type)

        def store_id(self) -> str:
            return self._inner.store_id()

        # ---- writes ----
        def put(self, key: str, data: bytes) -> None:
            check_key(key)
            data = bytes(data)
            try:
                res = self._ledger.reserve(key, len(data), self.cap)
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
                self._inner.put(key, data)
            except BaseException:
                self._after_failed_upload(res)
                raise
            try:
                self._ledger.commit(res)
            except Exception:  # the upload landed; the reservation is already counted, which is the safe side
                log.exception("could not settle the reservation for %r; run `rplat storage check`", key)
            if self.cap is not None and res.used_before < self.cap * self.warn_fraction <= res.used_after:
                self._event("storage_quota_warning", "warn", used=res.used_after, cap=self.cap,
                            percent=round(100 * res.used_after / self.cap, 1))

        def _after_failed_upload(self, res: Reservation) -> None:
            """The upload raised, but may have landed (a lost response). Look before giving bytes back."""
            try:
                actual: Any = self._inner.sizes(res.key).get(res.key)
            except Exception:
                actual = _UNKNOWN
            try:
                if actual is not _UNKNOWN and actual == res.size:
                    self._ledger.commit(res)  # it landed
                elif actual is not _UNKNOWN and actual == res.old:
                    self._ledger.rollback(res)  # it did not: the object is as before
                else:
                    self._ledger.keep(res)
                    log.warning("upload of %r failed and what is stored is unclear; counting the larger size until "
                                "`rplat storage check`", res.key)
                    self._event("storage_usage_uncertain", "warn", key=res.key, requested=res.size)
            except Exception:
                log.exception("could not settle the reservation for %r; run `rplat storage check`", res.key)

        def delete(self, key: str) -> None:
            check_key(key)
            self._inner.delete(key)
            try:
                self._ledger.release(key)
            except Exception:
                log.exception("could not release bytes for deleted %r; run `rplat storage check`", key)

        def release_deleted(self, key: str) -> None:
            """The caller deleted ``key`` from the inner store itself (the checkpoint cleanup does, while it holds
            every writer of the meta store off, this ledger's writes included): release its bytes now."""
            try:
                self._ledger.release(key)
            except Exception:
                log.exception("could not release bytes for deleted %r; run `rplat storage check`", key)

        # ---- pass-through reads ----
        def get(self, key: str) -> bytes:
            return self._inner.get(key)

        def exists(self, key: str) -> bool:
            return self._inner.exists(key)

        def list(self, prefix: str = "") -> list[str]:
            return self._inner.list(prefix)

        def sizes(self, prefix: str = "") -> dict[str, int]:
            return self._inner.sizes(prefix)

        def path(self, key: str) -> str:
            return self._inner.path(key)

        # ---- bucket lifecycle (S3-compatible adapters only) ----
        def get_lifecycle(self) -> list[dict[str, Any]]:
            fn = getattr(self._inner, "get_lifecycle", None)
            if fn is None:
                raise self._unsupported("lifecycle")
            return fn()

        def apply_lifecycle(self) -> list[dict[str, Any]]:
            fn = getattr(self._inner, "apply_lifecycle", None)
            if fn is None:
                raise self._unsupported("lifecycle")
            return fn()

        # ---- reading and fixing usage ----
        def status(self, top: int = 5) -> dict[str, Any]:
            used = self._ledger.used()
            by = sorted(self._ledger.by_prefix().items(), key=lambda kv: (-kv[1], kv[0]))[:top]
            return {"store": self.store_id(), "used_bytes": used, "cap_bytes": self.cap,
                    "percent": None if self.cap is None else round(100 * used / self.cap, 2),
                    "warn_at_percent": None if self.cap is None else round(100 * self.warn_fraction, 1),
                    "largest_prefixes": [{"prefix": p, "bytes": n} for p, n in by]}

        def reconcile(self, apply: bool = True, force: bool = False) -> dict[str, Any]:
            """Compare this store's ledger with a real listing. With ``apply`` the ledger is made to match it.

            Only this store's rows change, and a key reserved, written or in flight since the listing began is never
            lowered by it, so it is safe to run while writers are active. ``force`` lets the listing win even over
            those (clears reservations a crashed process left; only when nothing is writing).
            """
            since = self._ledger.generation()  # before the listing: later changes are never lowered by it
            real = self._inner.sizes()
            ledger = self._ledger.sizes()
            before = self._ledger.used()
            real_total = sum(real.values())
            drift = {
                "missing_from_ledger": sorted(k for k in real if k not in ledger),
                "not_in_bucket": sorted(k for k in ledger if k not in real),
                "size_differs": sorted(k for k in real if k in ledger and real[k] != ledger[k]),
            }
            if apply:
                self._ledger.replace(real, since, force)
            return {"store": self.store_id(), "ledger_bytes_before": before, "real_bytes": real_total,
                    "drift_bytes": real_total - before, "objects": len(real), "drift": drift, "corrected": apply,
                    "cap_bytes": self.cap}

    _Quota.__name__ = _Quota.__qualname__ = f"Quota({inner_cls.__name__})"
    _Quota.__doc__ = f"{inner_cls.__name__} behind the storage cap."
    _Quota.__module__ = inner_cls.__module__  # manifests and origin point at the adapter that does the storing
    _Quota.ADAPTER_NAME, _Quota.SLOT = inner_cls.ADAPTER_NAME, inner_cls.SLOT
    _Quota.CAPABILITIES = frozenset(inner_cls.CAPABILITIES)
    _Quota.REQUIRES, _Quota.BLOCKS = tuple(inner_cls.REQUIRES), inner_cls.BLOCKS
    return _Quota


_CLASSES: dict[type, type] = {}


def wrap(inner: BlobStore, meta: Any, *, cap: int | None = DEFAULT_CAP_BYTES,
         warn_fraction: float = DEFAULT_WARN_FRACTION, emit: Emit | None = None) -> BlobStore:
    """``inner`` behind ``cap`` (None: no cap), with usage kept in ``meta`` for this store alone.

    A store that is already wrapped is unwrapped and wrapped again, so the cap, warning point and event callback
    given here always win over whatever an earlier wrapper had.
    """
    if isinstance(inner, QuotaBlobStore):
        inner = inner._inner
    make = getattr(meta, "usage_ledger", None)
    if make is None:
        raise ValueError(f"meta adapter {type(meta).__name__} cannot keep storage usage (no usage_ledger()); "
                         "the cap cannot be enforced, so it is refused")
    cls = _CLASSES.setdefault(type(inner), _make_class(type(inner)))
    add_user = getattr(inner, "add_user", None)
    if add_user is not None:  # a local directory records which meta stores use it (checkpoint cleanup reads it)
        add_user(getattr(meta, "store_key", None))
    return cls(inner, make(inner.store_id()), cap, warn_fraction, emit)
