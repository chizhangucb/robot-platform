"""Storage slots: blob (files), meta (records), metrics (time series)."""
from __future__ import annotations

import abc
import os
import secrets
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

from rplat.slots.base import Adapter

if TYPE_CHECKING:
    from rplat.schema import Record

R = TypeVar("R", bound="Record")


def check_key(key: str) -> str:
    """Blob keys are relative POSIX paths: no empty part, no '.' or '..', no leading '/', no backslash."""
    if not isinstance(key, str) or not key or key.startswith("/") or "\\" in key or "\x00" in key:
        raise ValueError(f"bad blob key {key!r}")
    if any(part in ("", ".", "..") for part in key.split("/")):
        raise ValueError(f"bad blob key {key!r}")
    return key


class BlobStore(Adapter, abc.ABC):
    """Files by key. Keys are checked by ``check_key`` on every call. A missing key is KeyError."""

    KNOWN_CAPABILITIES = frozenset({"local_path"})
    CAPABILITY_METHODS = {"local_path": ("path",)}

    @abc.abstractmethod
    def put(self, key: str, data: bytes) -> None: ...
    @abc.abstractmethod
    def get(self, key: str) -> bytes: ...
    @abc.abstractmethod
    def exists(self, key: str) -> bool: ...
    @abc.abstractmethod
    def list(self, prefix: str = "") -> list[str]:
        """Every key that starts with ``prefix``, sorted."""
    @abc.abstractmethod
    def delete(self, key: str) -> None:
        """Remove ``key``. Removing a missing key is not an error."""
    #: True for adapters that reach a paid remote service: the storage cap applies to them by default
    REMOTE: ClassVar[bool] = False

    def store_id(self) -> str:
        """Names the storage this instance writes to, so usage is counted per store. Adapters that can
        reach the same storage from two instances override this (bucket and prefix, root path)."""
        if getattr(self, "_uid", None) is None:
            self._uid = secrets.token_hex(8)
        return f"{self.ADAPTER_NAME or type(self).__name__}:instance-{self._uid}"
    def sizes(self, prefix: str = "") -> dict[str, int]:
        """Key -> size in bytes for every key under ``prefix``. Adapters override this to avoid reading each object."""
        return {k: len(self.get(k)) for k in self.list(prefix)}
    def put_file(self, key: str, path: str) -> None:
        with open(path, "rb") as f:
            self.put(key, f.read())
    def get_file(self, key: str, path: str) -> str:
        data = self.get(key)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path
    def path(self, key: str) -> str:
        """A local file path for ``key``. Capability ``local_path``."""
        raise self._unsupported("local_path")


class MetaStore(Adapter, abc.ABC):
    """Stores schema records.

    - ``put`` of a ``WriteOnce`` record whose id is stored: an equal record is a no-op, a different one is
      refused with ValueError naming write-once.
    - ``put`` of a mutable record never changes its ``workspace_id`` or ``created_at`` (ValueError).
    - Both hold across store instances on the same data (``reopen``), with no window between check and write.
    - ``created_at`` is compared and ordered as a UTC instant.
    """

    @abc.abstractmethod
    def put(self, record: R) -> R: ...
    @abc.abstractmethod
    def get(self, cls: type[R], id: str) -> R:
        """Missing: KeyError."""
    @abc.abstractmethod
    def find(self, cls: type[R], **where: Any) -> list[R]:
        """Records of ``cls`` whose fields equal ``where`` (``a__b`` reaches into nested fields), oldest first."""
    @abc.abstractmethod
    def update(self, cls: type[R], id: str, **fields: Any) -> R: ...
    @abc.abstractmethod
    def reopen(self) -> "MetaStore":
        """Another store instance on the same data, as a second process would open it."""
    def all(self, cls: type[R]) -> list[R]:
        return self.find(cls)
    def try_get(self, cls: type[R], id: str | None) -> R | None:
        if not id:
            return None
        try:
            return self.get(cls, id)
        except KeyError:
            return None


class Metrics(Adapter, abc.ABC):
    """Time series of numbers with tags."""

    @abc.abstractmethod
    def write(self, name: str, value: float, tags: dict[str, str], t: float | None = None) -> None:
        """NaN and infinity are refused (ValueError)."""
    @abc.abstractmethod
    def query(self, name: str, tags: dict[str, str] | None = None,
              since: float | None = None) -> list[tuple[float, float, dict[str, str]]]:
        """(t, value, tags) for points whose tags include ``tags`` and ``t >= since``, oldest first."""
