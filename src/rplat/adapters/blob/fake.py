"""In-memory blob store."""
from __future__ import annotations

from rplat.slots import BlobStore, check_key, register


@register("blob", "fake")
class FakeBlobStore(BlobStore):
    """Bytes in a dict. Tests only."""

    FAKE = True

    def __init__(self):
        self._data: dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> None:
        self._data[check_key(key)] = bytes(data)

    def get(self, key: str) -> bytes:
        try:
            return self._data[check_key(key)]
        except KeyError:
            raise KeyError(key) from None

    def exists(self, key: str) -> bool:
        return check_key(key) in self._data

    def list(self, prefix: str = "") -> list[str]:
        return sorted(k for k in self._data if k.startswith(prefix))

    def delete(self, key: str) -> None:
        self._data.pop(check_key(key), None)

    def sizes(self, prefix: str = "") -> dict[str, int]:
        return {k: len(v) for k, v in sorted(list(self._data.items())) if k.startswith(prefix)}
