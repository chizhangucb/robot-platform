"""Blob store in a local directory: the offline default."""
from __future__ import annotations

import contextlib
import os
import secrets
from pathlib import Path
from typing import Iterator

from rplat.slots import BlobStore, check_key, register

_TMP = ".rplat-tmp"


@register("blob", "local")
class LocalBlobStore(BlobStore):
    """Files under a local directory."""

    CAPABILITIES = frozenset({"local_path"})

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["LocalBlobStore"]:
        yield cls(str(workdir / "blobs"))

    def store_id(self) -> str:
        return f"local:{self.root.resolve()}"

    def _p(self, key: str) -> Path:
        if check_key(key).endswith(_TMP):
            raise ValueError(f"bad blob key {key!r}: {_TMP} is reserved for partial writes")
        return self.root / key

    def put(self, key: str, data: bytes) -> None:
        """Write to a hidden temp file beside the key, then rename it into place. A write or rename that fails (a
        full disk, Ctrl-C) removes the temp file: nothing of a failed put is left behind."""
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{secrets.token_hex(4)}{_TMP}")
        try:
            tmp.write_bytes(bytes(data))
            os.replace(tmp, p)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def get(self, key: str) -> bytes:
        try:
            return self._p(key).read_bytes()
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            raise KeyError(key) from None

    def exists(self, key: str) -> bool:
        return self._p(key).is_file()

    def list(self, prefix: str = "") -> list[str]:
        out = []
        for p in self.root.rglob("*"):
            if p.is_file() and not p.name.endswith(_TMP):
                k = p.relative_to(self.root).as_posix()
                if k.startswith(prefix):
                    out.append(k)
        return sorted(out)

    def sizes(self, prefix: str = "") -> dict[str, int]:
        return {k: (self.root / k).stat().st_size for k in self.list(prefix)}

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def path(self, key: str) -> str:
        return str(self._p(key))
