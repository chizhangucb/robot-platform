"""Blob store in a local directory: the offline default.

The directory also records which meta stores use it (``.rplat-users.json`` at its root, never a key): every
``Platform`` adds its meta store when it opens the directory (``add_user``), so a cleanup can tell whether records it
does not read may name a file here (``users``). The first open writes it, and the users are complete only if the
directory held no file then: one used before this build recorded its users has users nobody can name.

Every put under ``checkpoints/`` (any spelling) holds the artifact lock (``artifact_lock``), the lock the checkpoint
cleanup holds from its first list to its last delete: a put (training, a sync push or pull) lands before the cleanup
looks, so its fresh file is kept by age, or after the cleanup is done, never between its look and its delete.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Iterator, NamedTuple

from rplat.slots import BlobStore, check_key, register

_TMP = ".rplat-tmp"
#: at the root: every meta store that has used this directory (``add_user``). Never a key
USERS_FILE = ".rplat-users.json"
#: the top directory of checkpoint artifacts: every put there holds the artifact lock
ARTIFACT_DIR = "checkpoints"
_held = threading.local()  # the artifact locks this thread holds (real paths), so a nested take does not wait on itself


@contextlib.contextmanager
def artifact_lock(d: str | os.PathLike, timeout_s: float | None = None) -> Iterator[None]:
    """An exclusive ``flock`` on directory ``d`` (made if missing), shared by every process and thread on this host
    that names the same directory. Taken again on a thread that holds it, it is held already and does not wait. With
    ``timeout_s``, ``TimeoutError`` if not free within that long."""
    key = os.path.realpath(d)
    held = _held.__dict__.setdefault("dirs", set())
    if key in held:
        yield
        return
    os.makedirs(key, exist_ok=True)
    fd = os.open(key, os.O_RDONLY)
    try:
        _flock(fd, fcntl.LOCK_EX, timeout_s)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
    finally:
        os.close(fd)  # closing the descriptor drops the lock


class Users(NamedTuple):
    """Who uses a blob directory: the meta stores recorded, and why that list may not be all of them (``None``: it
    is all of them)."""

    stores: frozenset[str]
    unknown: str | None


def _flock(fd: int, op: int, timeout_s: float | None) -> None:
    """``flock`` ``fd``; with ``timeout_s``, give up after that long (``TimeoutError``) instead of waiting for ever."""
    if timeout_s is None:
        fcntl.flock(fd, op)
        return
    end = time.monotonic() + timeout_s
    while True:
        try:
            fcntl.flock(fd, op | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if time.monotonic() >= end:
                raise TimeoutError(f"held by another process for more than {timeout_s:g} s") from None
            time.sleep(0.02)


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
        if key.lower() == USERS_FILE:  # any case: on a case-insensitive disk every spelling is that file
            raise ValueError(f"bad blob key {key!r}: {USERS_FILE} is reserved for the store's list of users")
        return self.root / key

    def put(self, key: str, data: bytes) -> None:
        """Write to a hidden temp file beside the key, then rename it into place. A write or rename that fails (a
        full disk, Ctrl-C) removes the temp file: nothing of a failed put is left behind."""
        p = self._p(key)
        top = p.relative_to(self.root).parts[0]
        art = top.lower() == ARTIFACT_DIR  # any case: on a case-insensitive disk every spelling is that directory
        with artifact_lock(self.root / top) if art else contextlib.nullcontext():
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
        users = self.root / USERS_FILE
        for p in self.root.rglob("*"):
            if p.is_file() and not p.name.endswith(_TMP) and p != users:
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

    # ---- who uses this directory ----

    @contextlib.contextmanager
    def _users_lock(self, op: int, timeout_s: float | None) -> Iterator[None]:
        fd = os.open(self.root, os.O_RDONLY)
        try:
            _flock(fd, op, timeout_s)
            yield
        finally:
            os.close(fd)  # closing the descriptor drops the lock

    def _read_users(self) -> Users | None:
        """The recorded users; ``None`` when nothing is recorded yet. A file that cannot be read or is not the
        shape written here names nobody for sure (``unknown``)."""
        f = self.root / USERS_FILE
        try:
            d = json.loads(f.read_text())
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            return Users(frozenset(), f"{f} cannot be read ({type(e).__name__}: {e})")
        stores, unknown = (d.get("stores"), d.get("unknown")) if isinstance(d, dict) else (None, None)
        if not (isinstance(stores, list) and all(isinstance(x, str) and x for x in stores)
                and (unknown is None or (isinstance(unknown, str) and unknown))):
            return Users(frozenset(), f"{f} is not a list of users written by rplat")
        return Users(frozenset(stores), unknown)

    def _write_users(self, users: Users) -> None:
        f = self.root / USERS_FILE
        tmp = f.with_name(f"{f.name}.{os.getpid()}.{secrets.token_hex(4)}{_TMP}")
        try:
            tmp.write_text(json.dumps({"stores": sorted(users.stores), "unknown": users.unknown}))
            os.replace(tmp, f)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _holds_files(self) -> bool:
        return any(p.is_file() and not p.name.endswith(_TMP) and p.name != USERS_FILE
                   for p in self.root.rglob("*"))

    def add_user(self, store: str | None) -> None:
        """Record that the meta store named ``store`` uses this directory (``None``: one with no name, which makes
        the users unknown). Waits for a cleanup that holds ``users`` to finish. Raises when it cannot be recorded:
        a user nobody recorded is one a cleanup would not know of."""
        with self._users_lock(fcntl.LOCK_EX, None):
            cur = self._read_users()
            if cur is None:
                cur = Users(frozenset(), "the directory held files before rplat recorded who uses it"
                            if self._holds_files() else None)
            new = Users(cur.stores | ({store} if store else set()),
                        cur.unknown or (None if store else "a meta store with no name used it"))
            if new != cur or not (self.root / USERS_FILE).is_file():
                self._write_users(new)

    @contextlib.contextmanager
    def users(self, timeout_s: float) -> Iterator[Users]:
        """Who uses this directory, held: no new user is added (``add_user`` waits) until the block ends.
        ``TimeoutError`` if a user is being added for more than ``timeout_s``."""
        with self._users_lock(fcntl.LOCK_SH, timeout_s):
            cur = self._read_users()
            yield cur if cur is not None else Users(frozenset(), "no list of users is recorded")
