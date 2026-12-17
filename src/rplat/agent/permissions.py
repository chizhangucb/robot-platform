"""Permission levels for agents at a cell, and the cell's agent keys (ADR 0021).

Three levels, each including the ones below it:

- ``R0`` observe: read the cell's state and its skills. No effect anywhere.
- ``R1`` plan: ask the planner for a plan and check it against the cell's skills. Nothing moves.
- ``R2`` act: run skills on the cell. Motion, always through System 0, recorded as a session whose frames say
  ``planner``. Only on a simulated station: an agent never holds a start token (ADR 0005, ADR 0012), so R2 on a real
  station is refused whatever the key says.

Every tool states its level (``rplat.agent.server``); a key reaches a tool only at or above that level, on its own
station. A key is ``rplat_ak_<key id>.<secret>``. The cell keeps only the secret's SHA-256 with the key's level,
station and workspace, in ``<home>/agent/keys.json`` (mode 0600, written whole by rename under a lock), and records
``agent_key_issued`` and ``agent_key_revoked`` events with the key id, never the secret. Revoking takes effect on the
next call: the file is read again whenever it changes.

Fails closed: a key in another form, an unknown or revoked key id, a wrong secret, a key for another station, a
file that is missing, unreadable, not JSON, of the wrong shape, or writable by anyone but its owner refuses the call
with the reason named (``Refused``). Nothing falls back to a level.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import stat
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

LEVELS = ("R0", "R1", "R2")
KEY_PREFIX = "rplat_ak_"
KEY_ID = re.compile(r"^[a-z0-9]{16}$")
KEY_FORM = re.compile(r"^rplat_ak_([a-z0-9]{16})\.([A-Za-z0-9_-]{32,128})$")
FILE_VERSION = 1


class Refused(PermissionError):
    """A call the cell will not run, with why. Never an exception the caller can read as a pass. ``detail`` is for
    the server's own log and its owner (a file path, say): never sent to a caller, who may not hold a key at all."""

    def __init__(self, message: str = "", detail: str | None = None):
        super().__init__(message)
        self.detail = detail


def rank(level: str) -> int:
    """0, 1 or 2. Anything else is refused: an unknown level is no level."""
    if level not in LEVELS:
        raise Refused(f"unknown level {level!r}; levels are {', '.join(LEVELS)}")
    return LEVELS.index(level)


def allows(have: str, need: str) -> bool:
    return rank(have) >= rank(need)


@dataclass(frozen=True)
class Grant:
    """What one key may do: its level on one station of one workspace."""

    key_id: str
    level: str
    station: str
    workspace_id: str
    name: str
    issued_ns: int
    revoked_ns: int | None = None
    sha256: str = ""  # of the secret, hex

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("sha256")
        return d


def _digest(secret: str) -> str:
    return hashlib.sha256(secret.encode()).hexdigest()


def fingerprint(key: str) -> str:
    """A short, one-way tag of whatever was presented, for the log of a refused call: never the key itself."""
    return hashlib.sha256(key.encode("utf-8", "replace")).hexdigest()[:12] if isinstance(key, str) else "none"


class KeyStore:
    """The cell's agent keys under one home. Thread-safe; safe across processes (one lock file)."""

    def __init__(self, home: str | Path):
        self.dir = Path(home) / "agent"
        self.path = self.dir / "keys.json"
        self._lock = threading.Lock()
        self._cache: tuple[tuple[int, int, int, int], dict[str, Grant]] | None = None

    # ---- reading ----

    def _read(self) -> dict[str, Grant]:
        """Every grant, read again when the file changed. Refused when the file cannot be trusted."""
        try:  # one open file: the checks and the read are of the same file, whatever replaces it meanwhile
            fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        except FileNotFoundError:
            raise Refused("no agent keys at this cell: issue one with `rplat agent key add`",
                          f"{self.path} does not exist") from None
        except OSError as e:
            raise Refused(f"cannot read the cell's agent keys: {e.strerror or type(e).__name__}",
                          f"{self.path}: {e}") from None
        with os.fdopen(fd, "rb") as f:
            return self._read_open(f)

    def _read_open(self, f: Any) -> dict[str, Grant]:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise Refused("the cell's agent key file is not a regular file", f"{self.path} is not a regular file")
        if st.st_mode & 0o077:
            raise Refused("the cell's agent key file is readable or writable by others: refusing every key until "
                          "it is 0600", f"{self.path} has mode {stat.S_IMODE(st.st_mode):o}")
        if st.st_uid != os.getuid():
            raise Refused("the cell's agent key file is owned by another user", f"{self.path} is owned by uid "
                          f"{st.st_uid}")
        sig = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        with self._lock:
            if self._cache is not None and self._cache[0] == sig:
                return self._cache[1]
        try:
            raw = json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError) as e:
            raise Refused(f"the cell's agent keys cannot be read: {type(e).__name__}", f"{self.path}: {e}") from None
        grants = self._parse(raw)
        with self._lock:
            self._cache = (sig, grants)
        return grants

    def _parse(self, raw: Any) -> dict[str, Grant]:
        if not isinstance(raw, dict) or raw.get("version") != FILE_VERSION or not isinstance(raw.get("keys"), list):
            raise Refused(f"the cell's agent key file is not a version {FILE_VERSION} key file", str(self.path))
        out: dict[str, Grant] = {}
        for i, k in enumerate(raw["keys"]):
            try:
                g = Grant(**k)
            except TypeError:
                raise Refused(f"the cell's agent key file: key entry {i} has the wrong fields", str(self.path)) from None
            ok = (KEY_ID.match(str(g.key_id)) and g.level in LEVELS and isinstance(g.station, str) and g.station
                  and isinstance(g.workspace_id, str) and g.workspace_id and isinstance(g.issued_ns, int)
                  and (g.revoked_ns is None or isinstance(g.revoked_ns, int))
                  and isinstance(g.sha256, str) and re.fullmatch(r"[0-9a-f]{64}", g.sha256))
            if not ok or g.key_id in out:
                raise Refused(f"the cell's agent key file: key entry {i} is malformed or repeats a key id",
                              str(self.path))
            out[g.key_id] = g
        return out

    def check(self, key: Any) -> Grant:
        """The live grant for ``key``, or ``Refused`` naming why."""
        if not isinstance(key, str) or not key:
            raise Refused("no agent key was presented")
        m = KEY_FORM.match(key.strip())
        if m is None:
            raise Refused("the presented key is not an rplat agent key")
        key_id, secret = m.groups()
        g = self._read().get(key_id)
        # compare a digest either way, so an unknown id and a wrong secret take the same path
        want = g.sha256 if g is not None else "0" * 64
        if not hmac.compare_digest(want, _digest(secret)) or g is None:
            raise Refused("unknown agent key, or a wrong secret")
        if g.revoked_ns is not None:
            raise Refused(f"agent key {key_id} is revoked")
        return g

    def list(self) -> list[Grant]:
        try:
            return sorted(self._read().values(), key=lambda g: g.issued_ns)
        except Refused:
            if not self.path.exists():
                return []
            raise

    # ---- changing ----

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Grant]]:
        self.dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.dir / "keys.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            grants = self._read() if self.path.exists() else {}
            yield grants
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _write(self, grants: dict[str, Grant]) -> None:
        tmp = self.path.with_name(f".keys.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        data = {"version": FILE_VERSION, "keys": [asdict(g) for g in sorted(grants.values(),
                                                                             key=lambda g: g.issued_ns)]}
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        with self._lock:
            self._cache = None

    def issue(self, *, level: str, station: str, workspace_id: str, name: str = "",
              on_issue=None, on_fail=None) -> tuple[Grant, str]:
        """A new key. Returns the grant and the key text, shown once. ``on_issue(grant)`` runs before the file is
        written (the event record): if it raises, no key exists. If the file write then fails, ``on_fail(grant,
        error)`` records that the key recorded as issued does not exist, and the error is raised."""
        rank(level)
        if not isinstance(station, str) or not station:
            raise ValueError("a key is for one station: name it")
        secret = secrets.token_urlsafe(32)
        with self._locked() as grants:
            key_id = secrets.token_hex(8)
            while key_id in grants:
                key_id = secrets.token_hex(8)
            g = Grant(key_id=key_id, level=level, station=station, workspace_id=workspace_id, name=str(name or ""),
                      issued_ns=time.time_ns(), sha256=_digest(secret))
            if on_issue is not None:
                on_issue(g)
            try:
                self._write({**grants, key_id: g})
            except BaseException as e:
                if on_fail is not None:
                    with contextlib.suppress(Exception):
                        on_fail(g, e)
                raise
        return g, f"{KEY_PREFIX}{key_id}.{secret}"

    def revoke(self, key_id: str, on_revoke=None, on_fail=None) -> Grant:
        """Revoke ``key_id``. ``on_revoke(grant)`` records it first; the file change is what takes effect. If the
        file write then fails, ``on_fail(grant, error)`` records that the key is still live, and the error is
        raised."""
        with self._locked() as grants:
            g = grants.get(key_id)
            if g is None:
                raise KeyError(f"no agent key {key_id!r} at this cell")
            if g.revoked_ns is not None:
                return g
            g = Grant(**{**asdict(g), "revoked_ns": time.time_ns()})
            if on_revoke is not None:
                on_revoke(g)
            try:
                self._write({**grants, key_id: g})
            except BaseException as e:
                if on_fail is not None:
                    with contextlib.suppress(Exception):
                        on_fail(g, e)
                raise
        return g
