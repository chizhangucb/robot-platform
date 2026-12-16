"""The console login: sign-in codes printed in the terminal that runs ``rplat web``, never emailed.

Used only by ``rplat web`` (``rplat.api.local_web``), which builds it itself. It is never registered: the module name
starts with ``_``, so the registry scan skips it, and it has no ``@register``. So ``RPLAT_LOGIN``, ``rplat serve``
and ``rplat.yaml`` (which has no login key) cannot name it; only code that imports this module can build one.

- A code is ten characters from Crockford's base32 (about 50 bits), shown as ``XXXXX-XXXXX``. Each challenge takes
  one try, right or wrong, and lasts ``CODE_S``. At most ``MAX_PENDING`` challenges wait at once; the oldest goes.
- Whoever reads the terminal owns the home, so the address typed is taken as theirs: the session's ``Identity``
  carries it as ``email``, under subject ``console:<address>``. It is only ever offered on loopback (``local_web``).
- ``on_sign_in(session)`` runs after the code checks and before the session is handed back; if it raises, the
  session is revoked and the sign-in refused (``AuthError``), so nobody is signed in half way.
- Everything is in memory: stopping ``rplat web`` signs everyone out.
"""
from __future__ import annotations

import contextlib
import hmac
import secrets
import threading
import time
from typing import Any, Callable, Iterator

from rplat.slots import AuthError, Identity, Login, LoginSession

CODE_S = 600  # a sign-in code is good for ten minutes
SESSION_S = 12 * 3600  # a sign-in lasts a working day
MAX_PENDING = 32
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32: no I, L, O or U
CODE_LEN = 10
SUBJECT_PREFIX = "console:"
LOCAL_PREFIX = "local:"  # rplat.api.local_owner.LOCAL_SUBJECT_PREFIX
MAX_EMAIL = 320


def clean_email(email: Any) -> str:
    """``email`` lower-cased and checked, else ``ValueError`` naming why. Printable only: it is echoed to a terminal."""
    if not isinstance(email, str):
        raise ValueError("not an email address: give one")
    e = email.strip().lower()
    local, at, domain = e.partition("@")
    if (not at or not local or not domain or "@" in domain or len(e) > MAX_EMAIL or not e.isprintable()
            or not e.isascii() or any(c.isspace() for c in e)):
        raise ValueError(f"not an email address: {email!r}")
    return e


def _norm_code(code: Any) -> str:
    return "".join(c for c in code.upper() if c not in "- ") if isinstance(code, str) else ""


class ConsoleLogin(Login):
    """Sign-in codes printed to the terminal running ``rplat web``. Not registered: only ``rplat web`` builds it."""

    SLOT = "login"
    ADAPTER_NAME = "console"
    CAPABILITIES = frozenset({"email_link"})
    CODE_IN_TERMINAL = True  # the sign-in pages say the code is in the terminal, not an email

    def __init__(self, say: Callable[[str], None], clock: Callable[[], float] = time.time):
        self._say = say
        self.clock = clock
        self.on_sign_in: Callable[[LoginSession], None] | None = None
        self.notes: dict[str, str] = {}  # login subject -> what the workspaces page tells it (``notice``)
        self._lock = threading.Lock()
        self._challenges: dict[str, tuple[str, str, float]] = {}  # challenge -> (email, code, good until)
        self._tokens: dict[str, tuple[Identity, int]] = {}  # token -> (identity, expires_at_ns)

    def start_email_link(self, email: str) -> str:
        email = clean_email(email)
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))
        challenge = secrets.token_urlsafe(18)
        # printed first: a code that could not be shown to anyone is never kept
        self._say(f"sign-in code for {email}: {code[:5]}-{code[5:]} (good for {CODE_S // 60} minutes, one try)")
        with self._lock:
            now = self.clock()
            for c in [c for c, (_, _, until) in self._challenges.items() if until <= now]:
                del self._challenges[c]
            while len(self._challenges) >= MAX_PENDING:
                del self._challenges[next(iter(self._challenges))]
            self._challenges[challenge] = (email, code, now + CODE_S)
        return challenge

    def complete_email_link(self, challenge: str, code: str) -> LoginSession:
        with self._lock:
            found = self._challenges.pop(challenge, None) if isinstance(challenge, str) else None  # one try
        if found is None:
            raise AuthError("unknown, used or expired sign-in code")
        email, want, until = found
        if self.clock() >= until:
            raise AuthError("unknown, used or expired sign-in code")
        if not hmac.compare_digest(want.encode(), _norm_code(code).encode()):
            raise AuthError("wrong sign-in code")
        session = self._issue(Identity(subject=f"{SUBJECT_PREFIX}{email}", kind="person", email=email))
        hook = self.on_sign_in
        if hook is not None:
            try:
                hook(session)
            except BaseException as e:
                self.revoke(session.token)
                if not isinstance(e, Exception):
                    raise
                raise AuthError(f"the code was right, but joining the local workspace failed "
                                f"({type(e).__name__}: {e}); nobody is signed in") from e
        return session

    def _issue(self, ident: Identity, lifetime_s: float = SESSION_S) -> LoginSession:
        token = secrets.token_urlsafe(32)
        expires = int((self.clock() + lifetime_s) * 1e9)
        with self._lock:
            self._tokens[token] = (ident, expires)
        return LoginSession(token=token, identity=ident, expires_at_ns=expires)

    @contextlib.contextmanager
    def owner_token(self, subject: str) -> Iterator[str]:
        """A token for the home's local owner (``local:<home id>``), good for this block only and revoked when it
        ends however it ends. ``rplat web`` uses it to add a person on their first sign-in, as that owner."""
        if not isinstance(subject, str) or not subject.startswith(LOCAL_PREFIX) or subject == LOCAL_PREFIX:
            raise ValueError(f"not a local owner's subject: {subject!r}")
        token = self._issue(Identity(subject=subject, kind="person"), lifetime_s=60).token
        try:
            yield token
        finally:
            self.revoke(token)

    def notice(self, identity: Any) -> str | None:
        """A line for the workspaces page of this signed-in person, or None (``rplat web`` sets them)."""
        return self.notes.get(getattr(identity, "subject", None) or "")

    def verify(self, token: str) -> Identity:
        with self._lock:
            found = self._tokens.get(token) if isinstance(token, str) and token else None
        if found is None:
            raise AuthError("unknown or revoked token")
        ident, expires = found
        if self.clock() * 1e9 >= expires:
            self.revoke(token)
            raise AuthError("token expired")
        return ident

    def revoke(self, token: str) -> None:
        with self._lock:
            self._tokens.pop(token, None)
