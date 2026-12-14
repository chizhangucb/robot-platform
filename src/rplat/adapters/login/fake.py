"""In-memory login: email links with one-time codes, agent keys, revocation."""
from __future__ import annotations

import hmac
import secrets
import time
from typing import Callable

from rplat.slots import AuthError, Identity, Login, LoginSession, register

SESSION_S = 3600


@register("login", "fake")
class FakeLogin(Login):
    """Codes land in ``outbox`` instead of an inbox. Tests only."""

    CAPABILITIES = frozenset({"email_link", "agent_keys"})
    FAKE = True

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.outbox: dict[str, str] = {}  # email -> latest code
        self._challenges: dict[str, tuple[str, str]] = {}  # challenge -> (email, code)
        self._tokens: dict[str, tuple[Identity, int]] = {}  # token -> (identity, expires_at_ns)

    def inbox(self, email: str) -> str:
        """The code the last link sent to ``email`` carried (the conformance test reads mail here)."""
        return self.outbox[email]

    def start_email_link(self, email: str) -> str:
        if "@" not in email:
            raise ValueError(f"not an email address: {email!r}")
        challenge, code = secrets.token_urlsafe(12), secrets.token_urlsafe(16)
        self._challenges[challenge] = (email, code)
        self.outbox[email] = code
        return challenge

    def complete_email_link(self, challenge: str, code: str) -> LoginSession:
        found = self._challenges.pop(challenge, None)  # one try per link, right or wrong
        if found is None or not hmac.compare_digest(found[1], code):
            raise AuthError("unknown, used or wrong sign-in link")
        email = found[0]
        ident = Identity(subject=f"user:{email}", kind="person", email=email)
        return self._issue(ident)

    def issue_agent_key(self, subject: str) -> str:
        return self._issue(Identity(subject=subject, kind="agent")).token

    def _issue(self, ident: Identity) -> LoginSession:
        token = secrets.token_urlsafe(24)
        expires = int((self.clock() + SESSION_S) * 1e9)
        self._tokens[token] = (ident, expires)
        return LoginSession(token=token, identity=ident, expires_at_ns=expires)

    def verify(self, token: str) -> Identity:
        found = self._tokens.get(token) if isinstance(token, str) and token else None
        if found is None:
            raise AuthError("unknown or revoked token")
        ident, expires = found
        if self.clock() * 1e9 >= expires:
            raise AuthError("token expired")
        return ident

    def revoke(self, token: str) -> None:
        self._tokens.pop(token, None)

    def revoke_subject(self, subject: str) -> None:
        """Revoke every token issued for ``subject`` (an agent member removed)."""
        for t in [t for t, (ident, _) in self._tokens.items() if ident.subject == subject]:
            del self._tokens[t]
