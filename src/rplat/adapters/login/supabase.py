"""Login through Supabase Auth: email links (a one-time code or the link itself), agent keys, revocation.

Talks plain HTTP to Supabase's Auth and REST endpoints (httpx, imported when first used), so no vendor SDK.

- People sign in by email link. ``start_email_link`` asks Supabase to mail a code; ``complete_email_link`` trades
  it for a session, once: the challenge is burnt on the first try, right or wrong. The code may be the six digits
  from the mail or the whole link pasted back: the link Supabase makes carries the hashed token as ``token``
  (``{{ .ConfirmationURL }}``), a custom template may name it ``token_hash``; both are accepted.
- An ``Identity`` carries an email only when Supabase says the address is confirmed (``email_confirmed_at``), so
  an address nobody proved never matches a membership waiting for it.
- ``verify`` asks Supabase who a token belongs to and keeps the answer for ``cache_s`` seconds (never past the
  token's own expiry), so a request costs no network call when the key is cached. A revoke in this process
  takes effect at once; in another process within ``cache_s``. ``verify_fresh`` always asks Supabase: changes of
  access and start tokens use it, so a sign-out or a deleted account counts at once.
- Agent keys are ours, not Supabase users: ``rpk_<key id>_<secret>``. Only the sha256 of the secret is kept,
  in the ``rplat_agent_keys`` table (``supabase/migrations``), reached with the service role key.
- Anything Supabase refuses is ``AuthError``. Supabase being down or answering garbage is ``LoginUnavailable``
  (not an AuthError), which the API logs and still refuses.

Google sign-in is not declared: it waits for Chi to approve the OAuth client (``docs/build-plan.md``, gates).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qs, urlsplit

from rplat.slots import AuthError, Identity, Login, LoginSession, register

AGENT_KEY_PREFIX = "rpk_"
MAX_TOKEN_LEN = 8192
_KEY_RE = re.compile(r"^rpk_([0-9a-f]{16})_([A-Za-z0-9_-]{43})$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
KEYS_TABLE = "rplat_agent_keys"


class LoginUnavailable(RuntimeError):
    """Supabase could not be asked (network, 5xx, an answer that does not parse). Never a pass."""


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _jwt_exp(token: str) -> float | None:
    """The ``exp`` claim of a JWT, read without checking the signature (Supabase already checked it)."""
    try:
        part = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        exp = claims.get("exp")
        return float(exp) if isinstance(exp, (int, float)) and not isinstance(exp, bool) else None
    except (IndexError, ValueError, TypeError):
        return None


@register("login", "supabase")
class SupabaseLogin(Login):
    """Supabase Auth: sign-in by email link, agent keys in our own table, tokens checked and cached."""

    CAPABILITIES = frozenset({"email_link", "agent_keys"})
    REQUIRES = ("env:SUPABASE_URL", "env:SUPABASE_ANON_KEY", "env:SUPABASE_SERVICE_ROLE_KEY")
    BLOCKS = "signing in to the shared server by email link, and agent keys"

    def __init__(self, url: str | None = None, anon_key: str | None = None, service_key: str | None = None, *,
                 transport: Any = None, send_mail: bool = True, cache_s: float = 30.0,
                 clock: Callable[[], float] = time.time, timeout_s: float = 10.0, cache_max: int = 10_000):
        self.url = (url or os.environ["SUPABASE_URL"]).rstrip("/")
        self._anon = anon_key or os.environ["SUPABASE_ANON_KEY"]
        self._service = service_key or os.environ["SUPABASE_SERVICE_ROLE_KEY"]
        self._transport = transport
        self._send_mail = send_mail  # False: links are made by the admin API and never mailed (live conformance)
        self._outbox: dict[str, str] = {}  # email -> code, only when send_mail is False
        self.cache_s = cache_s
        self.clock = clock
        self.timeout_s = timeout_s
        self.cache_max = cache_max
        self._client: Any = None
        self._lock = threading.Lock()
        self._challenges: dict[str, str] = {}  # challenge -> email
        self._cache: dict[str, tuple[Identity, float]] = {}  # sha256(token) -> (identity, good until)
        self._revoked: set[str] = set()  # sha256 of tokens revoked in this process
        self._made: list[tuple[str, str]] = []  # ("user", id) or ("key", key id) made here, for test clean-up

    def __repr__(self) -> str:  # never show keys
        return f"SupabaseLogin({self.url!r})"

    # ---- http ----

    def _http(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(base_url=self.url, transport=self._transport, timeout=self.timeout_s)
        return self._client

    def _call(self, method: str, path: str, *, key: str, bearer: str | None = None, **kw: Any) -> Any:
        import httpx

        headers = {"apikey": key, "Authorization": f"Bearer {bearer or key}", **kw.pop("headers", {})}
        try:
            r = self._http().request(method, path, headers=headers, **kw)
        except httpx.HTTPError as e:
            raise LoginUnavailable(f"supabase {method} {path}: {type(e).__name__}") from None
        if r.status_code >= 500 or r.status_code == 429:
            raise LoginUnavailable(f"supabase {method} {path}: HTTP {r.status_code}")
        return r

    @staticmethod
    def _json(r: Any) -> Any:
        try:
            return r.json()
        except ValueError:
            raise LoginUnavailable(f"supabase answered HTTP {r.status_code} with a body that is not JSON") from None

    # ---- people: email link ----

    def start_email_link(self, email: str) -> str:
        if not isinstance(email, str) or not _EMAIL_RE.match(email.strip()):
            raise ValueError(f"not an email address: {email!r}")
        email = email.strip().lower()
        if self._send_mail:
            r = self._call("POST", "/auth/v1/otp", key=self._anon, json={"email": email, "create_user": True})
            if r.status_code >= 400:
                raise AuthError(f"supabase refused to send a sign-in link (HTTP {r.status_code})")
        else:
            r = self._call("POST", "/auth/v1/admin/generate_link", key=self._service,
                           json={"type": "magiclink", "email": email})
            if r.status_code >= 400:
                raise AuthError(f"supabase refused to make a sign-in link (HTTP {r.status_code})")
            body = self._json(r)
            props = body.get("properties", body) if isinstance(body, dict) else {}
            code = props.get("email_otp") if isinstance(props, dict) else None
            if not isinstance(code, str) or not code:
                raise LoginUnavailable("supabase made a link with no code")
            self._outbox[email] = code
        challenge = secrets.token_urlsafe(16)
        with self._lock:
            self._challenges[challenge] = email
        return challenge

    def complete_email_link(self, challenge: str, code: str) -> LoginSession:
        with self._lock:
            email = self._challenges.pop(challenge, None) if isinstance(challenge, str) else None  # one try
        if email is None or not isinstance(code, str) or not code.strip():
            raise AuthError("unknown, used or wrong sign-in link")
        code = code.strip()
        if code.startswith(("http://", "https://")):
            q = parse_qs(urlsplit(code).query)
            token_hash = (q.get("token_hash") or q.get("token") or [""])[0]
            if not token_hash:
                raise AuthError("unknown, used or wrong sign-in link")
            body = {"type": "email", "token_hash": token_hash}
        else:
            body = {"type": "email", "email": email, "token": code}
        r = self._call("POST", "/auth/v1/verify", key=self._anon, json=body)
        if r.status_code >= 400:
            raise AuthError("unknown, used or wrong sign-in link")
        data = self._json(r)
        token, user = data.get("access_token"), data.get("user") or {}
        if not isinstance(token, str) or not token or not user.get("id"):
            raise LoginUnavailable("supabase verify answered with no session")
        ident = self._person(user)
        self._made.append(("user", str(user["id"])))
        if ident.email != email:
            raise AuthError("the sign-in link was for another address")
        exp = data.get("expires_at") or _jwt_exp(token) or (self.clock() + float(data.get("expires_in") or 3600))
        self._remember(token, ident, float(exp))
        return LoginSession(token=token, identity=ident, expires_at_ns=int(float(exp) * 1e9))

    @staticmethod
    def _person(user: dict) -> Identity:
        """A person; the email only when Supabase has it confirmed."""
        email = user.get("email")
        confirmed = bool(user.get("email_confirmed_at"))
        return Identity(subject=f"supabase:{user['id']}", kind="person",
                        email=email.lower() if confirmed and isinstance(email, str) and email else None)

    # ---- agents: our own keys ----

    def issue_agent_key(self, subject: str) -> str:
        if not isinstance(subject, str) or not subject or len(subject) > 200:
            raise ValueError("an agent key needs a subject of 1 to 200 characters")
        key_id, secret = secrets.token_hex(8), secrets.token_urlsafe(32)
        r = self._call("POST", f"/rest/v1/{KEYS_TABLE}", key=self._service, headers={"Prefer": "return=minimal"},
                       json={"key_id": key_id, "subject": subject, "secret_sha256": _sha(secret)})
        if r.status_code >= 400:
            raise LoginUnavailable(f"could not store the agent key (HTTP {r.status_code})")
        self._made.append(("key", key_id))
        return f"{AGENT_KEY_PREFIX}{key_id}_{secret}"

    def _verify_agent_key(self, token: str) -> tuple[Identity, float]:
        m = _KEY_RE.match(token)
        if not m:
            raise AuthError("unknown or revoked token")
        key_id, secret = m.groups()
        r = self._call("GET", f"/rest/v1/{KEYS_TABLE}", key=self._service,
                       params={"key_id": f"eq.{key_id}", "select": "subject,secret_sha256,revoked_at"})
        if r.status_code >= 400:
            raise LoginUnavailable(f"could not read agent keys (HTTP {r.status_code})")
        rows = self._json(r)
        if not isinstance(rows, list) or len(rows) != 1:
            raise AuthError("unknown or revoked token")
        row = rows[0]
        if row.get("revoked_at") or not hmac.compare_digest(str(row.get("secret_sha256", "")), _sha(secret)):
            raise AuthError("unknown or revoked token")
        return Identity(subject=str(row["subject"]), kind="agent"), self.clock() + self.cache_s

    # ---- every token ----

    def verify(self, token: str) -> Identity:
        return self._verify(token, fresh=False)

    def verify_fresh(self, token: str) -> Identity:
        """``verify`` past the cache: Supabase is asked now. A refusal also drops the cached answer."""
        return self._verify(token, fresh=True)

    def _verify(self, token: str, fresh: bool) -> Identity:
        if not isinstance(token, str) or not token or len(token) > MAX_TOKEN_LEN:
            raise AuthError("unknown or revoked token")
        h = _sha(token)
        now = self.clock()
        with self._lock:
            if h in self._revoked:
                raise AuthError("unknown or revoked token")
            hit = None if fresh else self._cache.get(h)
            if fresh:
                self._cache.pop(h, None)
        if hit is not None and now < hit[1]:
            return hit[0]
        if token.startswith(AGENT_KEY_PREFIX):
            ident, until = self._verify_agent_key(token)
        else:
            r = self._call("GET", "/auth/v1/user", key=self._anon, bearer=token)
            if r.status_code >= 400:
                raise AuthError("unknown, expired or revoked token")
            user = self._json(r)
            if not isinstance(user, dict) or not user.get("id"):
                raise LoginUnavailable("supabase answered with no user")
            ident = self._person(user)
            exp = _jwt_exp(token)
            if exp is not None and now >= exp:
                raise AuthError("token expired")
            until = min(now + self.cache_s, exp if exp is not None else float("inf"))
        self._remember(token, ident, until)
        return ident

    def _remember(self, token: str, ident: Identity, until: float) -> None:
        h = _sha(token)
        with self._lock:
            if h in self._revoked:
                return
            if len(self._cache) >= self.cache_max:
                for k in [k for k, (_, u) in self._cache.items() if u <= self.clock()] or list(self._cache)[:1]:
                    self._cache.pop(k, None)
            self._cache[h] = (ident, min(until, self.clock() + self.cache_s))

    def revoke_subject(self, subject: str) -> None:
        """Revoke every agent key issued for ``subject`` (removing an agent member). Keys verified in another
        process stop within ``cache_s``; ``verify_fresh`` refuses them at once."""
        if not isinstance(subject, str) or not subject:
            raise ValueError("no subject")
        now = datetime.now(timezone.utc).isoformat()
        r = self._call("PATCH", f"/rest/v1/{KEYS_TABLE}", key=self._service, params={"subject": f"eq.{subject}"},
                       headers={"Prefer": "return=minimal"}, json={"revoked_at": now})
        if r.status_code >= 400:
            raise LoginUnavailable(f"could not revoke the agent keys (HTTP {r.status_code})")
        with self._lock:
            self._cache = {h: v for h, v in self._cache.items() if v[0].subject != subject}

    def revoke(self, token: str) -> None:
        if not isinstance(token, str) or not token:
            return
        h = _sha(token)
        with self._lock:
            self._revoked.add(h)
            self._cache.pop(h, None)
        m = _KEY_RE.match(token)
        if m:
            now = datetime.now(timezone.utc).isoformat()
            r = self._call("PATCH", f"/rest/v1/{KEYS_TABLE}", key=self._service, params={"key_id": f"eq.{m.group(1)}"},
                           headers={"Prefer": "return=minimal"}, json={"revoked_at": now})
            if r.status_code >= 400:
                raise LoginUnavailable(f"could not revoke the agent key (HTTP {r.status_code})")
        elif not token.startswith(AGENT_KEY_PREFIX):
            r = self._call("POST", "/auth/v1/logout", key=self._anon, bearer=token, params={"scope": "local"})
            if r.status_code >= 400 and r.status_code not in (401, 403, 404):
                raise LoginUnavailable(f"could not sign out (HTTP {r.status_code})")

    # ---- tests ----

    def inbox(self, email: str) -> str:
        """The code of the last link made for ``email`` with ``send_mail=False`` (conformance reads mail here)."""
        if self._send_mail:
            raise RuntimeError("links were mailed; read the code from the inbox")
        return self._outbox[email.strip().lower()]

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["SupabaseLogin"]:
        """The real project, with links made by the admin API so no mail is sent. Every user it signed in and
        every agent key it made is deleted when the block ends."""
        a = cls(send_mail=False)
        try:
            yield a
        finally:
            a.delete_made()
            if a._client is not None:
                a._client.close()

    def delete_made(self) -> None:
        """Tests only: delete the users this instance signed in and the agent keys it made."""
        for kind, ident in dict.fromkeys(self._made):
            if kind == "user":
                self._call("DELETE", f"/auth/v1/admin/users/{ident}", key=self._service)
            else:
                self._call("DELETE", f"/rest/v1/{KEYS_TABLE}", key=self._service, params={"key_id": f"eq.{ident}"})
        self._made.clear()
