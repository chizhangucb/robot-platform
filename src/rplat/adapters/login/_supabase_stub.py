"""A local stand-in for the Supabase endpoints ``SupabaseLogin`` calls, for offline tests (no socket).

Plugged in as an httpx transport. It is the contract the adapter is tested against: paths, status codes and body
shapes follow Supabase Auth (GoTrue) and PostgREST as documented. Links are what GoTrue builds for
``{{ .ConfirmationURL }}``: ``<url>/auth/v1/verify?token=<hashed token>&type=magiclink&redirect_to=...``, and a user's
``email_confirmed_at`` is empty until a code or link from a mail is verified. Endpoints: ``/auth/v1/otp``, ``/verify``, ``/user``, ``/logout``, ``/admin/generate_link``,
``/admin/users/<id>`` and ``/rest/v1/rplat_agent_keys`` with ``eq.`` filters. Row level security is on for the
keys table with no policy, so only the service role key reads or writes it. ``down = True`` answers 503.
``GET /auth/v1/verify`` is the link clicked in a browser: it signs the person in and redirects to ``redirect_to`` with
the session in the fragment (``#access_token=...&type=magiclink``), or ``#error=...&error_description=...``.
``mail_limit`` is the free plan's cap on sign-in mails (2 an hour there): past it ``/otp`` answers 429
``over_email_send_rate_limit`` and sends nothing.
Private module: the registry does not scan it, and nothing outside tests uses it.
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import uuid
from typing import Any
from urllib.parse import urlencode

KEYS_TABLE = "rplat_agent_keys"


def _b64(d: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()


class SupabaseStub:
    def __init__(self, anon_key: str = "stub-anon", service_key: str = "stub-service", clock=time.time,
                 session_s: int = 3600):
        self.anon_key, self.service_key = anon_key, service_key
        self.clock, self.session_s = clock, session_s
        self.users: dict[str, dict] = {}  # id -> user
        self.codes: dict[str, tuple[str, str]] = {}  # email -> (code, token hash), the live link per address
        self.outbox: dict[str, str] = {}  # email -> code of the last mail sent
        self.links: dict[str, str] = {}  # email -> the link in the last mail sent
        self.sessions: dict[str, str] = {}  # access token -> user id
        self.keys: dict[str, dict] = {}  # key id -> row
        self.mails_sent = 0
        self.mail_limit: int | None = None  # None: no cap
        self.down = False
        self.calls: list[tuple[str, str]] = []

    def transport(self) -> Any:
        import httpx

        return httpx.MockTransport(self.handle)

    # ---- helpers ----

    def _user_by_email(self, email: str, create: bool) -> dict | None:
        for u in self.users.values():
            if u["email"] == email:
                return u
        if not create:
            return None
        u = {"id": str(uuid.uuid4()), "aud": "authenticated", "role": "authenticated", "email": email,
             "email_confirmed_at": None, "app_metadata": {"provider": "email"}, "user_metadata": {}}
        self.users[u["id"]] = u
        return u

    def _new_code(self, email: str) -> tuple[str, str]:
        code = f"{secrets.randbelow(10**6):06d}"
        token_hash = hashlib.sha256(f"{email}{code}".encode()).hexdigest()
        self.codes[email] = (code, token_hash)
        return code, token_hash

    def click(self, link: str) -> str:
        """Open a mailed link as a browser would: the address Supabase redirects to (fragment included)."""
        import httpx

        r = self.handle(httpx.Request("GET", link))
        return r.headers["location"]

    @staticmethod
    def action_link(token_hash: str) -> str:
        return f"https://stub.supabase.co/auth/v1/verify?token={token_hash}&type=magiclink&redirect_to=http://localhost"

    def _session(self, user: dict) -> dict:
        exp = int(self.clock()) + self.session_s
        token = ".".join([_b64({"alg": "HS256", "typ": "JWT"}),
                          _b64({"sub": user["id"], "email": user["email"], "exp": exp, "role": "authenticated"}),
                          secrets.token_urlsafe(32)])
        self.sessions[token] = user["id"]
        return {"access_token": token, "token_type": "bearer", "expires_in": self.session_s, "expires_at": exp,
                "refresh_token": secrets.token_urlsafe(12), "user": user}

    @staticmethod
    def _err(httpx: Any, status: int, code: str, msg: str) -> Any:
        return httpx.Response(status, json={"code": status, "error_code": code, "msg": msg})

    def _bearer(self, request: Any) -> str:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        return token if scheme.lower() == "bearer" else ""

    # ---- the endpoints ----

    def handle(self, request: Any) -> Any:
        import httpx

        path, method = request.url.path, request.method
        self.calls.append((method, path))
        if self.down:
            return httpx.Response(503, text="upstream unavailable")
        if path == "/auth/v1/verify" and method == "GET":  # the link clicked in a browser: no apikey
            q = request.url.params
            back = q.get("redirect_to") or "http://localhost"
            found = [e for e, (_, h) in self.codes.items() if h == q.get("token")]
            if not found:
                return httpx.Response(303, headers={"location": back + "#error=access_denied&error_code=otp_expired"
                                                    "&error_description=Email+link+is+invalid+or+has+expired"})
            del self.codes[found[0]]
            user = self._user_by_email(found[0], False)
            user["email_confirmed_at"] = user["email_confirmed_at"] or "2026-12-14T00:00:00Z"
            sess = self._session(user)
            frag = urlencode({"access_token": sess["access_token"], "expires_at": sess["expires_at"],
                              "expires_in": sess["expires_in"], "refresh_token": sess["refresh_token"],
                              "token_type": "bearer", "type": q.get("type") or "magiclink"})
            return httpx.Response(303, headers={"location": f"{back}#{frag}"})

        apikey = request.headers.get("apikey")
        if apikey not in (self.anon_key, self.service_key):
            return httpx.Response(401, json={"message": "Invalid API key"})
        service = apikey == self.service_key and self._bearer(request) == self.service_key
        body = json.loads(request.content) if request.content else {}

        if path == "/auth/v1/otp" and method == "POST":
            email = str(body.get("email", "")).lower()
            if "@" not in email:
                return self._err(httpx, 400, "validation_failed", "Unable to validate email address")
            if self.mail_limit is not None and self.mails_sent >= self.mail_limit:
                return self._err(httpx, 429, "over_email_send_rate_limit", "email rate limit exceeded")
            if self._user_by_email(email, bool(body.get("create_user"))) is None:
                return self._err(httpx, 422, "otp_disabled", "Signups not allowed for otp")
            code, token_hash = self._new_code(email)
            self.outbox[email] = code
            self.links[email] = self.action_link(token_hash)
            self.mails_sent += 1
            return httpx.Response(200, json={})

        if path == "/auth/v1/admin/generate_link" and method == "POST":
            if not service:
                return self._err(httpx, 403, "not_admin", "User not allowed")
            email = str(body.get("email", "")).lower()
            user = self._user_by_email(email, True)
            code, token_hash = self._new_code(email)
            return httpx.Response(200, json={**user, "action_link": self.action_link(token_hash),
                                             "email_otp": code, "hashed_token": token_hash,
                                             "verification_type": "magiclink", "redirect_to": "http://localhost"})

        if path == "/auth/v1/verify" and method == "POST":
            bad = self._err(httpx, 403, "otp_expired", "Token has expired or is invalid")
            if "token_hash" in body:
                found = [e for e, (_, h) in self.codes.items() if h == body["token_hash"]]
                if not found:
                    return bad
                email = found[0]
            else:
                email = str(body.get("email", "")).lower()
                live = self.codes.get(email)
                if live is None or live[0] != body.get("token"):
                    return bad
            del self.codes[email]
            user = self._user_by_email(email, False)
            user["email_confirmed_at"] = user["email_confirmed_at"] or "2026-12-14T00:00:00Z"
            return httpx.Response(200, json=self._session(user))

        if path == "/auth/v1/user" and method == "GET":
            token = self._bearer(request)
            uid = self.sessions.get(token)
            if uid is None or uid not in self.users:
                return self._err(httpx, 403, "bad_jwt", "invalid JWT: unable to parse or verify signature")
            claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
            if claims["exp"] <= self.clock():
                return self._err(httpx, 403, "bad_jwt", "invalid JWT: token is expired")
            return httpx.Response(200, json=self.users[uid])

        if path == "/auth/v1/logout" and method == "POST":
            self.sessions.pop(self._bearer(request), None)
            return httpx.Response(204)

        if path.startswith("/auth/v1/admin/users/") and method == "GET":
            if not service:
                return self._err(httpx, 403, "not_admin", "User not allowed")
            user = self.users.get(path.rsplit("/", 1)[1])
            return httpx.Response(200, json=user) if user else self._err(httpx, 404, "user_not_found", "User not found")

        if path.startswith("/auth/v1/admin/users/") and method == "DELETE":
            if not service:
                return self._err(httpx, 403, "not_admin", "User not allowed")
            uid = path.rsplit("/", 1)[1]
            if self.users.pop(uid, None) is None:
                return self._err(httpx, 404, "user_not_found", "User not found")
            self.sessions = {t: u for t, u in self.sessions.items() if u != uid}
            return httpx.Response(200, json={})

        if path == f"/rest/v1/{KEYS_TABLE}":
            return self._rest(httpx, request, method, body, service)

        return httpx.Response(404, json={"message": "not found"})

    def _rest(self, httpx: Any, request: Any, method: str, body: dict, service: bool) -> Any:
        q = request.url.params
        if method == "POST":
            if not service:
                return httpx.Response(401, json={"code": "42501", "message":
                                                 'new row violates row-level security policy for table "rplat_agent_keys"'})
            if body["key_id"] in self.keys:
                return httpx.Response(409, json={"code": "23505", "message": "duplicate key value"})
            self.keys[body["key_id"]] = {**body, "revoked_at": None, "created_at": time.time()}
            return httpx.Response(201)
        if method == "PATCH" and q.get("subject", "").startswith("eq."):
            subject = q["subject"][3:]
            for row in (self.keys.values() if service else ()):  # RLS with no policy: others change nothing
                if row["subject"] == subject:
                    row.update(body)
            return httpx.Response(204)
        key_id = q.get("key_id", "")
        if not key_id.startswith("eq."):
            return httpx.Response(400, json={"message": "filter needed"})
        key_id = key_id[3:]
        row = self.keys.get(key_id) if service else None  # RLS with no policy: others see no rows
        if method == "GET":
            cols = q.get("select", "*").split(",")
            return httpx.Response(200, json=[] if row is None else
                                  [{c: row.get(c) for c in cols} if cols != ["*"] else row])
        if method == "PATCH":
            if row is not None:
                row.update(body)
            return httpx.Response(204)
        if method == "DELETE":
            if row is not None:
                del self.keys[key_id]
            return httpx.Response(204)
        return httpx.Response(405)
