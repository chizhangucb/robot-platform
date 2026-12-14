"""Who may do what: workspaces, members, roles, station assignment, agent keys (ADR 0004, 0005, 0012).

The login slot says who is calling (an ``Identity``). This module says what they may do in one workspace, and
it is the only place that does: routes and commands call the operations here, and every operation takes the
caller's token, never an identity or principal object, so nothing a caller builds can stand in for a login.

- A login is a member of a workspace when a live ``Member`` there names its login subject. A person added by
  email before they signed in is a ``Member`` naming ``email:<address>``; the first login whose provider vouches
  for that address (``Identity.email`` is set only for a confirmed address) claims it, and from then on it names
  that login's subject, so a reused or changed address inherits nothing. Each claim leaves a ``member_bound``
  event with the address, which is how adding the same address again finds the member it already is.
- A person's first sign-in makes their own empty workspace, with them as Admin and Engineer in it. They see
  nothing else until an Admin of another workspace adds them. Agents never get a workspace of their own.
- Roles add up: a member's permissions are the union over its ``Role`` records (ADR 0012). ``station_ids`` on an
  Operator or Admin role are the stations that member may start sessions on; Engineers start nothing.
- Only a person Admin changes who may do what (members, roles, stations, agent keys), themself included; every
  grant records who gave it. An agent never holds Admin and never changes any of it, whatever its roles.
- An agent is a member of kind ``agent`` whose key the login slot issues for subject ``agent:<member id>``. It has
  its roles' reach and nothing more, and it can never get a start token (ADR 0005: a person gives the start).
- Removing a member clears its ``login_subject`` (the record stays for lineage), takes out any other membership
  of the same person in that workspace, and revokes an agent's key.
- Not a member, or a workspace that does not exist: ``NotFound``, the same words either way. A member without
  the permission: ``Forbidden``.

Membership and logins are read through caches (membership ``cache_s``, default 5 s) so a request costs no store
read; every write made here clears them. Another process sees a change within the cache window. Every change
of access and every start token reads both the login and the membership fresh.
"""
from __future__ import annotations

import functools
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from starlette.requests import HTTPConnection

from rplat.slots.base import AuthError

OPERATOR, ENGINEER, ADMIN = "operator", "engineer", "admin"
SELF = "self"  # signed in, no workspace needed (``/me``)

#: what each role may do. A member holds the union of its roles' sets (ADR 0012).
ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    OPERATOR: frozenset({"workspace:read", "station:read", "session:start"}),
    ENGINEER: frozenset({"workspace:read", "station:read", "data:read", "member:read", "train:run", "compare:run",
                         "sim:run"}),
    ADMIN: frozenset({"workspace:read", "station:read", "member:read", "member:write", "station:assign",
                      "agent:write", "session:start"}),
}
PERMISSIONS: frozenset[str] = frozenset().union(*ROLE_PERMISSIONS.values())
#: changing who may do what. Never an agent's, whatever its roles.
ACCESS_WRITES = frozenset({"member:write", "station:assign", "agent:write"})
STATION_ROLES = frozenset({OPERATOR, ADMIN})  # roles whose station_ids mean "may start sessions there"
AGENT_ROLES = frozenset({OPERATOR, ENGINEER})  # an agent never holds Admin
HOME_ROLES = (ADMIN, ENGINEER)
START_TOKEN_LIFETIME_NS = 60 * 1_000_000_000
log = logging.getLogger("rplat.api")


class NotFound(KeyError):
    """No such workspace, member or station, or the caller is not a member: the same answer for both."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "not found"


class Forbidden(PermissionError):
    """A member whose roles do not allow this. Not an ``AuthError``: the login itself was fine."""


@dataclass(frozen=True)
class Principal:
    """What one login may do in one workspace, as read at one moment. Informational: operations take tokens."""

    subject: str
    kind: str  # person or agent, as both the login slot and the member record say
    workspace_id: str
    member_id: str
    roles: tuple[str, ...]
    permissions: frozenset[str]
    start_stations: frozenset[str]

    def can(self, permission: str) -> bool:
        return permission in self.permissions

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "kind": self.kind, "workspace_id": self.workspace_id,
                "member_id": self.member_id, "roles": list(self.roles), "permissions": sorted(self.permissions),
                "start_stations": sorted(self.start_stations)}


EMAIL_PREFIX = "email:"


def _email_key(email: str) -> str:
    return f"{EMAIL_PREFIX}{email.strip().lower()}"


def agent_subject(member_id: str) -> str:
    return f"agent:{member_id}"


def _check_roles(roles: Iterable[str], kind: str = "person") -> tuple[str, ...]:
    if isinstance(roles, str):
        roles = [roles]
    out = tuple(dict.fromkeys(roles))
    if not out:
        raise ValueError("give at least one role")
    bad = [r for r in out if r not in ROLE_PERMISSIONS]
    if bad:
        raise ValueError(f"unknown role {bad[0]!r}; roles: {sorted(ROLE_PERMISSIONS)}")
    if kind == "agent" and not set(out) <= AGENT_ROLES:
        raise ValueError(f"an agent may hold only {' or '.join(sorted(AGENT_ROLES))}, never admin (ADR 0012)")
    return out


def _live(m: Any) -> bool:
    return m.login_subject is not None


class Access:
    """Every access decision and every change to who may do what, over one meta store and one login slot."""

    def __init__(self, meta: Any, login: Any, *, cache_s: float = 5.0, clock: Callable[[], float] = time.monotonic,
                 wall_ns: Callable[[], int] = time.time_ns):
        self.meta, self.login = meta, login
        self.cache_s, self.clock, self.wall_ns = cache_s, clock, wall_ns
        self._cache: dict[tuple[str, str | None], tuple[float, dict[str, tuple[Any, tuple[Any, ...]]]]] = {}
        self._lock = threading.RLock()

    # ---- who is calling ----

    def identify(self, token: str, *, fresh: bool = False) -> Any:
        """The login slot's ``Identity`` for ``token``. ``AuthError`` when it is not a valid login. ``fresh`` asks
        the login service itself, past any cache the adapter keeps (``verify_fresh``), so a sign-out or a deleted
        account counts at once."""
        if self.login is None:
            raise AuthError("no login is configured")
        if fresh:
            return getattr(self.login, "verify_fresh", self.login.verify)(token)
        return self.login.verify(token)

    def _memberships(self, ident: Any, fresh: bool = False) -> dict[str, tuple[Any, tuple[Any, ...]]]:
        """workspace id -> (member, its roles) for this login. The only read across workspaces. Claims email
        memberships this login's confirmed address is owed (see the module notes)."""
        from rplat.schema import Member, Role
        from rplat.store.scope import scoped

        key = (ident.subject, ident.email if ident.kind == "person" else None)
        now = self.clock()
        if not fresh:
            with self._lock:
                hit = self._cache.get(key)
            if hit is not None and now < hit[0]:
                return hit[1]
        email_key = _email_key(ident.email) if ident.kind == "person" and ident.email else None
        bound: dict[str, list[Any]] = {}
        pending: dict[str, list[Any]] = {}
        for m in self.meta.find(Member):  # login_subject is not an indexed column: one pass over all members
            if m.kind != ident.kind or not _live(m):
                continue  # a person's login never matches an agent member, nor the other way round
            if m.login_subject == ident.subject:
                bound.setdefault(m.workspace_id, []).append(m)
            elif email_key is not None and m.login_subject == email_key:
                pending.setdefault(m.workspace_id, []).append(m)
        if pending:
            with self._lock:
                for ws_id, waiting in pending.items():
                    bound[ws_id] = [self._claim(ws_id, bound.get(ws_id, []), waiting, ident)]
            self.invalidate()
        found: dict[str, tuple[Any, tuple[Any, ...]]] = {}
        for ws_id, ms in bound.items():
            m = min(ms, key=lambda x: (x.created_at, x.id))  # two bound in a race: the oldest; removal takes all
            roles = tuple(r for r in scoped(self.meta, ws_id).find(Role) if r.member_id in {x.id for x in ms})
            found[ws_id] = (m, roles)
        with self._lock:
            self._cache[key] = (now + self.cache_s, found)
        return found

    def _claim(self, ws_id: str, bound: list[Any], waiting: list[Any], ident: Any) -> Any:
        """Bind email memberships to the login that confirmed the address. With a member already bound here, the
        waiting roles move onto it and the email member is closed, so one person stays one member."""
        from rplat.schema import Event, Member, Role
        from rplat.store.scope import scoped

        store = scoped(self.meta, ws_id)
        keep = min(bound or waiting, key=lambda x: (x.created_at, x.id))
        for m in waiting:
            if m.id == keep.id:
                store.update(Member, m.id, login_subject=ident.subject)
                continue
            for r in store.find(Role, member_id=m.id):
                self._merge_role(store, keep, r.name, r.station_ids, r.granted_by)
            store.update(Member, m.id, login_subject=None)
        self.meta.put(Event(workspace_id=ws_id, type="member_bound",
                            data={"member_id": keep.id, "email": ident.email, "subject": ident.subject,
                                  "merged": [m.id for m in waiting if m.id != keep.id]}))
        return store.get(Member, keep.id)

    def invalidate(self) -> None:
        with self._lock:
            self._cache.clear()

    def _principal(self, ident: Any, workspace_id: str, fresh: bool = False) -> Principal:
        got = self._memberships(ident, fresh).get(workspace_id) if isinstance(workspace_id, str) else None
        if got is None:
            raise NotFound(f"workspace {workspace_id} not found")
        member, roles = got
        names = tuple(sorted({r.name for r in roles}))
        perms = frozenset().union(*(ROLE_PERMISSIONS[n] for n in names))
        if ident.kind != "person":
            perms -= ACCESS_WRITES  # whatever roles a record says, an agent never changes access
        starts = frozenset(s for r in roles if r.name in STATION_ROLES for s in r.station_ids)
        return Principal(subject=ident.subject, kind=ident.kind, workspace_id=workspace_id, member_id=member.id,
                         roles=names, permissions=perms, start_stations=starts)

    def authorize(self, token: str, workspace_id: str, permission: str, *, fresh: bool = False) -> Principal:
        """The caller's ``Principal`` in ``workspace_id`` if it holds ``permission``. ``AuthError`` for a bad login,
        ``NotFound`` when not a member, ``Forbidden`` when its roles do not allow it. This is the per-request check;
        ``fresh`` reads the login and the membership past every cache."""
        if permission not in PERMISSIONS:
            raise ValueError(f"unknown permission {permission!r}")
        p = self._principal(self.identify(token, fresh=fresh), workspace_id, fresh)
        if not p.can(permission):
            if p.kind != "person" and permission in ACCESS_WRITES:
                raise Forbidden("an agent cannot change members, roles, stations or keys (ADR 0012)")
            raise Forbidden(f"{permission} needs one of the roles "
                            f"{sorted(r for r, ps in ROLE_PERMISSIONS.items() if permission in ps)}")
        return p

    def me(self, token: str) -> dict[str, Any]:
        """Who the caller is and every workspace it is a member of. A person's first call makes their own."""
        ident = self.identify(token)
        home = self.ensure_home(token) if ident.kind == "person" else None
        spaces = []
        for ws_id in sorted(self._memberships(ident)):
            p = self._principal(ident, ws_id)
            spaces.append({"workspace_id": ws_id, "home": ws_id == home, "member_id": p.member_id,
                           "roles": list(p.roles), "start_stations": sorted(p.start_stations)})
        return {"subject": ident.subject, "kind": ident.kind, "email": ident.email, "workspaces": spaces}

    # ---- first sign-in ----

    def ensure_home(self, token: str) -> str | None:
        """A person's own workspace, made on their first sign-in; its id. None for an agent. Ids are derived from
        the login subject, so two processes making it at once make the same records."""
        from rplat.schema import Event, Member, Role, Workspace
        from rplat.schema.ids import derived_id

        ident = self.identify(token)
        if ident.kind != "person":
            return None
        ws_id = derived_id("ws", "home", ident.subject)
        mem_id = derived_id("mem", ws_id, ident.subject)
        if self.meta.try_get(Member, mem_id) is not None and len(self._home_roles(ws_id, mem_id)) == len(HOME_ROLES):
            return ws_id
        name = (ident.email or ident.subject).split("@")[0] or "home"
        self._put_once(Workspace(id=ws_id, workspace_id=ws_id, name=f"{name}'s workspace"))
        self._put_once(Member(id=mem_id, workspace_id=ws_id, kind="person", display_name=ident.email or name,
                              login_subject=ident.subject))
        for role in HOME_ROLES:
            self._put_once(Role(id=derived_id("role", mem_id, role), workspace_id=ws_id, member_id=mem_id,
                                name=role, granted_by=mem_id))
        if ident.email:
            self._put_once(Event(id=derived_id("ev", "home", ident.subject), workspace_id=ws_id, type="member_bound",
                                 data={"member_id": mem_id, "email": ident.email, "subject": ident.subject,
                                       "merged": []}))
        self.invalidate()
        return ws_id

    def _home_roles(self, ws_id: str, mem_id: str) -> list[Any]:
        from rplat.schema import Role
        from rplat.store.scope import scoped

        return scoped(self.meta, ws_id).find(Role, member_id=mem_id)

    def _put_once(self, record: Any) -> None:
        """Put ``record`` unless one with its id is stored already (another process may have just made it)."""
        if self.meta.try_get(type(record), record.id) is not None:
            return
        try:
            self.meta.put(record)
        except Exception:
            if self.meta.try_get(type(record), record.id) is None:
                raise

    # ---- members, roles, stations, agents (Admin) ----

    def _store(self, p: Principal) -> Any:
        from rplat.store.scope import scoped

        return scoped(self.meta, p.workspace_id)

    def _stations_in(self, store: Any, station_ids: Iterable[str]) -> tuple[str, ...]:
        from rplat.schema import Station

        if isinstance(station_ids, str):
            station_ids = [station_ids]
        out = tuple(dict.fromkeys(station_ids))
        for sid in out:
            if store.try_get(Station, sid) is None:
                raise NotFound(f"station {sid} not found")
        return out

    def _member(self, store: Any, member_id: str) -> Any:
        from rplat.schema import Member

        m = store.try_get(Member, member_id) if isinstance(member_id, str) else None
        if m is None or not _live(m):
            raise NotFound(f"member {member_id} not found")
        return m

    def _roles_of(self, store: Any, member_id: str) -> list[Any]:
        from rplat.schema import Role

        return store.find(Role, member_id=member_id)

    def _same_person(self, store: Any, member: Any) -> list[Any]:
        """Every live member in this workspace that is the same login as ``member``: the same subject, or an
        email membership waiting for an address that login has claimed here."""
        from rplat.schema import Event, Member

        emails = {_email_key(e.data["email"]) for e in store.find(Event, type="member_bound")
                  if e.data.get("member_id") == member.id and e.data.get("email")}
        if member.login_subject and member.login_subject.startswith(EMAIL_PREFIX):
            emails.add(member.login_subject)
        return [m for m in store.find(Member) if _live(m) and m.kind == member.kind
                and (m.id == member.id or m.login_subject == member.login_subject or m.login_subject in emails)]

    def _find_person(self, store: Any, email: str) -> Any | None:
        """The live member an address already is here: waiting under that address, or claimed by a login that
        confirmed it (its ``member_bound`` event)."""
        from rplat.schema import Event, Member

        key = _email_key(email)
        live = {m.id: m for m in store.find(Member) if _live(m) and m.kind == "person"}
        hits = [m for m in live.values() if m.login_subject == key]
        hits += [live[e.data["member_id"]] for e in store.find(Event, type="member_bound")
                 if e.data.get("email") and _email_key(e.data["email"]) == key and e.data.get("member_id") in live]
        return min(hits, key=lambda x: (x.created_at, x.id)) if hits else None

    def _check_grant(self, store: Any, member_kind: str, role: str, station_ids: Iterable[str]) -> tuple[str, ...]:
        """Refuse a grant before anything is written. Returns the stations, checked to be in this workspace."""
        _check_roles([role], member_kind)
        stations = self._stations_in(store, station_ids)
        if stations and role not in STATION_ROLES:
            raise ValueError(f"{role} starts nothing, so it takes no stations; assign stations to an "
                             f"{' or '.join(sorted(STATION_ROLES))} role")
        if stations and member_kind == "agent":
            raise ValueError("an agent cannot start sessions (ADR 0005), so it takes no stations")
        return stations

    def _merge_role(self, store: Any, member: Any, role: str, stations: tuple[str, ...], granted_by: str) -> Any:
        from rplat.schema import Role

        for r in self._roles_of(store, member.id):
            if r.name == role:
                merged = tuple(dict.fromkeys((*r.station_ids, *stations)))
                if merged == r.station_ids:
                    return r
                return store.update(Role, r.id, station_ids=merged, granted_by=granted_by)
        return store.put(Role(workspace_id=store.workspace_id, member_id=member.id, name=role,
                              station_ids=stations, granted_by=granted_by))

    def _describe(self, store: Any, m: Any) -> dict[str, Any]:
        roles = self._roles_of(store, m.id)
        return {"member_id": m.id, "kind": m.kind, "display_name": m.display_name, "login_subject": m.login_subject,
                "roles": sorted({r.name for r in roles}),
                "stations": {r.name: list(r.station_ids) for r in sorted(roles, key=lambda r: r.name) if r.station_ids}}

    def _write(fn: Callable) -> Callable:  # noqa: N805 (decorator inside the class)
        @functools.wraps(fn)
        def wrapped(self: "Access", *a: Any, **kw: Any) -> Any:
            with self._lock:
                try:
                    return fn(self, *a, **kw)
                finally:
                    self.invalidate()
        return wrapped

    def _admin(self, token: str, workspace_id: str, permission: str) -> Principal:
        """The caller for a change of access: a person holding ``permission``, checked fresh."""
        p = self.authorize(token, workspace_id, permission, fresh=True)
        if p.kind != "person":  # authorize already refuses; kept so the rule does not hang on one set operation
            raise Forbidden("an agent cannot change members, roles, stations or keys (ADR 0012)")
        return p

    def list_members(self, token: str, workspace_id: str) -> list[dict[str, Any]]:
        from rplat.schema import Member

        p = self.authorize(token, workspace_id, "member:read")
        store = self._store(p)
        return [self._describe(store, m) for m in store.find(Member) if _live(m)]

    @_write
    def add_member(self, token: str, workspace_id: str, *, email: str, roles: Iterable[str],
                   station_ids: Iterable[str] = (), display_name: str | None = None) -> dict[str, Any]:
        """Add a person by email (they may not have signed in yet) with ``roles``; the stations go on its Operator
        or Admin roles. Someone already here (waiting under that address, or a login that confirmed it here) keeps
        the member they are and gains the roles. All or nothing: everything is checked before anything is written."""
        from rplat.schema import Member

        p = self._admin(token, workspace_id, "member:write")
        if not isinstance(email, str) or "@" not in email or len(email) > 320 or any(c.isspace() for c in email.strip()):
            raise ValueError(f"not an email address: {email!r}")
        roles = _check_roles(roles)
        store = self._store(p)
        stations = self._stations_in(store, station_ids)
        if stations and not set(roles) & STATION_ROLES:
            raise ValueError(f"stations go on an {' or '.join(sorted(STATION_ROLES))} role; give one")
        plan = [(role, self._check_grant(store, "person", role, stations if role in STATION_ROLES else ()))
                for role in roles]
        member = self._find_person(store, email)
        if member is None:
            member = store.put(Member(workspace_id=workspace_id, kind="person",
                                      display_name=display_name or email.strip().lower(), login_subject=_email_key(email)))
        for role, st in plan:
            self._merge_role(store, member, role, st, p.member_id)
        self._event(p, "member_added", member_id=member.id, roles=list(roles), station_ids=list(stations))
        return self._describe(store, member)

    @_write
    def grant_role(self, token: str, workspace_id: str, member_id: str, role: str,
                   station_ids: Iterable[str] = ()) -> dict[str, Any]:
        """Give ``member_id`` one more role (roles add up); with stations, they add to that role's stations. An
        Admin may grant to themself; the grant records who gave it."""
        p = self._admin(token, workspace_id, "member:write")
        (role,) = _check_roles([role])
        store = self._store(p)
        member = self._member(store, member_id)
        stations = self._check_grant(store, member.kind, role, station_ids)
        self._merge_role(store, member, role, stations, p.member_id)
        self._event(p, "role_granted", member_id=member.id, role=role, station_ids=list(stations))
        return self._describe(store, member)

    @_write
    def assign_stations(self, token: str, workspace_id: str, member_id: str, role: str,
                        station_ids: Iterable[str]) -> dict[str, Any]:
        """Set the stations ``member_id`` may start sessions on through its ``role`` (replaces the list). An Admin
        may assign to themself (an owner runs their own stations); the role then records that Admin as granter."""
        from rplat.schema import Role

        p = self._admin(token, workspace_id, "station:assign")
        (role,) = _check_roles([role])
        if role not in STATION_ROLES:
            raise ValueError(f"{role} starts nothing, so it takes no stations")
        store = self._store(p)
        member = self._member(store, member_id)
        stations = self._check_grant(store, member.kind, role, station_ids)
        held = [r for r in self._roles_of(store, member.id) if r.name == role]
        if not held:
            raise NotFound(f"member {member_id} holds no {role} role")
        for r in held:
            store.update(Role, r.id, station_ids=stations, granted_by=p.member_id)
        self._event(p, "stations_assigned", member_id=member.id, role=role, station_ids=list(stations))
        return self._describe(store, member)

    @_write
    def remove_member(self, token: str, workspace_id: str, member_id: str) -> dict[str, Any]:
        """Take a member out, and every other membership of the same login here: the login no longer matches any
        of them, and an agent's key is revoked. The records and roles stay for lineage. The last person who is an
        Admin cannot be removed (an agent alone may not run a workspace)."""
        from rplat.schema import Member

        p = self._admin(token, workspace_id, "member:write")
        store = self._store(p)
        member = self._member(store, member_id)
        same = self._same_person(store, member)
        ids = {m.id for m in same}
        if member.kind == "person" and any(ADMIN in {r.name for r in self._roles_of(store, m.id)} for m in same):
            admins = [m for m in store.find(Member) if _live(m) and m.id not in ids and m.kind == "person"
                      and ADMIN in {r.name for r in self._roles_of(store, m.id)}]
            if not admins:
                raise Forbidden("the last Admin of a workspace cannot be removed")
        if member.kind == "agent":
            revoke = getattr(self.login, "revoke_subject", None)
            if revoke is None:
                raise ValueError(f"login:{self.login.ADAPTER_NAME} cannot revoke agent keys; nothing was removed")
            revoke(member.login_subject)
        for m in same:
            store.update(Member, m.id, login_subject=None)
        self._event(p, "member_removed", member_id=member.id, also=sorted(ids - {member.id}))
        return {"member_id": member.id, "removed": True}

    @_write
    def add_agent(self, token: str, workspace_id: str, *, display_name: str, roles: Iterable[str]) -> dict[str, Any]:
        """A new agent member with ``roles`` (Operator or Engineer, never Admin) and a key for it. The key is
        returned once and never stored here."""
        from rplat.schema import Member

        p = self._admin(token, workspace_id, "agent:write")
        roles = _check_roles(roles, "agent")
        if not isinstance(display_name, str) or not display_name.strip():
            raise ValueError("an agent needs a display name")
        if not self.login.has("agent_keys"):
            raise ValueError(f"login:{self.login.ADAPTER_NAME} cannot issue agent keys")
        store = self._store(p)
        member = Member(workspace_id=workspace_id, kind="agent", display_name=display_name.strip(),
                        login_subject=None)
        subject = agent_subject(member.id)
        key = self.login.issue_agent_key(subject)
        member = store.put(member.model_copy(update={"login_subject": subject}))
        for role in roles:
            self._merge_role(store, member, role, (), p.member_id)
        self._event(p, "agent_added", member_id=member.id, roles=list(roles))
        return {**self._describe(store, member), "key": key}

    # ---- the start (ADR 0005) ----

    @_write
    def issue_start_token(self, token: str, workspace_id: str, station_id: str, *, method: str,
                          session_id: str | None = None, lifetime_ns: int = START_TOKEN_LIFETIME_NS) -> Any:
        """A start token for ``station_id``, for the person whose login ``token`` is. Only a person (by login and
        by member record) holding an Operator or Admin role assigned to that station gets one. Reads the login and
        the membership fresh, never from a cache, so a sign-out or a deleted account gets nothing. The caller is
        the station's own presence check (a button at the station): this decides who may, it does not prove where
        they stand."""
        from rplat.safety.tokens import MAX_TOKEN_LIFETIME_NS
        from rplat.schema import StartToken

        p = self.authorize(token, workspace_id, "session:start", fresh=True)
        if p.kind != "person":
            raise Forbidden("only a person at the station can give the start (ADR 0005); an agent cannot")
        store = self._store(p)
        self._stations_in(store, [station_id])
        if station_id not in p.start_stations:
            raise Forbidden(f"member {p.member_id} is not assigned to station {station_id}")
        if not 0 < lifetime_ns <= MAX_TOKEN_LIFETIME_NS:
            raise ValueError(f"a start token lives at most {MAX_TOKEN_LIFETIME_NS // 1_000_000_000} s")
        now = self.wall_ns()
        tok = store.put(StartToken(workspace_id=workspace_id, station_id=station_id, member_id=p.member_id,
                                   session_id=session_id, method=method, issued_at_ns=now,
                                   expires_at_ns=now + lifetime_ns))
        self._event(p, "start_token_issued", station_id=station_id, token_id=tok.id, method=method)
        return tok

    def _event(self, p: Principal, type: str, station_id: str | None = None, **data: Any) -> None:
        from rplat.schema import Event

        self.meta.put(Event(workspace_id=p.workspace_id, station_id=station_id, type=type,
                            data={"by": p.member_id, **data}))

    del _write


# ---- FastAPI glue: every non-public route declares what it needs, and create_app refuses one that does not ----

PERMISSION_MARK = "__rplat_permission__"


def bearer(conn: Any) -> str:
    scheme, _, token = conn.headers.get("authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _refuse(conn: Any, status: int, detail: str) -> Exception:
    from fastapi import HTTPException, WebSocketException

    if conn.scope["type"] == "websocket":
        return WebSocketException(code=4000 + status, reason=detail)
    return HTTPException(status, detail, headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


def _access(conn: Any) -> Access:
    access = getattr(conn.app.state, "access", None)
    if access is None:
        raise _refuse(conn, 401, "login required")
    return access


def requires(permission: str) -> Callable[..., Principal]:
    """A route dependency: the caller's ``Principal`` in the path's ``{workspace_id}``, if it holds ``permission``.
    401 for no login, 404 when not a member (the same as no such workspace), 403 when its roles do not allow it.
    Websockets close with 4401, 4404 or 4403."""
    if permission not in PERMISSIONS:
        raise ValueError(f"unknown permission {permission!r}; known: {sorted(PERMISSIONS)}")

    def dependency(conn: HTTPConnection, workspace_id: str) -> Principal:
        access = _access(conn)
        try:
            p = access.authorize(bearer(conn), workspace_id, permission)
        except AuthError:
            raise _refuse(conn, 401, "login required") from None
        except NotFound as e:
            raise _refuse(conn, 404, str(e)) from None
        except Forbidden as e:
            raise _refuse(conn, 403, str(e)) from None
        except Exception:
            log.exception("access check failed; refusing the caller")
            raise _refuse(conn, 401, "login required") from None
        conn.state.principal = p
        return p

    setattr(dependency, PERMISSION_MARK, permission)
    dependency.__name__ = f"requires_{permission.replace(':', '_')}"
    return dependency


def _signed_in(conn: Any) -> Any:
    try:
        return _access(conn).identify(bearer(conn))
    except AuthError:
        raise _refuse(conn, 401, "login required") from None
    except Exception:
        log.exception("login check failed; refusing the caller")
        raise _refuse(conn, 401, "login required") from None


def signed_in_dependency() -> Callable[..., Any]:
    def signed_in(conn: HTTPConnection) -> Any:
        return _signed_in(conn)

    setattr(signed_in, PERMISSION_MARK, SELF)
    return signed_in


#: for routes about the caller only (``/me``): a login, no workspace
signed_in = signed_in_dependency()


def _marks(dependencies: Iterable[Any]) -> list[str]:
    """Permissions declared by ``Depends(...)`` objects themselves (a router's or an include's dependencies)."""
    out = []
    for dep in dependencies or ():
        mark = getattr(getattr(dep, "dependency", None), PERMISSION_MARK, None)
        if mark is not None:
            out.append(mark)
    return out


def route_permissions(route: Any) -> list[str]:
    """Every permission a route's dependencies declare (``requires`` or ``signed_in``), at any depth."""
    out: list[str] = []
    stack = [getattr(route, "dependant", None)]
    while stack:
        d = stack.pop()
        if d is None:
            continue
        mark = getattr(d.call, PERMISSION_MARK, None) if d.call is not None else None
        if mark is not None:
            out.append(mark)
        stack.extend(d.dependencies)
    return out


def walk_routes(routes: Iterable[Any], prefix: str = "", inherited: tuple[str, ...] = ()
                ) -> list[tuple[str, Any, list[str]]]:
    """``(full path, route, permissions)`` for every route, routers included in routers flattened (FastAPI keeps
    an included router as one entry whose routes it reads when a request comes). Anything that is not a FastAPI
    route or router (a plain Starlette route, a mount) comes back with no permissions, so it is refused."""
    out: list[tuple[str, Any, list[str]]] = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            ctx = getattr(r, "include_context", None)
            out += walk_routes(inner.routes, prefix + getattr(ctx, "prefix", ""),
                               inherited + tuple(_marks(getattr(ctx, "dependencies", ()))))
            continue
        out.append((prefix + getattr(r, "path", "?"), r, [*inherited, *route_permissions(r)]))
    return out


def route_problems(walked: Iterable[tuple[str, Any, list[str]]]) -> list[str]:
    """Why each of these routes is not safely checked, or []. The rules:

    - every route declares a permission (``requires(...)`` or ``signed_in``);
    - a workspace permission sits on a path with ``{workspace_id}``;
    - ``signed_in`` alone (no workspace check) sits only on a path with no ids in it at all, so no record is
      reachable through a route that checks nothing but the login.
    """
    bad = []
    for path, _, perms in walked:
        if not perms:
            bad.append(f"{path}: declares no permission (use auth.requires(...) or auth.signed_in)")
        elif any(p != SELF for p in perms):
            if "{workspace_id}" not in path:
                bad.append(f"{path}: a workspace permission needs {{workspace_id}} in the path")
        elif "{" in path:
            bad.append(f"{path}: signed_in checks no workspace, so its path may hold no ids; use auth.requires(...)")
    return bad


def check_routes(routes: Iterable[Any]) -> None:
    """Refuse routes that ``route_problems`` finds. ``create_app`` runs this on every route it mounts."""
    bad = route_problems(walk_routes(routes))
    if bad:
        raise RuntimeError("routes without an access check: " + "; ".join(bad))


def _route_ids(routes: Iterable[Any]) -> tuple[int, ...]:
    out: list[int] = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        if inner is not None:
            out.append(id(r))
            out += _route_ids(inner.routes)
        else:
            out.append(id(r))
    return tuple(out)


class RouteGuard:
    """Checks the app's whole route table, as it is at each request, not only what ``create_app`` mounted: a route
    added later (on the app, on a discovered router, at startup) is checked before any request is served. A table
    that fails stops every request, health included, with 503, and logs why. Cheap when nothing changed: the
    table's route identities are compared first."""

    def __init__(self, public_ids: Iterable[int]):
        self.public_ids = frozenset(public_ids)
        self._seen: tuple[int, ...] | None = None
        self._problems: list[str] = []
        self._lock = threading.Lock()

    def problems(self, app: Any) -> list[str]:
        routes = app.routes
        ids = _route_ids(routes)
        if ids == self._seen:
            return self._problems
        with self._lock:
            walked = [w for w in walk_routes(routes) if id(w[1]) not in self.public_ids]
            self._problems = route_problems(walked)
            self._seen = ids
            if self._problems:
                log.error("refusing every request: routes without an access check: %s", "; ".join(self._problems))
            return self._problems
