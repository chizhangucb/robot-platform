"""Who may do what: workspaces, members, roles, station assignment, agent keys (ADR 0004, 0005, 0012).

The login slot says who is calling (an ``Identity``). This module says what they may do in one workspace, and
it is the only place that does: routes and commands call the operations here, and every operation takes the
caller's token, never an identity or principal object, so nothing a caller builds can stand in for a login.

- A login is a member of a workspace when a live ``Member`` there names its login subject. A person added by
  email before they signed in is a ``Member`` naming ``email:<address>``; the first login whose provider vouches
  for that address (``Identity.email`` is set only for a confirmed address) claims it with a versioned write, and
  from then on it names that login's subject, so a reused or changed address inherits nothing. Each claim leaves
  a ``member_bound`` event with the address and subject, which is how adding the same address again finds the
  member it already is.
- The person is the unit, not the member record. A login can end up as several members of one workspace (a
  race between two adds, or two of its addresses added apart); it then holds the roles of all of them, and every
  change of access (roles, stations, removal) acts on all of them, found through the subject, the addresses and
  the ``member_bound`` events (``_person``). Authorization resolves the person with the same function.
- Changes never interleave. Every change of membership in a workspace (claim, add, grant, stations, remove,
  agent, start token) commits through that workspace's one version, the ``Workspace`` record's row version, by
  way of its membership log (``rplat.api.membership_log``): it reads at the version, plans its writes, and
  commits only if nothing else committed at that version first, else it starts again. Reads are taken at a
  settled version and checked to still be at it.
- A person's first sign-in makes their own empty workspace, with them as Admin and Engineer in it. They see
  nothing else until an Admin of another workspace adds them. Agents never get a workspace of their own.
- Roles add up: a member's permissions are the union over its ``Role`` records (ADR 0012). ``station_ids`` on an
  Operator or Admin role are the stations that member may start sessions on; Engineers start nothing.
- Only a person Admin changes who may do what (members, roles, stations, agent keys), themself included; every
  grant records who gave it. An agent never holds Admin and never changes any of it, whatever its roles.
- An agent is a member of kind ``agent`` whose key the login slot issues for subject ``agent:<member id>``. It has
  its roles' reach and nothing more, and it can never get a start token (ADR 0005: a person gives the start).
- Removing a member clears its ``login_subject`` (the record stays for lineage), takes out any other membership
  of the same person in that workspace, and revokes an agent's key. Events stay, so an address added by email
  is still on its ``member_added`` event after the member is removed, claimed or not.
- Not a member, or a workspace that does not exist: ``NotFound``, the same words either way. A member without
  the permission: ``Forbidden``.

Membership and logins are read through caches (membership ``cache_s``, default 5 s) so a request costs no store
read; every write made here clears them, and a read that started before a clear (or read a version older than one
this process wrote) never fills them. Another process sees a change within the cache window: an entry lives
``cache_s`` from when its read began (at most ``MAX_CACHE_S``; 0 turns the caches off) and a hit never extends it.
Every change of access, every agent key and every start token, and any check of an ``ALWAYS_FRESH`` permission,
reads both the login and the membership fresh.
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
#: deciding an episode's licence, and which exports it allows (ADR 0012, ADR 0016). A person's only: an agent member
#: is refused whatever its roles (``rplat.data.index.check_rights_decider``).
RIGHTS_DECIDE = "rights:decide"

#: what each role may do. A member holds the union of its roles' sets (ADR 0012).
ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    OPERATOR: frozenset({"workspace:read", "station:read", "session:start"}),
    ENGINEER: frozenset({"workspace:read", "station:read", "data:read", "member:read", "train:run", "compare:run",
                         "sim:run"}),
    ADMIN: frozenset({"workspace:read", "station:read", "member:read", "member:write", "station:assign",
                      "agent:write", "session:start", RIGHTS_DECIDE}),
}
PERMISSIONS: frozenset[str] = frozenset().union(*ROLE_PERMISSIONS.values())
#: changing who may do what. Never an agent's, whatever its roles.
ACCESS_WRITES = frozenset({"member:write", "station:assign", "agent:write"})
#: checked fresh and settled on every call, never from a cache: what can move an arm (a start), change who may do
#: what (members, roles, stations, agent keys) or decide a workspace's rights. ``authorize`` enforces it, so no route
#: or caller can opt out.
ALWAYS_FRESH = ACCESS_WRITES | {"session:start", RIGHTS_DECIDE}
#: the most a cached answer may lag a change made in another process (ADR 0012, "Cache staleness")
MAX_CACHE_S = 30.0
STATION_ROLES = frozenset({OPERATOR, ADMIN})  # roles whose station_ids mean "may start sessions there"
AGENT_ROLES = frozenset({OPERATOR, ENGINEER})  # an agent never holds Admin
HOME_ROLES = (ADMIN, ENGINEER)
START_TOKEN_LIFETIME_NS = 60 * 1_000_000_000
_TRIES = 16  # rounds a read or a change takes before it gives up (each round, another change landed)
log = logging.getLogger("rplat.api")


class NotFound(KeyError):
    """No such workspace, member or station, or the caller is not a member: the same answer for both."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "not found"


class WorkspaceNotFound(NotFound):
    """``Access.member_access``: the workspace has no record, so nobody is a member there."""


class Forbidden(PermissionError):
    """A member whose roles do not allow this. Not an ``AuthError``: the login itself was fine."""


def roles_with(permission: str) -> list[str]:
    """The roles that grant ``permission``, sorted (``ROLE_PERMISSIONS`` read now)."""
    return sorted(r for r, ps in ROLE_PERMISSIONS.items() if permission in ps)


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
    member_ids: tuple[str, ...] = ()  # every member this login is here; ``member_id`` is the oldest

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


def _once(values: Any) -> Any:
    """A caller's roles or stations, read once: a change may run several times, and an iterator runs out."""
    return values if isinstance(values, str) else tuple(values)


def _live(m: Any) -> bool:
    return m.login_subject is not None


def _grants(subject: str, kind: str, workspace_id: str, member_id: str, roles: Iterable[Any],
            ids: tuple[str, ...]) -> Principal:
    """The ``Principal`` that ``roles`` (``Role`` records) give: the union of their permissions, less
    ``ACCESS_WRITES`` for anything but a person. The one place permissions are worked out from roles."""
    roles = tuple(roles)
    names = tuple(sorted({r.name for r in roles}))
    perms = frozenset().union(*(ROLE_PERMISSIONS[n] for n in names))
    if kind != "person":
        perms -= ACCESS_WRITES  # whatever roles a record says, an agent never changes access
    starts = frozenset(s for r in roles if r.name in STATION_ROLES for s in r.station_ids)
    return Principal(subject=subject, kind=kind, workspace_id=workspace_id, member_id=member_id, roles=names,
                     permissions=perms, start_stations=starts, member_ids=ids)


def _require(p: Principal, permission: str) -> None:
    if not p.can(permission):
        if p.kind != "person" and permission in ACCESS_WRITES:
            raise Forbidden("an agent cannot change members, roles, stations or keys (ADR 0012)")
        raise Forbidden(f"{permission} needs one of the roles {roles_with(permission)}")


class Access:
    """Every access decision and every change to who may do what, over one meta store and one login slot.

    Every change of membership in a workspace commits through that workspace's membership log
    (``rplat.api.membership_log``): it reads at the workspace's version, plans its writes, and commits only if no
    other change took that version first; otherwise it starts again. Reads are taken at a settled version and
    checked to still be at it afterwards.
    """

    def __init__(self, meta: Any, login: Any, *, cache_s: float = 5.0, clock: Callable[[], float] = time.monotonic,
                 wall_ns: Callable[[], int] = time.time_ns):
        from rplat.api.membership_log import WorkspaceLog

        if not (isinstance(cache_s, (int, float)) and 0 <= cache_s <= MAX_CACHE_S):
            raise ValueError(f"cache_s must be 0 (no cache) to {MAX_CACHE_S:g} s, got {cache_s!r}")
        self.meta, self.login = meta, login
        self.cache_s, self.clock, self.wall_ns = cache_s, clock, wall_ns
        self.log = WorkspaceLog(meta)
        self._cache: dict[tuple[str, str | None], tuple[float, dict[str, tuple[Any, ...]]]] = {}
        self._gen = 0  # moves on every invalidate: a read that started before one never fills the cache
        self._floor: dict[str, int] = {}  # workspace -> the lowest version a cache entry may hold
        self._agents: dict[str, tuple[float, bool]] = {}  # agent subject -> (good until, live), cleared with _cache
        self._lock = threading.RLock()

    # ---- who is calling ----

    def identify(self, token: str, *, fresh: bool = False) -> Any:
        """The login slot's ``Identity`` for ``token``. ``AuthError`` when it is not a valid login. ``fresh`` asks
        the login service itself, past any cache the adapter keeps (``verify_fresh``), so a sign-out or a deleted
        account counts at once."""
        if self.login is None:
            raise AuthError("no login is configured")
        ident = (getattr(self.login, "verify_fresh", self.login.verify) if fresh else self.login.verify)(token)
        if ident.kind == "agent" and not self._agent_live(ident.subject, fresh):
            raise AuthError("unknown or revoked token")  # a key that outlived its member grants nothing
        return ident

    def _agent_live(self, subject: str, fresh: bool = False) -> bool:
        """Whether ``subject`` is a live agent member, read at a settled version of its workspace. An agent key is
        good only while its member is: a key the login service still accepts (issued while a removal ran, or a
        removal that died before revoking) reaches nothing. A member's id is its activation: once removed, nothing
        makes that member live again (a new agent is a new member), so the subject alone decides."""
        from rplat.schema import Member

        member_id = subject.removeprefix("agent:") if isinstance(subject, str) and subject.startswith("agent:") else ""
        now = self.clock()
        with self._lock:
            hit = None if fresh else self._agents.get(subject)
            gen = self._gen
        if hit is not None and now < hit[0]:
            return hit[1]
        m = self.meta.try_get(Member, member_id) if member_id else None
        live = False
        if m is not None and m.kind == "agent":
            try:
                live = self._settled_read(m.workspace_id,
                                          lambda: self.meta.get(Member, member_id).login_subject == subject)
            except KeyError:
                live = False  # no workspace record: nobody is a member there
        with self._lock:
            if self._gen == gen and self.cache_s > 0:  # nothing invalidated while this was read
                self._agents[subject] = (now + self.cache_s, live)
        return live

    @staticmethod
    def _keys(ident: Any) -> tuple[set[str], str | None]:
        email_key = _email_key(ident.email) if ident.kind == "person" and ident.email else None
        return {ident.subject} | ({email_key} if email_key else set()), email_key

    def _memberships(self, ident: Any, fresh: bool = False) -> dict[str, tuple[Any, ...]]:
        """workspace id -> (oldest member, every member id of this person there, their roles, version read at).

        The only read across workspaces: the workspaces where a live member names this login's subject or its
        confirmed address. In each, the person is resolved by ``_person``, the same function every change uses,
        so a login reaches whatever its person was given there. Claims email memberships its confirmed address
        is owed. Each workspace is read at one settled version; the result fills the cache only if nothing was
        invalidated meanwhile and no version read is older than one this ``Access`` already wrote past."""
        from rplat.schema import Member

        key = (ident.subject, ident.email if ident.kind == "person" else None)
        now = self.clock()
        if not fresh:
            with self._lock:
                hit = self._cache.get(key)
            if hit is not None and now < hit[0]:
                return hit[1]
        with self._lock:
            seen = {"gen": self._gen}  # moved on by this read's own claims, and only by them
        keys, email_key = self._keys(ident)
        self._settle_owed(keys)  # first: what it turns on is read as live below
        candidates = sorted({m.workspace_id for m in self.meta.find(Member)  # login_subject is not indexed
                             if m.kind == ident.kind and _live(m) and m.login_subject in keys})
        found: dict[str, tuple[Any, ...]] = {}
        for ws_id in candidates:
            got = self._read_person(ident, ws_id, keys, email_key, seen)
            if got is not None:
                found[ws_id] = got
        with self._lock:
            if self.cache_s > 0 and self._gen == seen["gen"] and all(got[3] >= self._floor.get(ws, 0) for ws, got in found.items()):
                self._cache[key] = (now + self.cache_s, found)
        return found

    def _settle_owed(self, keys: set[str]) -> None:
        """Settle every workspace whose committed, unapplied entry turns on a member for one of ``keys``.

        Discovery reads only live members, and a new member stays inert until its entry is applied. Without this,
        a change that commits and dies before applying leaves its new member unreachable by that member's own
        requests until someone already in the workspace calls. Settling is ``head``, as for any caller; the members
        are then read after it, so an inert record counts only if the settled state turned it on, and one left by
        a lost entry (never pointed at) stays inert. Workspaces where the caller is live already are settled when
        they are read, so only an entry naming these keys matters here."""
        from rplat.schema import Event, Workspace

        for ws in self.meta.find(Workspace):  # membership_entry is not indexed; set only between commit and apply
            if ws.membership_entry is None:
                continue
            entry = self.meta.try_get(Event, ws.membership_entry)
            if entry is not None and any(
                    w.get("kind") == "member" and (w.get("set") or w.get("record") or {}).get("login_subject") in keys
                    for w in entry.data.get("writes", ())):
                self.log.head(ws.id)

    def _settled_read(self, ws_id: str, read: Callable[[], Any]) -> Any:
        """``read()`` taken at one settled version of ``ws_id``: never a change committed and half applied."""
        for _ in range(_TRIES):
            v = self.log.head(ws_id)
            out = read()
            if self.log.settled(ws_id, v):
                return out
        raise RuntimeError(f"workspace {ws_id}: membership kept changing while it was read; try again")

    def _read_person(self, ident: Any, ws_id: str, keys: set[str], email_key: str | None,
                     seen: dict[str, int]) -> tuple[Any, ...] | None:
        """This login's person in one workspace, read at one settled version, after claiming what it is owed."""
        from rplat.api.membership_log import Plan
        from rplat.schema import Member
        from rplat.store.scope import scoped

        store = scoped(self.meta, ws_id)
        for _ in range(_TRIES):
            try:
                v = self.log.head(ws_id)
            except KeyError:
                return None  # members of a workspace that has no record: nobody is a member there
            same = self._person(store, keys, ident.kind)
            waiting = [m for m in same if email_key is not None and m.login_subject == email_key]
            if waiting:  # a claim: a change like any other, committed at v
                plan = Plan("claim")
                for m in waiting:
                    cur, ver = store.get_versioned(Member, m.id)
                    if cur.login_subject == email_key:
                        plan.set(cur, ver, login_subject=ident.subject)
                        plan.event("member_bound", member_id=m.id, email=ident.email, subject=ident.subject)
                if plan.writes and self.log.commit(ws_id, v, plan):
                    before, after = self._committed(ws_id, v)
                    seen["gen"] = after if before == seen["gen"] else -1
                continue  # read again, at the version after the claim
            roles = tuple(self._roles_of_all(store, same))
            if not self.log.settled(ws_id, v):
                continue  # something committed while this was read
            if not same:
                return None
            return same[0], tuple(m.id for m in same), roles, v
        raise RuntimeError(f"workspace {ws_id}: membership kept changing while it was read; try again")

    def _committed(self, ws_id: str, version: int) -> tuple[int, int]:
        """After this ``Access`` committed the change at ``version``: apply it, and keep older reads out of the
        cache. The cache generation before and after."""
        from rplat.api.membership_log import after

        self.log.head(ws_id)
        with self._lock:
            self._floor[ws_id] = max(self._floor.get(ws_id, 0), after(version))
            return self._gen, self.invalidate()

    def invalidate(self) -> int:
        with self._lock:
            self._cache.clear()
            self._agents.clear()
            self._gen += 1
            return self._gen

    def _principal(self, ident: Any, workspace_id: str, fresh: bool = False) -> Principal:
        got = self._memberships(ident, fresh).get(workspace_id) if isinstance(workspace_id, str) else None
        if got is None:
            raise NotFound(f"workspace {workspace_id} not found")
        member, ids, roles, _ = got
        return _grants(ident.subject, ident.kind, workspace_id, member.id, roles, ids)

    def authorize(self, token: str, workspace_id: str, permission: str, *, fresh: bool = False) -> Principal:
        """The caller's ``Principal`` in ``workspace_id`` if it holds ``permission``. ``AuthError`` for a bad login,
        ``NotFound`` when not a member, ``Forbidden`` when its roles do not allow it. This is the per-request check;
        ``fresh`` reads the login and the membership past every cache; it is always on for ``ALWAYS_FRESH``."""
        if permission not in PERMISSIONS:
            raise ValueError(f"unknown permission {permission!r}")
        fresh = fresh or permission in ALWAYS_FRESH
        p = self._principal(self.identify(token, fresh=fresh), workspace_id, fresh)
        _require(p, permission)
        return p

    # ---- what a named member may do (not the caller) ----

    def member_access(self, workspace_id: str, member_id: str) -> Principal:
        """What member ``member_id`` may do in ``workspace_id``: the ``Principal`` a login of that member gets from
        ``authorize``, with ``member_id`` as named. The roles are its whole person's (``_person``), and an agent never
        holds ``ACCESS_WRITES``. Read past every cache, at one settled version of the workspace's membership.

        For a check that records who acted when that member is not the caller holding a token here (a licence
        decision names its member); a caller's own request uses ``authorize``. ``WorkspaceNotFound`` when the
        workspace has no record, ``NotFound`` when ``member_id`` is not a live member of it (unknown, removed, blank,
        another workspace's)."""
        from rplat.store.scope import scoped

        try:
            store = scoped(self.meta, workspace_id)
        except ValueError:  # not a workspace id at all
            raise WorkspaceNotFound(f"workspace {workspace_id!r} not found") from None

        def read() -> tuple[Any, list[Any], list[Any]]:
            m = self._member(store, member_id)  # NotFound when missing, removed or not a string
            same = self._person_of(store, m)
            return m, same, self._roles_of_all(store, same)

        try:
            m, same, roles = self._settled_read(workspace_id, read)
        except NotFound:
            raise
        except KeyError:  # the log has no workspace record to read a version of
            raise WorkspaceNotFound(f"workspace {workspace_id} not found") from None
        return _grants(m.login_subject, m.kind, workspace_id, m.id, roles, tuple(x.id for x in same))

    def check_member(self, workspace_id: str, member_id: str, permission: str) -> Principal:
        """``member_access`` if that member holds ``permission``, else ``Forbidden`` with the words ``authorize``
        uses. ``ValueError`` for an unknown permission."""
        if permission not in PERMISSIONS:
            raise ValueError(f"unknown permission {permission!r}")
        p = self.member_access(workspace_id, member_id)
        _require(p, permission)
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
        # Not read at a settled version, and need not be: this only creates the home records that do not exist
        # yet (never changes one), decides no access, and nothing it reads is ever deleted. Access to the home
        # goes through ``_memberships`` like any workspace, which settles it.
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
                                 data={"member_id": mem_id, "email": ident.email, "subject": ident.subject}))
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

    def _person(self, store: Any, keys: Iterable[str], kind: str) -> list[Any]:
        """Every live member here that is the same person as ``keys`` (login subjects and ``email:`` keys), oldest
        first: members bound to those subjects, members waiting for those addresses, and, through the
        ``member_bound`` events, every address those subjects claimed here and every subject that claimed those
        addresses. Errs toward more: an address one login gave up and another claimed joins both, so taking access
        away takes it from both."""
        from rplat.schema import Event, Member

        keys = {k for k in keys if k}
        pairs = [(e.data["subject"], _email_key(e.data["email"])) for e in store.find(Event, type="member_bound")
                 if e.data.get("subject") and e.data.get("email")] if kind == "person" else []
        grew = True
        while grew:
            grew = False
            for subject, email in pairs:
                if (subject in keys) != (email in keys):
                    keys |= {subject, email}
                    grew = True
        same = [m for m in store.find(Member) if _live(m) and m.kind == kind and m.login_subject in keys]
        return sorted(same, key=lambda x: (x.created_at, x.id))

    def _person_of(self, store: Any, member: Any) -> list[Any]:
        return self._person(store, [member.login_subject], member.kind) or [member]

    def _find_person(self, store: Any, email: str) -> list[Any]:
        """The live members an address already is here (waiting under it, or a login that confirmed it here),
        oldest first; [] for a new address."""
        return self._person(store, [_email_key(email)], "person")

    def _roles_of_all(self, store: Any, members: Iterable[Any]) -> list[Any]:
        from rplat.schema import Role

        ids = {m.id for m in members}
        return sorted((r for r in store.find(Role) if r.member_id in ids), key=lambda r: (r.created_at, r.id))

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

    def _merge_role(self, store: Any, same: list[Any], role: str, stations: tuple[str, ...], granted_by: str,
                    plan: Any) -> None:
        """Plan adding ``role`` (and ``stations`` on it) to the person whose members are ``same`` (oldest first):
        onto the first such role any of them holds, else a new role on the oldest member."""
        from rplat.schema import Role

        for r in self._roles_of_all(store, same):
            if r.name == role:
                cur, ver = store.get_versioned(Role, r.id)
                merged = tuple(dict.fromkeys((*cur.station_ids, *stations)))
                if merged != cur.station_ids:
                    plan.set(cur, ver, station_ids=merged, granted_by=granted_by)
                return
        plan.create(Role(workspace_id=store.workspace_id, member_id=same[0].id, name=role, station_ids=stations,
                         granted_by=granted_by))

    def _describe(self, store: Any, m: Any, same: list[Any] | None = None) -> dict[str, Any]:
        """One member as an Admin sees it; with ``same``, the roles and stations of the whole person."""
        roles = self._roles_of_all(store, same or [m])
        stations: dict[str, list[str]] = {}
        for r in sorted(roles, key=lambda r: r.name):
            stations.setdefault(r.name, []).extend(s for s in r.station_ids if s not in stations.get(r.name, []))
        return {"member_id": m.id, "kind": m.kind, "display_name": m.display_name, "login_subject": m.login_subject,
                "roles": sorted({r.name for r in roles}), "stations": {k: v for k, v in stations.items() if v}}

    def _describe_person(self, store: Any, member_id: str) -> dict[str, Any]:
        """The answer to a change, read at a settled version (a later change may be committed meanwhile)."""
        from rplat.schema import Member

        def read() -> dict[str, Any]:
            m = store.get(Member, member_id)
            return self._describe(store, m, self._person_of(store, m) if _live(m) else [m])
        return self._settled_read(store.workspace_id, read)

    def _write(fn: Callable) -> Callable:  # noqa: N805 (decorator inside the class)
        @functools.wraps(fn)
        def wrapped(self: "Access", *a: Any, **kw: Any) -> Any:
            with self._lock:
                try:
                    return fn(self, *a, **kw)
                finally:
                    self.invalidate()
        return wrapped

    def _change(self, workspace_id: str, op: str, run: Callable[[Any, Any], Callable[[int], Any]]) -> Any:
        """Run one change of membership in ``workspace_id`` through its log. ``run(plan, store)`` does every read
        and check and plans the writes; it returns what to answer once they are applied. It runs at a settled
        version ``v`` and its plan commits only as the change at ``v``; if another change took ``v`` first, it
        runs again from the start on what that change left. A refusal (any exception) counts only if it was read
        at a settled version: otherwise it may have seen a change half applied, and it runs again.

        ``run`` may run several times and must do nothing outside the plan (its callers read their inputs once,
        see ``_once``). Anything outside the log, such as issuing or revoking an agent key at the login service,
        goes in the callback it returns, which runs only after its commit won."""
        from rplat.api.membership_log import Plan
        from rplat.store.scope import scoped

        if not isinstance(workspace_id, str):
            raise NotFound(f"workspace {workspace_id} not found")
        store = scoped(self.meta, workspace_id)
        for _ in range(_TRIES):
            try:
                v = self.log.head(workspace_id)
            except KeyError:
                raise NotFound(f"workspace {workspace_id} not found") from None
            plan = Plan(op)
            try:
                done = run(plan, store)
            except Exception:
                if self.log.settled(workspace_id, v):
                    raise
                continue
            if self.log.commit(workspace_id, v, plan):
                self._committed(workspace_id, v)
                return done(v)
        raise RuntimeError(f"workspace {workspace_id}: too many changes of membership at once; try again")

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
        return self._settled_read(workspace_id, lambda: [self._describe(store, m) for m in store.find(Member)
                                                          if _live(m)])

    @_write
    def add_member(self, token: str, workspace_id: str, *, email: str, roles: Iterable[str],
                   station_ids: Iterable[str] = (), display_name: str | None = None) -> dict[str, Any]:
        """Add a person by email (they may not have signed in yet) with ``roles``; the stations go on its Operator
        or Admin roles. Someone already here (waiting under that address, or a login that confirmed it here) keeps
        the member they are and gains the roles. All or nothing: everything is checked before anything is planned,
        and the plan commits as one change."""
        from rplat.schema import Member

        roles, station_ids = _once(roles), _once(station_ids)

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self._admin(token, workspace_id, "member:write")
            if not isinstance(email, str) or "@" not in email or len(email) > 320 or any(
                    c.isspace() for c in email.strip()):
                raise ValueError(f"not an email address: {email!r}")
            names = _check_roles(roles)
            stations = self._stations_in(store, station_ids)
            if stations and not set(names) & STATION_ROLES:
                raise ValueError(f"stations go on an {' or '.join(sorted(STATION_ROLES))} role; give one")
            grants = [(role, self._check_grant(store, "person", role, stations if role in STATION_ROLES else ()))
                      for role in names]
            same = self._find_person(store, email)
            if not same:
                same = [plan.create(Member(workspace_id=workspace_id, kind="person",
                                           display_name=display_name or email.strip().lower(),
                                           login_subject=_email_key(email)))]
            for role, st in grants:
                self._merge_role(store, same, role, st, p.member_id, plan)
            plan.event("member_added", by=p.member_id, member_id=same[0].id, roles=list(names),
                       station_ids=list(stations), email=email.strip().lower())
            return lambda v: self._describe_person(store, same[0].id)

        return self._change(workspace_id, "add_member", run)

    @_write
    def grant_role(self, token: str, workspace_id: str, member_id: str, role: str,
                   station_ids: Iterable[str] = ()) -> dict[str, Any]:
        """Give the person ``member_id`` is one more role (roles add up); with stations, they add to that role's
        stations. An Admin may grant to themself; the grant records who gave it."""
        station_ids = _once(station_ids)

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self._admin(token, workspace_id, "member:write")
            (name,) = _check_roles([role])
            member = self._member(store, member_id)
            stations = self._check_grant(store, member.kind, name, station_ids)
            self._merge_role(store, self._person_of(store, member), name, stations, p.member_id, plan)
            plan.event("role_granted", by=p.member_id, member_id=member.id, role=name, station_ids=list(stations))
            return lambda v: self._describe_person(store, member.id)

        return self._change(workspace_id, "grant_role", run)

    @_write
    def assign_stations(self, token: str, workspace_id: str, member_id: str, role: str,
                        station_ids: Iterable[str]) -> dict[str, Any]:
        """Set the stations the person ``member_id`` is may start sessions on through ``role`` (replaces the list),
        across every member that person is here: afterwards those are their stations, whichever member held what.
        An Admin may assign to themself (an owner runs their own stations); the role then records that Admin as
        granter."""
        from rplat.schema import Role

        station_ids = _once(station_ids)

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self._admin(token, workspace_id, "station:assign")
            (name,) = _check_roles([role])
            if name not in STATION_ROLES:
                raise ValueError(f"{name} starts nothing, so it takes no stations")
            member = self._member(store, member_id)
            stations = self._check_grant(store, member.kind, name, station_ids)
            same = self._person_of(store, member)
            held = [r for r in self._roles_of_all(store, same) if r.name == name]
            if not held:
                raise NotFound(f"member {member_id} holds no {name} role")
            for i, r in enumerate(held):  # the whole list on the oldest, none on the rest
                cur, ver = store.get_versioned(Role, r.id)
                plan.set(cur, ver, station_ids=stations if i == 0 else (), granted_by=p.member_id)
            plan.event("stations_assigned", by=p.member_id, member_id=member.id, role=name,
                       station_ids=list(stations), also=[m.id for m in same if m.id != member.id])
            return lambda v: self._describe_person(store, member.id)

        return self._change(workspace_id, "assign_stations", run)

    @_write
    def remove_member(self, token: str, workspace_id: str, member_id: str) -> dict[str, Any]:
        """Take out the person ``member_id`` is: every member that person is here (see ``_person``), so the login
        matches none of them, and revoke an agent's key. The records and roles stay for lineage. The last person
        who is an Admin cannot be removed (an agent alone may not run a workspace)."""
        from rplat.schema import Member

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self._admin(token, workspace_id, "member:write")
            member = self._member(store, member_id)
            same = self._person_of(store, member)
            ids = {m.id for m in same}
            if member.kind == "person" and ADMIN in {r.name for r in self._roles_of_all(store, same)}:
                others = [m for m in store.find(Member) if _live(m) and m.id not in ids and m.kind == "person"]
                if ADMIN not in {r.name for r in self._roles_of_all(store, others)}:
                    raise Forbidden("the last Admin of a workspace cannot be removed")
            revoke = getattr(self.login, "revoke_subject", None)
            if member.kind == "agent" and revoke is None:
                raise ValueError(f"login:{self.login.ADAPTER_NAME} cannot revoke agent keys; nothing was removed")
            for m in same:
                cur, ver = store.get_versioned(Member, m.id)
                plan.set(cur, ver, login_subject=None)
            plan.event("member_removed", by=p.member_id, member_id=member.id, also=sorted(ids - {member.id}))

            def done(v: int) -> dict[str, Any]:
                # only once the removal has won: a removal that loses its commit revokes nothing
                for m in same:
                    if m.kind == "agent":
                        try:
                            revoke(m.login_subject)
                        except Exception as e:
                            log.error("agent %s removed, but its key was not revoked: %s", m.id, e)
                            raise RuntimeError(f"agent {m.id} is removed (its key reaches nothing now), but the "
                                               f"key row was not revoked: {e}; revoke it at the login service")
                return {"member_id": member.id, "removed": True}
            return done

        return self._change(workspace_id, "remove_member", run)

    @_write
    def add_agent(self, token: str, workspace_id: str, *, display_name: str, roles: Iterable[str]) -> dict[str, Any]:
        """A new agent member with ``roles`` (Operator or Engineer, never Admin) and a key for it. The key is issued
        once the member is committed, returned once and never stored here."""
        from rplat.schema import Member

        roles = _once(roles)

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self._admin(token, workspace_id, "agent:write")
            names = _check_roles(roles, "agent")
            if not isinstance(display_name, str) or not display_name.strip():
                raise ValueError("an agent needs a display name")
            if not self.login.has("agent_keys"):
                raise ValueError(f"login:{self.login.ADAPTER_NAME} cannot issue agent keys")
            revoke = getattr(self.login, "revoke_subject", None)
            if revoke is None:  # a key that cannot be taken back is never issued
                raise ValueError(f"login:{self.login.ADAPTER_NAME} cannot revoke agent keys")
            member = Member(workspace_id=workspace_id, kind="agent", display_name=display_name.strip())
            member = plan.create(member.model_copy(update={"login_subject": agent_subject(member.id)}))
            for name in names:
                self._merge_role(store, [member], name, (), p.member_id, plan)
            plan.event("agent_added", by=p.member_id, member_id=member.id, roles=list(names))

            def done(v: int) -> dict[str, Any]:
                # A removal may commit between this commit and the key existing, and revoke before there is a key.
                # So issue, then read the member again at a settled version: still live means any later removal
                # revokes after the key exists; removed means this takes the key back itself. Either way a removed
                # agent holds no working key, and ``identify`` refuses one that slips through.
                subject = member.login_subject
                key = self.login.issue_agent_key(subject)
                if not self._agent_live(subject, fresh=True):
                    try:
                        revoke(subject)
                    except Exception as e:
                        log.error("agent %s removed while its key was issued, and the key was not revoked: %s",
                                  member.id, e)
                        raise RuntimeError(f"agent {member.id} was removed while its key was issued (the key reaches "
                                           f"nothing), but the key row was not revoked: {e}; revoke it at the "
                                           "login service") from e
                    raise NotFound(f"member {member.id} was removed while its key was issued; the key is revoked")
                return {**self._describe_person(store, member.id), "key": key}
            return done

        return self._change(workspace_id, "add_agent", run)

    # ---- the start (ADR 0005) ----

    @_write
    def issue_start_token(self, token: str, workspace_id: str, station_id: str, *, method: str,
                          session_id: str | None = None, lifetime_ns: int = START_TOKEN_LIFETIME_NS) -> Any:
        """A start token for ``station_id``, for the person whose login ``token`` is. Only a person (by login and
        by member record) holding an Operator or Admin role assigned to that station gets one. The token commits
        through the workspace's membership log like a change, so no change of membership interleaves with it; it
        reads the login and the membership fresh, never from a cache, and afterwards reads both again and refuses
        if either moved while it was issued. The caller is the station's own presence check (a button at the
        station): this decides who may, it does not prove where they stand."""
        from rplat.api.membership_log import after
        from rplat.safety.tokens import MAX_TOKEN_LIFETIME_NS
        from rplat.schema import StartToken

        if not 0 < lifetime_ns <= MAX_TOKEN_LIFETIME_NS:
            raise ValueError(f"a start token lives at most {MAX_TOKEN_LIFETIME_NS // 1_000_000_000} s")

        def run(plan: Any, store: Any) -> Callable[[int], Any]:
            p = self.authorize(token, workspace_id, "session:start", fresh=True)
            if p.kind != "person":
                raise Forbidden("only a person at the station can give the start (ADR 0005); an agent cannot")
            self._stations_in(store, [station_id])
            if station_id not in p.start_stations:
                raise Forbidden(f"member {p.member_id} is not assigned to station {station_id}")
            now = self.wall_ns()
            tok = plan.create(StartToken(workspace_id=workspace_id, station_id=station_id, member_id=p.member_id,
                                         session_id=session_id, method=method, issued_at_ns=now,
                                         expires_at_ns=now + lifetime_ns))
            plan.event("start_token_issued", station_id=station_id, by=p.member_id, token_id=tok.id, method=method)

            def done(v: int) -> Any:
                again = self.authorize(token, workspace_id, "session:start", fresh=True)
                if (not self.log.settled(workspace_id, after(v)) or again.member_ids != p.member_ids
                        or station_id not in again.start_stations):
                    raise Forbidden("access in this workspace changed while the start token was issued; "
                                    "the token was not given out, ask again")
                return store.get(StartToken, tok.id)
            return done

        return self._change(workspace_id, "start_token", run)

    del _write


# ---- FastAPI glue: every non-public route declares what it needs, and create_app refuses one that does not ----

PERMISSION_MARK = "__rplat_permission__"
#: the web app's sign-in: the same login token, kept in an HttpOnly, SameSite=Lax cookie (``rplat.api.routes.web_login``)
SESSION_COOKIE = "rplat_session"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def same_origin(conn: Any) -> bool:
    """Whether a browser says this request comes from a page of this same site: ``Origin`` names this scheme and
    host, or, with no ``Origin``, ``Sec-Fetch-Site`` says ``same-origin``. Neither header: False (fail closed)."""
    from urllib.parse import urlsplit

    host = conn.headers.get("host", "")
    origin = conn.headers.get("origin")
    if origin is not None:
        o = urlsplit(origin)
        return bool(host) and o.netloc == host and o.scheme == conn.url.scheme
    return conn.headers.get("sec-fetch-site") == "same-origin"


def bearer(conn: Any) -> str:
    """The caller's login token: ``Authorization: Bearer <token>``, else the web app's session cookie.

    The cookie counts only for http (never a websocket, which has no same-site guard), only when no
    ``Authorization`` header was sent at all, and, for any method that can change something, only from a page of
    this same site (``same_origin``), so another site cannot post a form with the browser's sign-in. Anything else
    is no token, which every check refuses as not signed in."""
    header = conn.headers.get("authorization")
    if header is not None:
        scheme, _, token = header.partition(" ")
        return token.strip() if scheme.lower() == "bearer" else ""
    if conn.scope.get("type") != "http":
        return ""
    token = (conn.cookies.get(SESSION_COOKIE) or "").strip()
    if not token:
        return ""
    if conn.scope.get("method", "GET").upper() not in SAFE_METHODS and not same_origin(conn):
        return ""
    return token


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
