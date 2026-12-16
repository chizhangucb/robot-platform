"""``rplat web``: the web app on this machine, over one plain local home, signed in with a code from the terminal.

The app is ``create_app``'s, unchanged, with two things around it:

- **The console login** (``rplat.adapters.login._console``): a sign-in code prints in the terminal that runs
  ``rplat web``; no email is sent. It exists only here: ``rplat serve``, ``RPLAT_LOGIN`` and ``rplat.yaml`` cannot
  turn it on (it is never registered).
- **Loopback only** (``LocalOnly``): the server binds a loopback address (``check_host`` refuses any other by name),
  and every request is refused unless it comes from a loopback peer and names this server's own loopback address in
  ``Host`` (so a page on another site that points its name at 127.0.0.1 is refused too). Proxy headers are never
  read, so nothing a request says moves where it came from.

**Who you are.** Whoever runs the command owns the home: its local owner (``rplat.api.local_owner``), the Admin of
``ws_000000000000000a``. An address's first console sign-in here has the local owner make a new member for it in
that workspace: Admin, Engineer and Operator, with the workspace's simulated stations (``simulated_stations``) on
the Admin and Operator roles. Nothing is granted in any other workspace. That grant (``grant_once``) happens at
most once per home and address, ever, and only to the member it creates:

- It is one change through the workspace's membership log (``rplat.api.membership_log``), whose commit is a
  compare-and-set on the workspace record in the store. Its checks and its writes land at one version or not at
  all, against every other change of membership from any process (an invite, a claim, a removal).
- It is refused when the address already has any member there (invited, claimed by any login, or this one), has
  ever been bound there (a ``member_bound`` event), was ever invited there (a ``member_added`` event naming it,
  so an invite removed before anyone claimed it counts), or was granted before (its ``console_first_sign_in``
  record, at an id derived from the address). So after a removal or a role change a later sign-in grants nothing.
- A refused grant still signs the person in, with whatever they already hold (often nothing there), and says why
  in the terminal and on the workspaces page. Any other failure refuses the sign-in.
- A station whose snapshot changed while the grant ran (its row version moved between the read and the commit)
  is taken off the new roles again before the sign-in finishes, so the grant never leaves a role on a station
  that was not simulated when it committed.

Refused by name, before anything is served: a home that does not exist, or one that is not a plain local home
(``local_owner.plain_local_home``: no sync, its own sqlite store, a config that describes it). The grant gives Admin,
so it is never offered over a shared or hosted store.
"""
from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any, Callable

from rplat.station.snapshot import LOCAL_WORKSPACE_ID

DEFAULT_PORT = 8765
FIRST_SIGN_IN_ROLES = ("admin", "engineer", "operator")


class LocalWebRefused(ValueError):
    """``rplat web`` will not serve this; the message says why."""


def check_host(host: Any) -> str:
    """The loopback address to bind: ``host`` when it is a loopback IP literal, ``localhost`` as ``127.0.0.1``.
    Anything else (``0.0.0.0``, a LAN address, a name, blank) is refused by name."""
    h = host.strip() if isinstance(host, str) else ""
    if h.lower() == "localhost":
        return "127.0.0.1"
    try:
        ip = ipaddress.ip_address(h.strip("[]"))
    except ValueError:
        raise LocalWebRefused(f"--host {host!r} is not a loopback address: rplat web serves this machine only "
                              "(127.0.0.1, ::1 or localhost)") from None
    if not ip.is_loopback:
        raise LocalWebRefused(f"--host {host!r} is not a loopback address: rplat web serves this machine only "
                              "(127.0.0.1, ::1 or localhost); share a home through rplat serve and a real login")
    return str(ip)


def check_port(port: Any) -> int:
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise LocalWebRefused(f"--port must be 1 to 65535, got {port!r}")
    return port


def url_of(host: str, port: int) -> str:
    return f"http://{f'[{host}]' if ':' in host else host}:{port}"


def allowed_hosts(host: str, port: int) -> frozenset[str]:
    """The ``Host`` headers this server answers: its own loopback address and port, by number or as localhost. On
    port 80 a browser leaves the port out, so the bare names count too."""
    names = {f"[{host}]" if ":" in host else host, "localhost"}
    return frozenset({f"{n}:{port}" for n in names} | (names if port == 80 else set()))


def _loopback_peer(scope: dict) -> bool:
    client = scope.get("client")
    if not client:
        return False
    try:
        return ipaddress.ip_address(str(client[0])).is_loopback
    except ValueError:
        return False


class LocalOnly:
    """Pure ASGI middleware, outermost: http and websocket requests from a loopback peer naming one of ``hosts``
    pass; every other is refused (http 403 naming why, websocket closed 4403) before the app sees it."""

    def __init__(self, app: Any, hosts: frozenset[str]):
        self.app, self.hosts = app, frozenset(h.lower() for h in hosts)

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        kind = scope["type"]
        if kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        host = next((v.decode("latin-1") for k, v in scope.get("headers", ()) if k == b"host"), "").lower()
        why = ("not from this machine" if not _loopback_peer(scope)
               else f"Host {host!r} is not this server's own loopback address" if host not in self.hosts
               else None)
        if why is None:
            return await self.app(scope, receive, send)
        if kind == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 4403, "reason": "rplat web: local only"})
        from fastapi.responses import JSONResponse

        await JSONResponse({"detail": f"rplat web answers only this machine at its own address: {why}"},
                           status_code=403)(scope, receive, send)


def simulated_stations(meta: Any) -> tuple[str, ...]:
    """Ids of the local workspace's simulated stations: named as a station the web collect runs
    (``routes.sessions.SIM_STATIONS``), and whose current snapshot's every arm is bound to an adapter that states it
    is a fake (moves nothing real). No snapshot, no arm, or any arm on a real adapter: not simulated."""
    from rplat import slots
    from rplat.api.routes.sessions import SIM_STATIONS
    from rplat.schema import Station, StationSnapshot
    from rplat.slots.base import is_fake

    arm_slots = [slots.adapters("robot"), slots.adapters("teleop")]
    out = []
    for s in sorted(meta.find(Station), key=lambda s: s.id):
        if s.workspace_id != LOCAL_WORKSPACE_ID or s.name not in SIM_STATIONS or not s.current_snapshot_id:
            continue
        snap = meta.try_get(StationSnapshot, s.current_snapshot_id)
        arms = [d for d in snap.devices if d.kind == "arm"] if snap is not None else []
        bound = [[found[d.adapter] for found in arm_slots if d.adapter in found] for d in arms]
        if arms and all(b and all(is_fake(c) for c in b) for b in bound):
            out.append(s.id)
    return tuple(out)


GRANT_EVENT = "console_first_sign_in"  # meta event: the one grant an address ever gets from rplat web


class GrantRefused(PermissionError):
    """The first-sign-in grant does not apply; the message says why. ``quiet``: this login already holds the
    member that grant made, so there is nothing to tell."""

    def __init__(self, message: str, quiet: bool = False):
        super().__init__(message)
        self.quiet = quiet


def grant_record_id(email: str) -> str:
    from rplat.api.auth import _email_key
    from rplat.schema.ids import derived_id

    return derived_id("ev", GRANT_EVENT, LOCAL_WORKSPACE_ID, _email_key(email))


def _added_as(store: Any, event: Any) -> str | None:
    """The ``email:`` key a ``member_added`` event added, kept whatever became of the member since. An event
    written before the address was recorded on it: the display name of the member it names (``add_member``
    defaults that to the address). Events exist only for committed changes, so an add that lost its commit counts
    for nothing."""
    from rplat.api.auth import _email_key
    from rplat.schema import Member

    if isinstance(event.data.get("email"), str):
        return _email_key(event.data["email"])
    mid = event.data.get("member_id")
    m = store.try_get(Member, mid) if isinstance(mid, str) else None
    return _email_key(m.display_name) if m is not None and m.kind == "person" and m.display_name else None


def _station_versions(meta: Any) -> dict[str, int]:
    """The row version of every station in the local workspace. Snapshots are write-once, so a station's current
    snapshot changes only by an update of its row: the same version, the same current snapshot."""
    from rplat.schema import Station

    return {s.id: meta.get_versioned(Station, s.id)[1] for s in meta.find(Station)
            if s.workspace_id == LOCAL_WORKSPACE_ID}


def grant_once(access: Any, owner_token: str, email: str, meta: Any) -> tuple[str, tuple[str, ...]]:
    """Make the member ``console:<email>`` in the local workspace with Admin, Engineer and Operator, as the local
    owner (``owner_token``), and record that it was granted; the new member's id and the stations withdrawn again
    (below). One change through the workspace's membership log: the checks below are read at the version it
    commits at, and it commits only if no other change took that version (else it runs again on what that change
    left). ``GrantRefused`` when the address already has a member there, was ever bound or invited there, or was
    granted before.

    Stations are not part of that compare-and-set (a new snapshot is written outside the log), so their row
    versions are read before ``simulated_stations`` and again once the grant has committed. A station whose row
    moved in between may have stopped being simulated by the commit: it is taken off the new roles by a second
    change before this returns (so before the sign-in hands out a token), and comes back in the second value."""
    from rplat.api.auth import ADMIN, STATION_ROLES, _email_key
    from rplat.adapters.login._console import SUBJECT_PREFIX
    from rplat.schema import Event, Member, Role

    subject, key, gid = f"{SUBJECT_PREFIX}{email}", _email_key(email), grant_record_id(email)
    roles = FIRST_SIGN_IN_ROLES
    read: dict[str, Any] = {}  # the last run's station versions and stations: the run that committed

    def run(plan: Any, store: Any) -> Callable[[int], Any]:
        p = access._admin(owner_token, LOCAL_WORKSPACE_ID, "member:write")
        if ADMIN not in p.roles:
            raise GrantRefused("the local owner is not an Admin of the local workspace")
        done = store.try_get(Event, gid)
        if done is not None:
            mine = store.try_get(Member, done.data.get("member_id")) if isinstance(done.data.get("member_id"), str) else None
            raise GrantRefused(f"{email} got its first-sign-in roles once already; rplat web grants an address once, "
                               "ever, so an Admin's later changes (a removal, a role taken away) stay",
                               quiet=mine is not None and mine.login_subject == subject)
        same = access._person(store, {subject, key}, "person")
        if same:
            raise GrantRefused(f"{email} is already a member of the local workspace ({same[0].login_subject}): "
                               "invited or signed in another way, so rplat web grants it nothing; an Admin there "
                               "decides its roles")
        bound = [e for e in store.find(Event, type="member_bound")
                 if e.data.get("subject") == subject or _email_key(str(e.data.get("email") or "")) == key]
        if bound:
            raise GrantRefused(f"{email} was a member of the local workspace before (bound to "
                               f"{bound[0].data.get('subject')}), so rplat web grants it nothing; an Admin there "
                               "decides its roles")
        if any(_added_as(store, e) == key for e in store.find(Event, type="member_added")):
            raise GrantRefused(f"{email} was invited to the local workspace before (removed since), so rplat web "
                               "grants it nothing; an Admin there decides its roles")
        read["versions"] = _station_versions(meta)  # before the snapshots are read
        stations = read["stations"] = simulated_stations(meta)
        m = plan.create(Member(workspace_id=LOCAL_WORKSPACE_ID, kind="person", display_name=email,
                               login_subject=subject))
        for role in roles:
            plan.create(Role(workspace_id=LOCAL_WORKSPACE_ID, member_id=m.id, name=role,
                             station_ids=stations if role in STATION_ROLES else (), granted_by=p.member_id))
        plan.create(Event(id=gid, workspace_id=LOCAL_WORKSPACE_ID, type=GRANT_EVENT,
                          data={"member_id": m.id, "email": email, "subject": subject, "roles": list(roles),
                                "station_ids": list(stations), "by": p.member_id}))
        plan.event("member_bound", member_id=m.id, email=email, subject=subject)
        plan.event("member_added", by=p.member_id, member_id=m.id, roles=list(roles), station_ids=list(stations),
                   email=email, via="rplat web first sign-in")
        return lambda v: m.id

    try:
        mid = access._change(LOCAL_WORKSPACE_ID, GRANT_EVENT, run)
        now = _station_versions(meta)
        moved = tuple(s for s in read["stations"] if now.get(s) != read["versions"].get(s))
        if moved:
            _withdraw_stations(access, mid, moved)
        return mid, moved
    finally:
        access.invalidate()


def _withdraw_stations(access: Any, member_id: str, station_ids: tuple[str, ...]) -> None:
    """Take ``station_ids`` off every role of ``member_id`` in the local workspace, as one change of membership.
    Taking stations away grants nothing, so it needs no further check."""
    from rplat.schema import Role

    def run(plan: Any, store: Any) -> Callable[[int], Any]:
        for r in store.find(Role):
            if r.member_id == member_id and set(r.station_ids) & set(station_ids):
                cur, ver = store.get_versioned(Role, r.id)
                plan.set(cur, ver, station_ids=tuple(s for s in cur.station_ids if s not in station_ids))
        plan.event("console_grant_stations_withdrawn", member_id=member_id, station_ids=list(station_ids),
                   why="the station changed while rplat web granted it")
        return lambda v: None

    access._change(LOCAL_WORKSPACE_ID, "console_grant_stations_withdrawn", run)


def first_sign_in(access: Any, login: Any, owner_subject: str, meta: Any,
                  say: Callable[[str], None]) -> Callable[[Any], None]:
    """The console login's ``on_sign_in``: ``grant_once`` for the signed-in address. A refused grant signs the
    person in anyway and says why, in the terminal (``say``) and on the workspaces page (``login.notes``). Any other
    failure raises, which refuses the sign-in."""

    def grant(session: Any) -> None:
        email, subject = session.identity.email, session.identity.subject
        try:
            with login.owner_token(owner_subject) as tok:
                _, moved = grant_once(access, tok, email, meta)
        except GrantRefused as e:
            if not e.quiet:
                login.notes[subject] = f"rplat web granted this address no roles in the local workspace: {e}."
                say(f"no roles granted to {email} in the local workspace: {e}")
            return
        login.notes.pop(subject, None)
        say(f"{email} signed in for the first time: Admin, Engineer and Operator of the local workspace")
        if moved:
            login.notes[subject] = (f"Stations {', '.join(moved)} changed while rplat web granted them, so they were "
                                    "not given; an Admin of the local workspace can assign them.")
            say(f"stations {', '.join(moved)} changed during the grant to {email}, so they were not given")
    return grant


def build_app(home: Path | None = None, *, host: str = "127.0.0.1", port: int = DEFAULT_PORT,
              allow_fakes: bool = False, say: Callable[[str], None] = print) -> Any:
    """The app ``rplat web`` serves over ``home`` (None: the config's home). ``say`` prints a line in the terminal
    (sign-in codes). The config is ``Config.load()``'s, which must describe ``home`` (the caller sets
    ``RPLAT_HOME``); ``allow_fakes`` adds to it for this server only. ``LocalWebRefused`` names anything that stops
    it."""
    from rplat.adapters.login._console import ConsoleLogin
    from rplat.api import create_app
    from rplat.api.local_owner import LocalOwnerRefused, ensure_local_owner, plain_local_home
    from rplat.config import Config, ConfigError
    from rplat.data.index import Index
    from rplat.platform import Platform
    from rplat.schema import Member

    host, port = check_host(host), check_port(port)
    try:
        cfg = Config.load(create_home=False)
    except ConfigError as e:
        raise LocalWebRefused(f"the config cannot be read: {e}") from None
    home = Path(cfg.home if home is None else home).expanduser()
    if not home.is_dir():
        raise LocalWebRefused(f"no home at {home}: make one with rplat demo --home {home}, or name an existing one")
    if Path(cfg.home).expanduser().resolve() != home.resolve():
        raise LocalWebRefused(f"the config is for home {cfg.home}, not {home}: rplat web serves the home its config "
                              "describes (set RPLAT_HOME or --home, and no other home in rplat.yaml)")
    cfg.allow_fakes = bool(cfg.allow_fakes or allow_fakes)
    try:
        platform = Platform(cfg)
        plain_local_home(home / "index", platform.meta)
    except (LocalOwnerRefused, ConfigError) as e:
        raise LocalWebRefused(f"{home} is not a plain local home, so rplat web will not serve it: {e}") from None
    with Index(home / "index").locked():
        owner = platform.meta.get(Member, ensure_local_owner(platform.meta))
    login = ConsoleLogin(say=say)
    app = create_app(platform, login)
    login.on_sign_in = first_sign_in(app.state.access, login, owner.login_subject, platform.meta, say)
    app.add_middleware(LocalOnly, hosts=allowed_hosts(host, port))
    app.state.local_web = {"home": str(home), "url": f"{url_of(host, port)}/web", "host": host, "port": port}
    return app
