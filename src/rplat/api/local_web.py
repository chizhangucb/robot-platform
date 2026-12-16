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
``ws_000000000000000a``. On a person's first sign-in here (they are not yet a live member of that workspace), the
local owner adds their address there through ``Access.add_member``, as any Admin would: Admin, Engineer and
Operator, with the workspace's simulated stations (``simulated_stations``) on the Admin and Operator roles. Nothing
is granted in any other workspace. A later sign-in grants nothing again, so an Admin's later changes stay.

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


def first_sign_in(access: Any, login: Any, owner_subject: str, meta: Any) -> Callable[[Any], None]:
    """The console login's ``on_sign_in``: a person who is not yet a live member of the local workspace is added
    there by the local owner (Admin, Engineer, Operator on its simulated stations). Raises on any failure, which
    refuses the sign-in.

    An address that another sign-in already claimed there (a member bound to another login subject, found the way
    ``Access.add_member`` finds a person) is refused by name: adding it would grant that other login, not this one."""
    import threading

    from rplat.api.auth import NotFound
    from rplat.store.scope import scoped

    once = threading.Lock()  # the check and the add are one step: two first sign-ins at once add one member

    def grant(session: Any) -> None:
        with once:
            try:
                access.authorize(session.token, LOCAL_WORKSPACE_ID, "workspace:read", fresh=True)
                return  # a member already: a first sign-in grants, a later one leaves their roles as they are
            except NotFound:
                pass
            email = session.identity.email
            other = access._find_person(scoped(meta, LOCAL_WORKSPACE_ID), email)  # the person add_member would grant
            if other:
                raise PermissionError(f"{email} is already a member of the local workspace through another sign-in "
                                      f"({other[0].login_subject}); rplat web will not grant that sign-in from here. "
                                      "Sign in with another address")
            with login.owner_token(owner_subject) as tok:
                access.add_member(tok, LOCAL_WORKSPACE_ID, email=email, roles=FIRST_SIGN_IN_ROLES,
                                  station_ids=simulated_stations(meta))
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
    login.on_sign_in = first_sign_in(app.state.access, login, owner.login_subject, platform.meta)
    app.add_middleware(LocalOnly, hosts=allowed_hosts(host, port))
    app.state.local_web = {"home": str(home), "url": f"{url_of(host, port)}/web", "host": host, "port": port}
    return app
