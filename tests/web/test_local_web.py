"""``rplat web`` (CHI-1087): the web app on this machine over a demo home, signed in with a code printed in the
terminal. Loopback only; the console login exists only inside ``rplat web``; a first sign-in makes the person an
Admin, Engineer and Operator of the local workspace's simulated stations, and nothing anywhere else."""

from __future__ import annotations

import re
import shutil

import pytest
from web_kit import HTML, WS
from web_kit import ORIGIN as KIT_ORIGIN

PORT = 8765
ORIGIN = f"http://127.0.0.1:{PORT}"
POST = {**HTML, "origin": ORIGIN}
CODE_LINE = re.compile(r"^sign-in code for (\S+): ([0-9A-Z]{5}-[0-9A-Z]{5}) ")


class Local:
    """A served home: the app ``rplat web`` builds, and the lines it printed."""

    def __init__(self, app, lines, home):
        self.app, self.lines, self.home = app, lines, home

    @property
    def plat(self):
        return self.app.state.platform

    @property
    def login(self):
        return self.app.state.login

    def browser(self, peer: str = "127.0.0.1", base: str = ORIGIN):
        from fastapi.testclient import TestClient

        return TestClient(self.app, base_url=base, client=(peer, 50000))

    def code_for(self, email: str) -> str:
        found = [m.group(2) for m in map(CODE_LINE.match, self.lines) if m and m.group(1) == email.strip().lower()]
        assert found, self.lines
        return found[-1]

    def sign_in(self, c, email: str):
        r = c.post("/web/login", data={"email": email}, headers=POST)
        assert r.status_code == 200, r.text
        ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
        r = c.post(
            "/web/login/code",
            data={"challenge": ch, "code": self.code_for(email), "email": email},
            headers=POST,
            follow_redirects=False,
        )
        return r


def serve(home, monkeypatch, tmp_path, **kw) -> Local:
    from rplat.api.local_web import build_app

    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    cwd = tmp_path / "cwd"
    cwd.mkdir(exist_ok=True)
    monkeypatch.chdir(cwd)  # no rplat.yaml
    lines: list[str] = []
    app = build_app(home, port=PORT, say=lines.append, **kw)
    return Local(app, lines, home)


@pytest.fixture
def local(seeded_home, tmp_path, monkeypatch) -> Local:
    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    return serve(home, monkeypatch, tmp_path)


def _person_roles(plat, email):
    """workspace id -> (role names, {role: stations}) of the live members bound to ``console:<email>``."""
    from rplat.schema import Member, Role

    out: dict[str, tuple[set, dict]] = {}
    for m in plat.meta.find(Member):
        if m.login_subject != f"console:{email}":
            continue
        names, stations = out.setdefault(m.workspace_id, (set(), {}))
        for r in plat.meta.find(Role):
            if r.member_id == m.id:
                names.add(r.name)
                stations[r.name] = set(r.station_ids)
    return out


def _workspace(meta, name):
    from rplat.schema import Workspace, new_id

    wid = new_id("ws")
    return meta.put(Workspace(id=wid, workspace_id=wid, name=name))


# ---------------------------------------------------------------- the demo home, signed in with the printed code


def test_after_rplat_demo_a_sign_in_with_the_printed_code_shows_the_demo_round(local):
    from rplat.schema import Comparison, Round

    c = local.browser()
    assert c.get("/web", headers=HTML).status_code == 401  # signed out: the sign-in page
    r = local.sign_in(c, "chi@example.com")
    assert r.status_code == 303 and r.headers["location"] == "/web"
    rnd = next(x for x in local.plat.meta.find(Round) if x.workspace_id == WS)
    cmp_ = local.plat.meta.get(Comparison, rnd.comparison_id)
    for path, needle in {
        "/web": WS,
        f"/web/workspaces/{WS}/rounds": rnd.id[:10],
        f"/web/workspaces/{WS}/rounds/{rnd.id}": cmp_.id,
        f"/web/workspaces/{WS}/comparisons/{cmp_.id}": cmp_.plan_id[:9],
        f"/web/workspaces/{WS}/lineage/{cmp_.id}": cmp_.candidate_id,
    }.items():
        page = c.get(path, headers=HTML)
        assert page.status_code == 200 and needle in page.text, (path, page.text[:300])


def test_the_code_prints_one_line_per_sign_in_and_is_never_on_the_page(local):
    c = local.browser()
    r = c.post("/web/login", data={"email": " Chi@Example.com "}, headers=POST)
    assert r.status_code == 200
    (line,) = local.lines
    m = CODE_LINE.match(line)
    assert m and m.group(1) == "chi@example.com"
    assert m.group(2) not in r.text and m.group(2).replace("-", "") not in r.text
    c.post("/web/login", data={"email": "other@example.com"}, headers=POST)
    assert len(local.lines) == 2 and local.lines[1].startswith("sign-in code for other@example.com: ")


def test_the_code_works_typed_lower_case_or_without_its_dash(local):
    for i, shape in enumerate((str.lower, lambda s: s.replace("-", ""), lambda s: f"  {s} ")):
        c, email = local.browser(), f"p{i}@example.com"
        r = c.post("/web/login", data={"email": email}, headers=POST)
        ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
        r = c.post(
            "/web/login/code",
            data={"challenge": ch, "code": shape(local.code_for(email)), "email": email},
            headers=POST,
            follow_redirects=False,
        )
        assert r.status_code == 303, r.text


# ---------------------------------------------------------------- who you are: the first sign-in's grant


def test_a_first_sign_in_grants_admin_engineer_operator_on_the_sim_stations_in_the_local_workspace_only(local):
    from rplat.api.local_web import simulated_stations
    from rplat.schema import Member, Role

    other = _workspace(local.plat.meta, "someone else's")
    before_other = [r.id for r in local.plat.meta.find(Role) if r.workspace_id == other.id]
    sims = simulated_stations(local.plat.meta)
    assert len(sims) == 1
    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    got = _person_roles(local.plat, "chi@example.com")
    names, stations = got[WS]
    assert names == {"admin", "engineer", "operator"}
    assert stations == {"admin": set(sims), "engineer": set(), "operator": set(sims)}
    # elsewhere: only the person's own empty workspace, made by every first sign-in (ADR 0004), and nothing else
    assert set(got) - {WS} == {ws for ws in got if ws != WS and got[ws][0] == {"admin", "engineer"}}
    assert len(got) == 2 and other.id not in got
    assert [r.id for r in local.plat.meta.find(Role) if r.workspace_id == other.id] == before_other
    # granted by the local owner, the workspace's Admin
    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    me = next(
        m for m in local.plat.meta.find(Member) if m.workspace_id == WS and m.login_subject == "console:chi@example.com"
    )
    assert {r.granted_by for r in local.plat.meta.find(Role) if r.member_id == me.id} == {owner.id}


def test_the_owner_token_used_for_the_grant_is_gone_after_it(local, monkeypatch):
    import rplat.api.local_web as lw

    seen = []
    real = lw.grant_once

    def spy(access, token, *a, **kw):
        seen.append(token)
        return real(access, token, *a, **kw)

    monkeypatch.setattr(lw, "grant_once", spy)
    local.sign_in(local.browser(), "chi@example.com")
    (tok,) = seen
    from rplat.slots import AuthError

    with pytest.raises(AuthError):
        local.login.verify(tok)


def test_a_later_sign_in_grants_nothing_again(local):
    from rplat.schema import Event, Member

    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    me = next(
        m for m in local.plat.meta.find(Member) if m.workspace_id == WS and m.login_subject == "console:chi@example.com"
    )
    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    # an Admin takes the Operator stations away; signing in again does not give them back
    with local.login.owner_token(owner.login_subject) as tok:
        local.app.state.access.assign_stations(tok, WS, me.id, "operator", [])
    added = len([e for e in local.plat.meta.find(Event, type="member_added") if e.workspace_id == WS])
    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    assert _person_roles(local.plat, "chi@example.com")[WS][1]["operator"] == set()
    assert len([e for e in local.plat.meta.find(Event, type="member_added") if e.workspace_id == WS]) == added


def test_a_grant_that_fails_signs_nobody_in(local, monkeypatch):
    issued = []
    real_issue = local.login._issue

    def issue(ident, *a, **kw):
        s = real_issue(ident, *a, **kw)
        issued.append(s.token)
        return s

    def boom(*a, **kw):
        raise RuntimeError("store is down")

    monkeypatch.setattr(local.login, "_issue", issue)
    monkeypatch.setattr(local.app.state.access, "_change", boom)
    c = local.browser()
    r = local.sign_in(c, "chi@example.com")
    assert r.status_code == 401 and "set-cookie" not in r.headers and "store is down" in r.text
    assert c.get("/web", headers=HTML).status_code == 401
    from rplat.slots import AuthError

    assert issued
    for t in issued:  # the person's session and the owner's token: both revoked
        with pytest.raises(AuthError):
            local.login.verify(t)
    assert WS not in _person_roles(local.plat, "chi@example.com")


def test_an_address_another_sign_in_claimed_is_refused_not_granted_to_that_sign_in(local):
    """Found by the self-check's Grok pass: the address resolved to another login's member, which got Admin, while
    the console sign-in got nothing. Now the grant is refused, and the sign-in goes through with no roles and says
    why, on the page and in the terminal."""
    from rplat.schema import Member
    from rplat.slots import Identity

    access = local.app.state.access
    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    with local.login.owner_token(owner.login_subject) as tok:
        access.add_member(tok, WS, email="chi@example.com", roles=["engineer"])
    other = Identity(subject="user:chi@example.com", kind="person", email="chi@example.com")
    assert WS in access._memberships(other, fresh=True)  # another login claimed the address
    before = _roles_by_subject(local.plat, "user:chi@example.com")
    c = local.browser()
    r = local.sign_in(c, "chi@example.com")
    assert r.status_code == 303
    assert _roles_by_subject(local.plat, "user:chi@example.com") == before == {WS: {"engineer"}}
    assert WS not in _person_roles(local.plat, "chi@example.com")
    _says_no_roles(local, c, "chi@example.com", "already a member of the local workspace")


def _says_no_roles(local, c, email, why):
    """Signed in with no roles in the local workspace, and told why on the workspaces page and in the terminal."""
    home = c.get("/web", headers=HTML)
    assert home.status_code == 200 and WS not in home.text, home.text[:500]
    assert "rplat web granted this address no roles in the local workspace" in home.text and why in home.text
    said = [x for x in local.lines if x.startswith(f"no roles granted to {email} in the local workspace: ")]
    assert said and why in said[-1], local.lines


def _roles_by_subject(plat, subject):
    from rplat.schema import Member, Role

    out: dict[str, set] = {}
    for m in plat.meta.find(Member):
        if m.login_subject == subject:
            out.setdefault(m.workspace_id, set()).update(r.name for r in plat.meta.find(Role) if r.member_id == m.id)
    return out


def test_simulated_stations_need_the_sim_name_a_snapshot_and_fake_arms(local, monkeypatch):
    from rplat import slots
    from rplat.api.local_web import simulated_stations
    from rplat.schema import Station, StationSnapshot

    real_adapters = slots.adapters

    class RealArm:  # a registered robot adapter that does not state FAKE: it moves a real arm
        pass

    monkeypatch.setattr(
        slots, "adapters", lambda slot: {**real_adapters(slot), **({"real_arm": RealArm} if slot == "robot" else {})}
    )
    meta = local.plat.meta
    (sim6,) = simulated_stations(meta)
    snap = meta.get(StationSnapshot, meta.get(Station, sim6).current_snapshot_id)

    def station(ws, name, devices):
        s = meta.put(Station(workspace_id=ws, name=name))
        if devices is not None:
            sn = meta.put(StationSnapshot(workspace_id=ws, station_id=s.id, version=1, devices=devices))
            meta.update(Station, s.id, current_snapshot_id=sn.id)
        return s

    station(WS, "bench-1", snap.devices)  # not a station the web collect runs
    station(WS, "sim6", None)  # no snapshot: nothing says what it is
    station(_workspace(meta, "other").id, "sim6", snap.devices)  # another workspace
    station(
        WS, "sim6", tuple(d.model_copy(update={"adapter": "real_arm"}) if d.kind == "arm" else d for d in snap.devices)
    )  # a real arm
    station(
        WS,
        "sim6",
        tuple(d.model_copy(update={"adapter": "no_such_arm"}) if d.kind == "arm" else d for d in snap.devices),
    )  # an arm no adapter says anything about
    station(WS, "sim6", tuple(d for d in snap.devices if d.kind != "arm") or None)  # no arm at all
    assert any(d.kind == "arm" for d in snap.devices)
    assert simulated_stations(meta) == (sim6,)


# ---------------------------------------------------------------- loopback only


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "[::1]", "localhost", "127.0.0.2"])
def test_loopback_hosts_are_taken(host):
    from rplat.api.local_web import check_host

    assert check_host(host) in {"127.0.0.1", "::1", "127.0.0.2"}


@pytest.mark.parametrize(
    "host", ["0.0.0.0", "::", "192.168.1.20", "10.0.0.1", "example.com", "", " ", None, "127.0.0.1.nip.io"]
)
def test_a_non_loopback_host_is_refused_by_name(host):
    from rplat.api.local_web import LocalWebRefused, check_host

    with pytest.raises(LocalWebRefused, match="not a loopback address"):
        check_host(host)


def test_rplat_web_refuses_a_non_loopback_host_before_serving(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from rplat.cli import build_app

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path))
    r = CliRunner().invoke(build_app(), ["web", "--host", "0.0.0.0", "--home", str(tmp_path)])
    assert r.exit_code == 2 and "not a loopback address" in r.output and "0.0.0.0" in r.output


@pytest.mark.parametrize("peer", ["192.168.1.20", "10.1.2.3", "testclient", "8.8.8.8"])
def test_a_request_from_another_machine_is_refused_sign_in_included(local, peer):
    c = local.browser(peer=peer)
    for method, path, data in (
        ("get", "/web/login", None),
        ("post", "/web/login", {"email": "x@example.com"}),
        ("get", "/health", None),
        ("get", "/web", None),
    ):
        r = getattr(c, method)(path, headers=POST, **({"data": data} if data else {}))
        assert r.status_code == 403 and "not from this machine" in r.json()["detail"], (path, r.text)
    assert local.lines == []  # no code was ever made for it


@pytest.mark.parametrize("host", ["evil.example:8765", "127.0.0.1:9999", "127.0.0.1", "192.168.1.20:8765", ""])
def test_a_request_naming_another_host_is_refused(local, host):
    """A page on another site whose name points at 127.0.0.1 (DNS rebinding) sends its own name as Host."""
    c = local.browser()
    r = c.post(
        "/web/login", data={"email": "x@example.com"}, headers={**HTML, "host": host, "origin": f"http://{host}"}
    )
    assert r.status_code == 403 and "Host" in r.json()["detail"]
    assert local.lines == []


def test_on_port_80_a_browser_leaves_the_port_out_and_is_still_this_server(seeded_home, tmp_path, monkeypatch):
    """Found by the self-check's Grok pass: on port 80 a browser sends ``Host: 127.0.0.1``, which was refused."""
    from rplat.api.local_web import allowed_hosts, build_app

    assert allowed_hosts("127.0.0.1", 80) == {"127.0.0.1:80", "localhost:80", "127.0.0.1", "localhost"}
    assert allowed_hosts("127.0.0.1", 8765) == {"127.0.0.1:8765", "localhost:8765"}
    assert allowed_hosts("::1", 8765) == {"[::1]:8765", "localhost:8765"}
    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    lines: list[str] = []
    app = build_app(home, port=80, say=lines.append)
    from fastapi.testclient import TestClient

    c = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "origin": "http://127.0.0.1"})
    assert r.status_code == 200 and len(lines) == 1
    r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "host": "evil.example"})
    assert r.status_code == 403


def test_localhost_by_name_is_this_server_too(local):
    c = local.browser(base=f"http://localhost:{PORT}")
    r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "origin": f"http://localhost:{PORT}"})
    assert r.status_code == 200 and len(local.lines) == 1


def test_a_websocket_from_another_machine_is_closed():
    import asyncio

    from rplat.api.local_web import LocalOnly

    called, sent = [], []

    async def app(scope, receive, send):
        called.append(scope)

    async def receive():
        return {"type": "websocket.connect"}

    async def send(msg):
        sent.append(msg)

    mw = LocalOnly(app, frozenset({f"127.0.0.1:{PORT}"}))
    asyncio.run(
        mw({"type": "websocket", "client": ("10.0.0.5", 1), "headers": [(b"host", b"127.0.0.1:8765")]}, receive, send)
    )
    assert not called and sent == [{"type": "websocket.close", "code": 4403, "reason": "rplat web: local only"}]
    asyncio.run(
        mw({"type": "websocket", "client": ("127.0.0.1", 1), "headers": [(b"host", b"127.0.0.1:8765")]}, receive, send)
    )
    assert len(called) == 1
    asyncio.run(mw({"type": "websocket", "client": None, "headers": []}, receive, send))  # no peer: refused
    assert len(called) == 1


# ---------------------------------------------------------------- only inside rplat web


def test_the_console_login_is_not_a_login_adapter_anyone_can_name(monkeypatch):
    from rplat import slots
    from rplat.adapters.login._console import ConsoleLogin
    from rplat.api.app import build_login

    slots.discover(refresh=True)
    assert "console" not in slots.adapters("login")
    assert ConsoleLogin not in slots.adapters("login").values()
    for env in ({"RPLAT_LOGIN": "console"}, {"RPLAT_LOGIN": "console", "RPLAT_ALLOW_FAKE_LOGIN": "1"}):
        with pytest.raises(RuntimeError, match="no adapter 'console'"):
            build_login(env)


def test_rplat_serve_cannot_turn_it_on(tmp_path, monkeypatch):
    """``rplat serve`` builds ``create_app()``: its login comes from RPLAT_LOGIN only, which cannot name it."""
    from fastapi.testclient import TestClient

    from rplat.api import create_app
    from rplat.platform import Platform

    monkeypatch.setenv("RPLAT_LOGIN", "console")
    with pytest.raises(RuntimeError, match="no adapter 'console'"):
        create_app(Platform.ephemeral(tmp_path / "h"))
    monkeypatch.delenv("RPLAT_LOGIN")
    c = TestClient(create_app(Platform.ephemeral(tmp_path / "h")), base_url="http://testserver")
    r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "origin": "http://testserver"})
    assert r.status_code == 503  # no login at all: no sign-in, and no code printed anywhere


def test_rplat_yaml_cannot_name_a_login(tmp_path, monkeypatch):
    from rplat.config import Config, ConfigError

    (tmp_path / "rplat.yaml").write_text("login: {adapter: console}\n")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ConfigError, match="unknown keys"):
        Config.load(create_home=False)


def test_rplat_web_uses_its_own_login_whatever_rplat_login_says(local, seeded_home, tmp_path, monkeypatch):
    from rplat.adapters.login._console import ConsoleLogin

    monkeypatch.setenv("RPLAT_LOGIN", "fake")
    monkeypatch.setenv("RPLAT_ALLOW_FAKE_LOGIN", "1")
    home = tmp_path / "h2"
    shutil.copytree(seeded_home, home)
    other = serve(home, monkeypatch, tmp_path)
    assert type(other.login) is ConsoleLogin


# ---------------------------------------------------------------- which homes it serves


def test_a_home_that_does_not_exist_is_refused(tmp_path, monkeypatch):
    from rplat.api.local_web import LocalWebRefused

    with pytest.raises(LocalWebRefused, match="no home at"):
        serve(tmp_path / "nope", monkeypatch, tmp_path)
    assert not (tmp_path / "nope").exists()


def test_a_home_that_syncs_or_another_config_home_is_refused(local, tmp_path, monkeypatch):
    from rplat.api.local_web import LocalWebRefused, build_app

    (tmp_path / "cwd" / "rplat.yaml").write_text("sync: {adapter: local}\n")
    with pytest.raises(LocalWebRefused, match="not a plain local home"):
        build_app(local.home, port=PORT, say=print)
    (tmp_path / "cwd" / "rplat.yaml").write_text(f"home: {tmp_path / 'elsewhere'}\n")
    with pytest.raises(LocalWebRefused, match="the config is for home"):
        build_app(local.home, port=PORT, say=print)


def test_a_bad_port_is_refused(local):
    from rplat.api.local_web import LocalWebRefused, build_app

    for port in (0, -1, 70000, True, "8765"):
        with pytest.raises(LocalWebRefused, match="--port"):
            build_app(local.home, port=port, say=print)


def test_cli_and_server_agree_on_the_default_port():
    from rplat.api.local_web import DEFAULT_PORT
    from rplat.cli.web import DEFAULT_PORT as CLI_PORT

    assert CLI_PORT == DEFAULT_PORT == 8765


# ---------------------------------------------------------------- every A14 cookie and same-origin rule


def test_the_session_cookie_is_httponly_same_site_and_not_secure_only_over_http(local):
    r = local.sign_in(local.browser(), "chi@example.com")
    cookie = r.headers["set-cookie"]
    assert cookie.startswith("rplat_session=") and "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert "Secure" not in cookie  # plain http on loopback: a Secure cookie would never come back


def test_sign_in_posted_from_another_site_is_refused_and_prints_no_code(local):
    c = local.browser()
    for headers in (
        {"origin": "https://evil.example"},
        {},
        {"sec-fetch-site": "cross-site"},
        {"origin": f"https://127.0.0.1:{PORT}"},
        {"origin": f"http://localhost:{PORT}"},
    ):
        r = c.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, **headers})
        assert r.status_code == 403, headers
    assert local.lines == []


def test_the_cookie_does_not_count_on_a_post_from_another_site_nor_on_a_websocket(local):
    from rplat.api.local_web import simulated_stations

    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    (sid,) = simulated_stations(local.plat.meta)
    r = c.post(
        f"/web/workspaces/{WS}/stations/{sid}/sessions",
        data={"episodes": "1"},
        headers={**HTML, "origin": "https://evil.example"},
    )
    assert r.status_code == 401
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e, c.websocket_connect(f"ws://127.0.0.1:{PORT}/web") as ws:
        ws.receive_text()
    assert e.value.code == 4401


def test_a_code_takes_one_try_and_sign_out_revokes(local):
    c = local.browser()
    r = c.post("/web/login", data={"email": "chi@example.com"}, headers=POST)
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    code = local.code_for("chi@example.com")
    bad = c.post(
        "/web/login/code",
        data={"challenge": ch, "code": "ZZZZZ-ZZZZZ", "email": "chi@example.com"},
        headers=POST,
        follow_redirects=False,
    )
    assert bad.status_code == 401 and "set-cookie" not in bad.headers
    again = c.post(
        "/web/login/code",
        data={"challenge": ch, "code": code, "email": "chi@example.com"},
        headers=POST,
        follow_redirects=False,
    )
    assert again.status_code == 401  # the right code, but the challenge was used
    assert local.sign_in(c, "chi@example.com").status_code == 303
    token = c.cookies.get("rplat_session")
    assert local.login.verify(token).subject == "console:chi@example.com"
    r = c.post("/web/logout", headers=POST, follow_redirects=False)
    assert r.status_code == 303
    from rplat.slots import AuthError

    with pytest.raises(AuthError):
        local.login.verify(token)


# ---------------------------------------------------------------- web collect


def test_web_collect_runs_on_sim6_when_fakes_are_allowed_for_the_home(seeded_home, tmp_path, monkeypatch):
    from rplat.api.local_web import simulated_stations
    from rplat.schema import Session

    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    local = serve(home, monkeypatch, tmp_path, allow_fakes=True)
    assert local.plat.config.allow_fakes
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    (sid,) = simulated_stations(local.plat.meta)
    before = {s.id for s in local.plat.meta.find(Session)}
    r = c.post(
        f"/web/workspaces/{WS}/stations/{sid}/sessions",
        data={"episodes": "1", "teleop": "sim_leader"},
        headers=POST,
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    assert len({s.id for s in local.plat.meta.find(Session)} - before) == 1


def test_fakes_stay_off_unless_asked(local):
    assert local.plat.config.allow_fakes is False


# ---------------------------------------------------------------- the console login itself


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _console(clock=None, lines=None):
    from rplat.adapters.login._console import ConsoleLogin

    lines = [] if lines is None else lines
    return ConsoleLogin(say=lines.append, clock=clock or Clock()), lines


def _code(lines):
    return CODE_LINE.match(lines[-1]).group(2)


@pytest.mark.parametrize("bad", ["", "garbage", "x" * 500, None, 7])
def test_console_bad_tokens_are_refused(bad):
    from rplat.slots import AuthError

    login, _ = _console()
    with pytest.raises(AuthError):
        login.verify(bad)


@pytest.mark.parametrize(
    "email",
    [
        "",
        "nobody",
        "@example.com",
        "a@",
        "a@b@c",
        "a b@example.com",
        "a@example.com\x1b[2J",
        "a\n@example.com",
        "é@example.com",
        "x" * 320 + "@e.com",
        None,
        5,
    ],
)
def test_console_refuses_what_is_not_an_email_before_printing_anything(email):
    login, lines = _console()
    with pytest.raises(ValueError, match="not an email address"):
        login.start_email_link(email)
    assert lines == []


def test_console_code_works_once_and_for_ten_minutes_only():
    from rplat.adapters.login._console import CODE_S
    from rplat.slots import AuthError

    clock = Clock()
    login, lines = _console(clock)
    ch = login.start_email_link("a@example.com")
    s = login.complete_email_link(ch, _code(lines))
    ident = login.verify(s.token)
    assert (ident.subject, ident.kind, ident.email) == ("console:a@example.com", "person", "a@example.com")
    with pytest.raises(AuthError):
        login.complete_email_link(ch, _code(lines))  # used
    ch = login.start_email_link("a@example.com")
    clock.t += CODE_S
    with pytest.raises(AuthError, match="expired"):
        login.complete_email_link(ch, _code(lines))


def test_console_sessions_expire_and_revoke():
    from rplat.adapters.login._console import SESSION_S
    from rplat.slots import AuthError

    clock = Clock()
    login, lines = _console(clock)
    s = login.complete_email_link(login.start_email_link("a@example.com"), _code(lines))
    clock.t += SESSION_S
    with pytest.raises(AuthError, match="expired"):
        login.verify(s.token)
    s = login.complete_email_link(login.start_email_link("a@example.com"), _code(lines))
    login.revoke(s.token)
    with pytest.raises(AuthError):
        login.verify(s.token)


def test_console_keeps_a_bounded_number_of_waiting_codes():
    from rplat.adapters.login._console import MAX_PENDING
    from rplat.slots import AuthError

    login, lines = _console()
    first = login.start_email_link("a@example.com")
    first_code = _code(lines)
    for i in range(MAX_PENDING):
        login.start_email_link(f"p{i}@example.com")
    assert len(login._challenges) == MAX_PENDING
    with pytest.raises(AuthError):
        login.complete_email_link(first, first_code)  # the oldest went


def test_console_keeps_no_code_it_could_not_print():
    from rplat.adapters.login._console import ConsoleLogin

    def broken(line):
        raise BrokenPipeError("terminal gone")

    login = ConsoleLogin(say=broken)
    with pytest.raises(BrokenPipeError):
        login.start_email_link("a@example.com")
    assert login._challenges == {}


def test_console_owner_token_is_for_the_local_owner_only_and_gone_after_the_block():
    from rplat.slots import AuthError

    login, _ = _console()
    for bad in ("console:a@example.com", "user:x", "local:", "", None):
        with pytest.raises(ValueError):
            with login.owner_token(bad):
                pass
    with pytest.raises(RuntimeError):
        with login.owner_token("local:abc") as tok:
            assert login.verify(tok).subject == "local:abc"
            raise RuntimeError("boom")
    with pytest.raises(AuthError):
        login.verify(tok)


def test_console_a_sign_in_hook_that_fails_or_is_interrupted_leaves_nobody_signed_in():
    from rplat.slots import AuthError

    login, lines = _console()
    issued = []

    def hook(session):
        issued.append(session.token)
        raise issued_error.pop()

    issued_error = [KeyboardInterrupt(), RuntimeError("no")]
    login.on_sign_in = hook
    with pytest.raises(AuthError, match="nobody is signed in"):
        login.complete_email_link(login.start_email_link("a@example.com"), _code(lines))
    with pytest.raises(KeyboardInterrupt):
        login.complete_email_link(login.start_email_link("a@example.com"), _code(lines))
    assert len(issued) == 2 and login._tokens == {}


def _invite_and_claim_elsewhere(home, email):
    """Another process on the same home (a second server or an rplat command, with a login of its own): the local
    owner invites ``email`` as Engineer, and that login claims it."""
    import json
    import subprocess
    import sys

    child = """
import json, sys
from pathlib import Path
from rplat.adapters.login.fake import FakeLogin
from rplat.api.auth import Access
from rplat.config import Config
from rplat.platform import Platform
from rplat.schema import Member
from rplat.slots import Identity
home, email = Path(sys.argv[1]), sys.argv[2]
plat = Platform(Config(home=home))
login = FakeLogin()
access = Access(plat.meta, login, cache_s=0)
owner = next(m for m in plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
tok = login._issue(Identity(subject=owner.login_subject, kind="person")).token
access.add_member(tok, "ws_000000000000000a", email=email, roles=["engineer"])
got = access._memberships(Identity(subject="user:" + email, kind="person", email=email), fresh=True)
print(json.dumps({"claimed": "ws_000000000000000a" in got, "pid": __import__("os").getpid()}))
"""
    out = subprocess.run(
        [sys.executable, "-c", child, str(home), email],
        capture_output=True,
        text=True,
        timeout=120,
        env={k: v for k, v in __import__("os").environ.items() if k != "RPLAT_TOKEN"},
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_another_process_inviting_and_claiming_mid_grant_is_never_raised_to_admin(local, monkeypatch):
    """Coordinator round 1, probe_console_claim_race: the grant checked, then another process invited and claimed
    the address, then the grant's add found that other login's member and raised it to Admin, Engineer, Operator.
    Here the other process runs for real, at the worst moment: after the grant's checks, before its commit."""
    import os

    import rplat.api.local_web as lw

    real, ran = lw.simulated_stations, []

    def between(meta):  # the grant reads the stations after its checks and before it commits
        if not ran:
            ran.append(None)
            ran[0] = _invite_and_claim_elsewhere(local.home, "chi@example.com")
        return real(meta)

    monkeypatch.setattr(lw, "simulated_stations", between)
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    assert ran and ran[0]["claimed"] and ran[0]["pid"] != os.getpid()
    assert _roles_by_subject(local.plat, "user:chi@example.com") == {WS: {"engineer"}}
    assert WS not in _person_roles(local.plat, "chi@example.com")
    from rplat.schema import Event

    assert local.plat.meta.try_get(Event, lw.grant_record_id("chi@example.com")) is None
    _says_no_roles(local, c, "chi@example.com", "already a member of the local workspace")


def test_a_removed_member_signing_in_again_gets_nothing_back(local):
    """Coordinator round 1, probe_removed_console_member: an Admin removed the granted member, and signing in again
    granted Admin, Engineer and Operator back."""
    from rplat.schema import Member

    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    me = next(
        m for m in local.plat.meta.find(Member) if m.workspace_id == WS and m.login_subject == "console:chi@example.com"
    )
    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    with local.login.owner_token(owner.login_subject) as tok:
        local.app.state.access.remove_member(tok, WS, me.id)
    assert WS not in _person_roles(local.plat, "chi@example.com")
    c2 = local.browser()
    assert local.sign_in(c2, "chi@example.com").status_code == 303
    assert WS not in _person_roles(local.plat, "chi@example.com")
    _says_no_roles(local, c2, "chi@example.com", "got its first-sign-in roles once already")


def test_an_invited_address_is_not_auto_granted_it_keeps_what_it_was_invited_to(local):
    from rplat.schema import Member

    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    with local.login.owner_token(owner.login_subject) as tok:
        local.app.state.access.add_member(tok, WS, email="chi@example.com", roles=["engineer"])
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    assert _person_roles(local.plat, "chi@example.com")[WS][0] == {"engineer"}  # the invite, claimed as usual
    said = [x for x in local.lines if x.startswith("no roles granted to chi@example.com")]
    assert said and "already a member of the local workspace" in said[-1]


def test_the_grant_is_recorded_once_with_the_member_it_made(local):
    import rplat.api.local_web as lw
    from rplat.schema import Event, Member

    assert local.sign_in(local.browser(), "Chi@Example.com").status_code == 303
    rec = local.plat.meta.get(Event, lw.grant_record_id("chi@example.com"))
    me = local.plat.meta.get(Member, rec.data["member_id"])
    assert (me.workspace_id, me.login_subject, rec.type) == (WS, "console:chi@example.com", "console_first_sign_in")
    assert sorted(rec.data["roles"]) == ["admin", "engineer", "operator"]
    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    assert len([e for e in local.plat.meta.find(Event, type="console_first_sign_in")]) == 1
    assert not [x for x in local.lines if x.startswith("no roles granted")]  # its own member: nothing to say
    assert local.login.notes == {}


def test_two_first_sign_ins_at_once_add_one_member(local, monkeypatch):
    """The grant's checks and writes commit at one version of the workspace's log: a second first sign-in that
    lands in between makes the first one's commit lose, and its rerun finds the member the second made."""
    import rplat.api.local_web as lw
    from rplat.schema import Event, Member

    real, nested = lw.simulated_stations, []

    def between(meta):
        if not nested:  # inside the first grant, after its checks: a second sign-in runs its grant to the end
            nested.append(None)
            nested[0] = local.sign_in(local.browser(), "chi@example.com")
        return real(meta)

    monkeypatch.setattr(lw, "simulated_stations", between)
    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    assert nested[0].status_code == 303
    assert (
        len(
            [
                m
                for m in local.plat.meta.find(Member)
                if m.workspace_id == WS and m.login_subject == "console:chi@example.com"
            ]
        )
        == 1
    )
    assert len(local.plat.meta.find(Event, type="console_first_sign_in")) == 1
    assert _person_roles(local.plat, "chi@example.com")[WS][0] == {"admin", "engineer", "operator"}


# ---------------------------------------------------------------- round 2: an address ever invited is never granted


def _owner_does(local, fn):
    from rplat.schema import Member

    owner = next(m for m in local.plat.meta.find(Member) if (m.login_subject or "").startswith("local:"))
    with local.login.owner_token(owner.login_subject) as tok:
        return fn(local.app.state.access, tok)


def test_an_invite_removed_before_anyone_claimed_it_is_not_granted_on_a_console_sign_in(local):
    """Coordinator round 2, probe_grant_cases case 6: an Admin invited an address, changed its roles and removed it
    before anyone claimed it; a console sign-in for that address then got Admin, Engineer and Operator. Removing an
    unclaimed invite clears its only trace of the address but the ``member_added`` event, which now names it."""
    added = _owner_does(local, lambda a, t: a.add_member(t, WS, email=" Chi@Example.com ", roles=["operator"]))
    mid = added["member_id"]
    _owner_does(local, lambda a, t: a.grant_role(t, WS, mid, "engineer"))
    _owner_does(local, lambda a, t: a.assign_stations(t, WS, mid, "operator", []))
    _owner_does(local, lambda a, t: a.remove_member(t, WS, mid))
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    assert WS not in _person_roles(local.plat, "chi@example.com")
    _says_no_roles(local, c, "chi@example.com", "was invited to the local workspace before")


def test_an_invite_recorded_before_member_added_named_the_address_still_counts(local):
    """A home written before ``member_added`` carried the address: the invite's member, removed, still names it."""
    from rplat.schema import Event

    added = _owner_does(local, lambda a, t: a.add_member(t, WS, email="chi@example.com", roles=["operator"]))
    _owner_does(local, lambda a, t: a.remove_member(t, WS, added["member_id"]))
    for e in local.plat.meta.find(Event, type="member_added"):
        if e.data.get("email") == "chi@example.com":
            local.plat.meta.update(Event, e.id, data={k: v for k, v in e.data.items() if k != "email"})
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    assert WS not in _person_roles(local.plat, "chi@example.com")
    _says_no_roles(local, c, "chi@example.com", "was invited to the local workspace before")


def test_another_address_invited_and_removed_does_not_block_a_first_sign_in(local):
    added = _owner_does(local, lambda a, t: a.add_member(t, WS, email="someone@example.com", roles=["operator"]))
    _owner_does(local, lambda a, t: a.remove_member(t, WS, added["member_id"]))
    assert local.sign_in(local.browser(), "chi@example.com").status_code == 303
    assert _person_roles(local.plat, "chi@example.com")[WS][0] == {"admin", "engineer", "operator"}


def test_the_sign_in_pages_say_the_code_is_in_the_terminal_and_a_mailing_login_still_says_email(local, site):
    c = local.browser()
    page = c.get("/web/login", headers=HTML).text
    assert "terminal running rplat web" in page and "We email you" not in page and "Email me" not in page
    r = c.post("/web/login", data={"email": "chi@example.com"}, headers=POST)
    assert "Check the terminal" in r.text and "Check your email" not in r.text and "We sent" not in r.text
    ch = re.search(r'name="challenge" value="([^"]+)"', r.text).group(1)
    r = c.post(
        "/web/login/code", data={"challenge": ch, "code": "WRONG-WRONG", "email": "chi@example.com"}, headers=POST
    )
    assert r.status_code == 401 and "terminal running rplat web" in r.text
    other = site.client()
    page = other.get("/web/login", headers=HTML).text
    assert "We email you a sign-in code" in page and "terminal" not in page
    r = other.post("/web/login", data={"email": "x@example.com"}, headers={**HTML, "origin": KIT_ORIGIN})
    assert "Check your email" in r.text and "terminal" not in r.text


def _real_arm_on(meta, station_id):
    """Make ``station_id``'s current snapshot one whose arms are on ``real_arm`` (a robot adapter that is not a
    fake), as a new snapshot written outside the membership log."""
    from rplat.schema import Station, StationSnapshot

    cur = meta.get(Station, station_id)
    old = meta.get(StationSnapshot, cur.current_snapshot_id)
    nxt = meta.put(
        StationSnapshot(
            workspace_id=WS,
            station_id=station_id,
            version=old.version + 1,
            devices=tuple(d.model_copy(update={"adapter": "real_arm"}) if d.kind == "arm" else d for d in old.devices),
        )
    )
    meta.update(Station, station_id, current_snapshot_id=nxt.id)


def test_a_station_made_real_while_the_grant_runs_is_not_granted(local, monkeypatch):
    """Grok, round 2 (K2), probe_real_station_during_grant: sim6 had a fake arm when the grant read it, and a real
    one by the time the grant committed (a snapshot is written outside the membership log). Admin and Operator
    kept sim6, and a start token on it was issued."""
    import rplat.api.local_web as lw
    from rplat import slots
    from rplat.api.auth import Forbidden, NotFound

    real_adapters, real_sim, flipped = slots.adapters, lw.simulated_stations, []

    class RealArm:  # a registered robot adapter that does not state FAKE: it moves a real arm
        pass

    monkeypatch.setattr(
        slots, "adapters", lambda slot: {**real_adapters(slot), **({"real_arm": RealArm} if slot == "robot" else {})}
    )

    def between(meta):  # after the grant has read sim6 as simulated, before it commits
        ids = real_sim(meta)
        if ids and not flipped:
            flipped.append(ids[0])
            _real_arm_on(meta, ids[0])
        return ids

    monkeypatch.setattr(lw, "simulated_stations", between)
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    (sim6,) = flipped
    assert real_sim(local.plat.meta) == ()  # sim6 is not simulated now
    names, stations = _person_roles(local.plat, "chi@example.com")[WS]
    assert names == {"admin", "engineer", "operator"}
    assert all(sim6 not in s for s in stations.values()), stations
    with pytest.raises((Forbidden, NotFound)):  # no start on it
        local.app.state.access.issue_start_token(c.cookies.get("rplat_session"), WS, sim6, method="station_button")
    assert any(f"stations {sim6} changed during the grant" in x for x in local.lines), local.lines
    assert "can assign them" in c.get("/web", headers=HTML).text


def test_a_station_left_alone_while_the_grant_runs_is_granted(local):
    import rplat.api.local_web as lw

    (sim6,) = lw.simulated_stations(local.plat.meta)
    c = local.browser()
    assert local.sign_in(c, "chi@example.com").status_code == 303
    names, stations = _person_roles(local.plat, "chi@example.com")[WS]
    assert stations["admin"] == stations["operator"] == {sim6}
    assert local.app.state.access.issue_start_token(
        c.cookies.get("rplat_session"), WS, sim6, method="station_button"
    ).id
    assert not any("changed during the grant" in x for x in local.lines)
