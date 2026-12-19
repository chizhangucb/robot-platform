"""`rplat login` and `rplat members`: what a person sees at the command line, through the same checks as the API."""

import json
import os
import re
import stat

import pytest
from typer.testing import CliRunner

from rplat.adapters.login.fake import FakeLogin
from rplat.cli import build_app
from rplat.cli import login as login_cli

CODE = "the-code-from-the-mail"


class MailedLogin(FakeLogin):
    """The fake login with a known code, so the prompt can be answered up front."""

    def start_email_link(self, email):
        ch = super().start_email_link(email)
        self._challenges[ch] = (email, CODE)
        self.outbox[email] = CODE
        return ch


@pytest.fixture
def cli(tmp_path, monkeypatch, plat):
    login = MailedLogin()
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RPLAT_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(login_cli, "_login", lambda: login)
    monkeypatch.setattr(login_cli, "_platform", lambda: plat)
    runner = CliRunner()

    def run(*args, input=None, token=None):
        env = {"RPLAT_TOKEN": token} if token else {}
        r = runner.invoke(build_app(), list(args), input=input, env=env)
        return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)

    run.login = login
    return run


def _sign_in(cli, email):
    code, out = cli("--json", "login", "--email", email, input=f"{CODE}\n")
    assert code == 0, out
    return json.loads(out[out.index("{") :])


def test_login_makes_a_home_and_keeps_the_token_private(cli, tmp_path):
    me = _sign_in(cli, "alice@example.com")
    (w,) = me["workspaces"]
    assert w["home"] and w["roles"] == ["admin", "engineer"]
    path = tmp_path / "home" / "login.json"
    assert me["token_file"] == str(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert cli.login.verify(json.loads(path.read_text())["token"]).email == "alice@example.com"


def test_a_wrong_code_signs_nobody_in(cli, tmp_path):
    code, out = cli("login", "--email", "alice@example.com", input="nope\n")
    assert code == 1 and "wrong sign-in link" in out
    assert not (tmp_path / "home" / "login.json").exists()


def test_members_add_gives_access_only_after_the_add(cli, plat):
    from rplat.schema import Station

    alice = _sign_in(cli, "alice@example.com")
    ws = alice["workspaces"][0]["workspace_id"]
    sta = plat.meta.put(Station(workspace_id=ws, name="bench")).id
    alice_token = login_cli.saved_token()
    bob = _sign_in(cli, "bob@example.com")  # the file now holds Bob's token
    assert [w["workspace_id"] for w in bob["workspaces"]] != [ws]
    code, out = cli("members", "list", "--workspace", ws)
    assert code == 1 and f"workspace {ws} not found" in out
    code, out = cli(
        "members",
        "add",
        "bob@example.com",
        "--role",
        "operator",
        "--station",
        sta,
        "--workspace",
        ws,
        token=alice_token,
    )
    assert code == 0 and "operator" in out and sta in out, out
    code, out = cli("--json", "login", "--email", "bob@example.com", input=f"{CODE}\n")
    spaces = {w["workspace_id"]: w for w in json.loads(out[out.index("{") :])["workspaces"]}
    assert spaces[ws]["roles"] == ["operator"] and spaces[ws]["start_stations"] == [sta]
    code, out = cli("members", "list", "--workspace", ws)  # an Operator may not list members
    assert code == 1 and "member:read" in out


def test_members_default_to_your_own_workspace_and_agents_get_a_key_once(cli):
    _sign_in(cli, "alice@example.com")
    code, out = cli("--json", "members", "agent", "runner", "--role", "operator")
    assert code == 0, out
    agent = json.loads(out)
    assert agent["kind"] == "agent" and agent["key"]
    code, out = cli("members", "list", token=agent["key"])
    assert code == 1 and "no workspace of your own" in out  # an agent has none
    code, out = cli("--json", "members", "list")
    assert code == 0 and {m["kind"] for m in json.loads(out)} == {"person", "agent"}
    assert "key" not in out


def test_members_grant_assign_and_remove(cli, plat):
    from rplat.schema import Station

    alice = _sign_in(cli, "alice@example.com")
    ws = alice["workspaces"][0]["workspace_id"]
    sta = plat.meta.put(Station(workspace_id=ws, name="bench")).id
    code, out = cli("--json", "members", "add", "bob@example.com", "-r", "engineer")
    mid = json.loads(out)["member_id"]
    code, out = cli("members", "assign", mid, "--role", "operator", "--station", sta)
    assert code == 1 and "holds no operator role" in out
    code, out = cli("members", "grant", mid, "--role", "operator", "--station", sta)
    assert code == 0 and f"operator stations: {sta}" in out
    code, out = cli("members", "assign", mid, "--role", "operator")
    assert code == 0 and "stations" not in out
    code, out = cli("members", "remove", mid)
    assert code == 0 and f"removed {mid}" in out


def test_not_signed_in_and_logout(cli, tmp_path):
    code, out = cli("members", "list")
    assert code == 1 and "not signed in" in out
    _sign_in(cli, "alice@example.com")
    token = login_cli.saved_token()
    code, out = cli("logout")
    assert code == 0 and not (tmp_path / "home" / "login.json").exists()
    with pytest.raises(Exception):
        cli.login.verify(token)
    code, out = cli("members", "list", token="not-a-token")
    assert code == 1 and "not valid" in out


def test_login_needs_a_configured_adapter(tmp_path, monkeypatch):
    monkeypatch.delenv("RPLAT_LOGIN", raising=False)
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path))
    r = CliRunner().invoke(build_app(), ["login", "--email", "a@example.com"])
    assert r.exit_code == 1 and "RPLAT_LOGIN" in r.output


@pytest.mark.parametrize("limit, said", [(True, "sign-in email limit is reached"), (False, "unavailable")])
def test_login_says_why_in_one_line_when_supabase_cannot_be_asked(tmp_path, monkeypatch, plat, limit, said):
    """The free plan's mail limit (429) or Supabase down: one line on stderr, exit 1, never a traceback."""
    from rplat.adapters.login._supabase_stub import SupabaseStub
    from rplat.adapters.login.supabase import SupabaseLogin

    stub = SupabaseStub()
    if limit:
        stub.mail_limit = 0
    else:
        stub.down = True
    login = SupabaseLogin(
        url="http://supabase.stub", anon_key=stub.anon_key, service_key=stub.service_key, transport=stub.transport()
    )
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(login_cli, "_login", lambda: login)
    monkeypatch.setattr(login_cli, "_platform", lambda: plat)
    r = CliRunner().invoke(build_app(), ["login", "--email", "ann@example.com"])
    assert r.exit_code == 1 and not isinstance(r.exception, Exception), r.exception  # SystemExit only
    out = r.output.strip()
    assert said in out and "Traceback" not in out and len(out.splitlines()) == 1, out
    assert not (tmp_path / "home" / "login.json").exists()


def test_login_says_why_when_supabase_fails_on_the_code_step(cli, tmp_path, monkeypatch):
    from rplat.slots.base import LoginUnavailable

    def down(challenge, code):
        raise LoginUnavailable("supabase POST /auth/v1/verify: HTTP 503")

    monkeypatch.setattr(cli.login, "complete_email_link", down)
    code, out = cli("login", "--email", "alice@example.com", input=f"{CODE}\n")
    assert code == 1 and "unavailable" in out and "Traceback" not in out
    assert not (tmp_path / "home" / "login.json").exists()
