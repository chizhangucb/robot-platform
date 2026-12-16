"""`rplat login` and `rplat logout`: sign in by email link, keep the token for later commands.

The login adapter is ``RPLAT_LOGIN`` (``supabase`` for the shared project). The token is kept in
``<home>/login.json``, readable by this user only. ``RPLAT_TOKEN`` (an agent key, say) wins over the file.

The command line works on the platform's store directly and builds the same login adapter the server uses, so
with ``supabase`` it needs the project's service role key in the environment. That is for the team's own
machines; outside users sign in through the web app.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

TOKEN_FILE = "login.json"


def _platform() -> Any:
    from rplat.platform import Platform

    return Platform()


def _login() -> Any:
    from rplat.api.app import build_login

    login = build_login()
    if login is None:
        raise RuntimeError("no login is configured: set RPLAT_LOGIN (supabase for the shared project)")
    return login


def _home() -> Path:
    from rplat.config import Config

    return Config.load().home


def token_path() -> Path:
    return _home() / TOKEN_FILE


def saved_token() -> str | None:
    """``RPLAT_TOKEN``, else the token ``rplat login`` kept, else None."""
    env = (os.environ.get("RPLAT_TOKEN") or "").strip()
    if env:
        return env
    p = token_path()
    try:
        return json.loads(p.read_text()).get("token") or None
    except (OSError, ValueError, AttributeError):
        return None


def _save(data: dict[str, Any]) -> Path:
    p = token_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.chmod(p, 0o600)
    return p


def fail(msg: str) -> None:
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(1)


def unavailable(e: Exception) -> str:
    """One line for a login service that cannot be asked (``LoginUnavailable``): the mail limit, or down."""
    if getattr(e, "rate_limited", False):
        return f"the sign-in email limit is reached, try again later ({e})"
    return f"sign-in is unavailable right now, try again in a few minutes ({e})"


def describe_me(me: dict[str, Any]) -> str:
    lines = [f"signed in as {me['email'] or me['subject']} ({me['kind']})"]
    for w in me["workspaces"]:
        tag = "  (yours)" if w["home"] else ""
        stations = f"  stations {', '.join(w['start_stations'])}" if w["start_stations"] else ""
        lines.append(f"  {w['workspace_id']}  {', '.join(w['roles'])}{stations}{tag}")
    if not me["workspaces"]:
        lines.append("  no workspaces")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    @app.command("login")
    def login_cmd(ctx: typer.Context, email: str = typer.Option(None, "--email", help="Your email address."),
                  as_json: bool = JsonOption) -> None:
        """Sign in with a link sent to your email. A first sign-in makes your own empty workspace."""
        from rplat.api.auth import Access
        from rplat.slots import AuthError, LoginUnavailable

        try:
            login = _login()
        except RuntimeError as e:
            fail(str(e))
        if not login.has("email_link"):
            fail(f"login:{login.ADAPTER_NAME} cannot sign in by email link")
        email = email or typer.prompt("Email")
        try:
            challenge = login.start_email_link(email)
        except (ValueError, AuthError) as e:
            fail(str(e))
        except LoginUnavailable as e:
            fail(unavailable(e))
        code = typer.prompt("Code or link from the email", err=True)
        try:
            session = login.complete_email_link(challenge, code)
            me = Access(_platform().meta, login).me(session.token)
        except AuthError as e:
            fail(str(e))
        except LoginUnavailable as e:
            fail(unavailable(e))
        path = _save({"token": session.token, "subject": session.identity.subject,
                      "expires_at_ns": session.expires_at_ns, "login": login.ADAPTER_NAME})
        emit({**me, "token_file": str(path)}, wants_json(ctx, as_json), describe_me(me))

    @app.command("logout")
    def logout_cmd(ctx: typer.Context, as_json: bool = JsonOption) -> None:
        """Sign out: the kept token is revoked and deleted."""
        p = token_path()
        token = None
        try:
            token = json.loads(p.read_text()).get("token")
        except (OSError, ValueError, AttributeError):
            pass
        if token:
            try:
                _login().revoke(token)
            except Exception as e:  # still delete the file: a dead token is no use kept
                typer.echo(f"warning: could not revoke the token at the login service: {type(e).__name__}", err=True)
        p.unlink(missing_ok=True)
        emit({"signed_out": True}, wants_json(ctx, as_json), "signed out")
