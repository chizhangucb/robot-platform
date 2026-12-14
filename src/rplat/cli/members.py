"""`rplat members`: who is in a workspace and what they may do. Same operations and checks as the API.

Signed in with ``rplat login`` (or ``RPLAT_TOKEN``). ``--workspace`` defaults to your own workspace.
"""
from __future__ import annotations

from typing import Any, Callable

import typer

from rplat.cli import JsonOption, emit, wants_json
from rplat.cli import login as login_cli

WorkspaceOption = typer.Option(None, "--workspace", "-w", help="Workspace id (ws_...). Default: your own.")
RoleOption = typer.Option(..., "--role", "-r", help="operator, engineer or admin. Repeat to give several.")
StationOption = typer.Option(None, "--station", "-s", help="Station id (sta_...) for an Operator or Admin role. "
                             "Repeat for several.")


def _describe(m: dict[str, Any]) -> str:
    stations = "".join(f"  {role} stations: {', '.join(s)}" for role, s in sorted(m.get("stations", {}).items()))
    who = m["display_name"] if m["kind"] == "person" else f"{m['display_name']} (agent)"
    return f"{m['member_id']}  {who}  {', '.join(m['roles'])}{stations}"


def _call(op: Callable[[Any, str, str], Any], workspace: str | None) -> Any:
    from rplat.api.auth import Access, Forbidden, NotFound
    from rplat.slots import AuthError

    token = login_cli.saved_token()
    if not token:
        login_cli.fail("not signed in: run `rplat login` (or set RPLAT_TOKEN)")
    try:
        access = Access(login_cli._platform().meta, login_cli._login())
        if workspace is None:
            homes = [w["workspace_id"] for w in access.me(token)["workspaces"] if w["home"]]
            if not homes:
                login_cli.fail("you have no workspace of your own: give --workspace")
            workspace = homes[0]
        return op(access, token, workspace)
    except typer.Exit:
        raise
    except AuthError:
        login_cli.fail("your sign-in is not valid any more: run `rplat login`")
    except (NotFound, Forbidden, ValueError, RuntimeError) as e:
        login_cli.fail(str(e))


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Members of a workspace: people and agents, their roles and stations.",
                      no_args_is_help=True)

    @grp.command("list")
    def list_cmd(ctx: typer.Context, workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """List members with their roles and stations."""
        out = _call(lambda a, t, w: a.list_members(t, w), workspace)
        emit(out, wants_json(ctx, as_json), "\n".join(_describe(m) for m in out) or "no members")

    @grp.command("add")
    def add_cmd(ctx: typer.Context, email: str = typer.Argument(..., help="The person's email address."),
                role: list[str] = RoleOption, station: list[str] = StationOption,
                name: str = typer.Option(None, "--name", help="Display name (default: the email)."),
                workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Add a person by email. They get access when they next sign in with that address."""
        out = _call(lambda a, t, w: a.add_member(t, w, email=email, roles=role, station_ids=station or (),
                                                 display_name=name), workspace)
        emit(out, wants_json(ctx, as_json), f"added {_describe(out)}")

    @grp.command("grant")
    def grant_cmd(ctx: typer.Context, member: str = typer.Argument(..., help="Member id (mem_...)."),
                  role: str = typer.Option(..., "--role", "-r", help="operator, engineer or admin."),
                  station: list[str] = StationOption, workspace: str = WorkspaceOption,
                  as_json: bool = JsonOption) -> None:
        """Give a member one more role. Roles add up."""
        out = _call(lambda a, t, w: a.grant_role(t, w, member, role, station or ()), workspace)
        emit(out, wants_json(ctx, as_json), _describe(out))

    @grp.command("assign")
    def assign_cmd(ctx: typer.Context, member: str = typer.Argument(..., help="Member id (mem_...)."),
                   role: str = typer.Option(..., "--role", "-r", help="operator or admin."),
                   station: list[str] = StationOption, workspace: str = WorkspaceOption,
                   as_json: bool = JsonOption) -> None:
        """Set the stations a member may start sessions on through a role. No --station clears them."""
        out = _call(lambda a, t, w: a.assign_stations(t, w, member, role, station or ()), workspace)
        emit(out, wants_json(ctx, as_json), _describe(out))

    @grp.command("remove")
    def remove_cmd(ctx: typer.Context, member: str = typer.Argument(..., help="Member id (mem_...)."),
                   workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Take a member out of the workspace. An agent's key then reaches nothing here."""
        out = _call(lambda a, t, w: a.remove_member(t, w, member), workspace)
        emit(out, wants_json(ctx, as_json), f"removed {member}")

    @grp.command("agent")
    def agent_cmd(ctx: typer.Context, name: str = typer.Argument(..., help="The agent's display name."),
                  role: list[str] = RoleOption, workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Add an agent with roles and print its key once. The agent passes it as RPLAT_TOKEN or a bearer token."""
        out = _call(lambda a, t, w: a.add_agent(t, w, display_name=name, roles=role), workspace)
        emit(out, wants_json(ctx, as_json), f"added {_describe(out)}\nkey (shown once, keep it secret): {out['key']}")

    app.add_typer(grp, name="members")
