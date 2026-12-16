"""`rplat changeover`: the checklist for moving a station to a new task (C03).

  rplat changeover start --station sim6 --task ball_into_tray --by mem_...
  rplat changeover done line_stopped --station sim6 --by mem_...
  rplat changeover skip cell_cleared --station sim6 --by mem_... --reason "fixture stuck"
  rplat changeover status --station sim6
  rplat changeover finish --station sim6 --by mem_...
  rplat changeover cancel --station sim6 --by mem_... --reason "wrong task"

Steps go in order. A skipped step is recorded with who and why and blocks: the changeover cannot finish, and the
station runs no line cycle (`rplat line run`), until it is done. Exit 1 when a step or the finish is refused, 2 on a
bad argument.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

STATION_HELP = "The station, by name (sim6)."
BY_HELP = "Member id (mem_...) of who does it."


def _text(co: Any) -> str:
    d = co.to_dict()
    lines = [f"changeover {d['id']}  station {d['station_id']}  {d['state']}",
             f"  to task {d['to_task_id']}  from {d['from_task_id'] or 'none'}  started by {d['started_by']}"]
    for s in d["steps"]:
        lines.append(f"  [{s['state']:>7}] {s['name']}: {s['asks']}")
    for b in d["blockers"]:
        lines.append(f"  blocked: {b}")
    return "\n".join(lines)


def _open(workspace: str | None) -> tuple[Any, str, Any]:
    from rplat.config import Config, ConfigError
    from rplat.data.index import Index
    from rplat.platform import Platform
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    try:
        platform = Platform(Config.load())
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    # the index lock, made fresh for each use (one ``locked()`` is one use): every check and its write under it
    return platform, workspace or LOCAL_WORKSPACE_ID, lambda: Index(platform.home / "index").locked()


def _station(meta: Any, name: str, workspace_id: str, lock: Any = None, make: bool = False) -> str:
    from rplat.schema import Station
    from rplat.station import snapshot as snap

    if make:
        return snap.ensure_station(meta, name, workspace_id, lock).id
    found = [s for s in meta.find(Station, name=name) if s.workspace_id == workspace_id]
    if not found:
        typer.echo(f"no station {name!r} in workspace {workspace_id}", err=True)
        raise typer.Exit(2)
    return found[0].id


def _run(ctx: typer.Context, as_json: bool, fn: Any) -> None:
    from rplat.fleet.changeover import ChangeoverRefused

    try:
        co = fn()
    except ChangeoverRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(1) from None
    emit(co.to_dict(), wants_json(ctx, as_json), _text(co))


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Move a station to a new task, step by step. A skipped step blocks the line.",
                      no_args_is_help=True)
    app.add_typer(grp, name="changeover")

    @grp.command("start")
    def start(ctx: typer.Context, station: str = typer.Option(..., "--station", help=STATION_HELP),
              task: str = typer.Option(..., "--task", help="The new task: a task id (task_...) or key."),
              by: str = typer.Option(..., "--by", help=BY_HELP),
              checklist: Path = typer.Option(None, "--checklist", help="A checklist (YAML list of {name, asks}); "
                                             "default: the standard changeover checklist."),
              workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
              as_json: bool = JsonOption) -> None:
        """Open a changeover of STATION to TASK. Refused while another one is open."""
        from rplat.fleet import changeover as c

        platform, ws, lock = _open(workspace)

        def go() -> Any:
            steps = c.load_checklist(checklist) if checklist is not None else None
            task_id = c.resolve_task(platform.meta, ws, task)
            sid = _station(platform.meta, station, ws, lock(), make=True)
            return c.start(platform.meta, ws, sid, task_id, by, steps, lock=lock())

        _run(ctx, as_json, go)

    @grp.command("done")
    def done(ctx: typer.Context, step: str = typer.Argument(..., help="The step's name."),
             station: str = typer.Option(..., "--station", help=STATION_HELP),
             by: str = typer.Option(..., "--by", help=BY_HELP),
             workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
             as_json: bool = JsonOption) -> None:
        """Confirm STEP of the open changeover."""
        from rplat.fleet import changeover as c

        platform, ws, lock = _open(workspace)
        sid = _station(platform.meta, station, ws)
        _run(ctx, as_json, lambda: c.mark_done(platform.meta, ws, sid, step, by, lock=lock()))

    @grp.command("skip")
    def skip(ctx: typer.Context, step: str = typer.Argument(..., help="The step's name."),
             station: str = typer.Option(..., "--station", help=STATION_HELP),
             by: str = typer.Option(..., "--by", help=BY_HELP),
             reason: str = typer.Option(..., "--reason", help="Why it is skipped."),
             workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
             as_json: bool = JsonOption) -> None:
        """Record STEP as skipped, with who and why. The changeover then blocks until the step is done."""
        from rplat.fleet import changeover as c

        platform, ws, lock = _open(workspace)
        sid = _station(platform.meta, station, ws)
        _run(ctx, as_json, lambda: c.skip(platform.meta, ws, sid, step, by, reason, lock=lock()))

    @grp.command("finish")
    def finish(ctx: typer.Context, station: str = typer.Option(..., "--station", help=STATION_HELP),
               by: str = typer.Option(..., "--by", help=BY_HELP),
               workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
               as_json: bool = JsonOption) -> None:
        """Close the open changeover. Refused while any step is skipped or not done."""
        from rplat.fleet import changeover as c

        platform, ws, lock = _open(workspace)
        sid = _station(platform.meta, station, ws)
        _run(ctx, as_json, lambda: c.finish(platform.meta, ws, sid, by, lock=lock()))

    @grp.command("cancel")
    def cancel(ctx: typer.Context, station: str = typer.Option(..., "--station", help=STATION_HELP),
               by: str = typer.Option(..., "--by", help=BY_HELP),
               reason: str = typer.Option(..., "--reason", help="Why it is abandoned."),
               workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
               as_json: bool = JsonOption) -> None:
        """Abandon the open changeover. The station stays blocked until a new changeover finishes."""
        from rplat.fleet import changeover as c

        platform, ws, lock = _open(workspace)
        sid = _station(platform.meta, station, ws)
        _run(ctx, as_json, lambda: c.cancel(platform.meta, ws, sid, by, reason, lock=lock()))

    @grp.command("status")
    def status(ctx: typer.Context, station: str = typer.Option(..., "--station", help=STATION_HELP),
               workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
               as_json: bool = JsonOption) -> None:
        """The station's latest changeover and what blocks it."""
        from rplat.fleet import changeover as c

        platform, ws, _ = _open(workspace)
        sid = _station(platform.meta, station, ws)

        try:
            co = c.current(platform.meta, ws, sid)
        except c.ChangeoverRefused as e:  # a broken record: said, never shown as fine
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        if co is None:
            emit({"station": station, "changeover": None}, wants_json(ctx, as_json),
                 f"station {station} has had no changeover")
            return
        emit(co.to_dict(), wants_json(ctx, as_json), _text(co))
