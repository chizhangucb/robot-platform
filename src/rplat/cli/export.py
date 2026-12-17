"""`rplat export` and `rplat retention`: derived views of a dataset revision, and what may be deleted."""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

IndexOpt = typer.Option(None, "--index", help="Index directory (default: <home>/index).")
RawOpt = typer.Option(None, "--raw-dir", help="Where the raw files are (default: <home>).")


def _datasets(index: Path | None, raw_dir: Path | None):
    from rplat.data.index import Index
    from rplat.data.revision import Datasets
    from rplat.platform import Platform

    platform = Platform()
    return Datasets.from_platform(platform, index=Index(index or platform.home / "index"), raw_dir=raw_dir)


def _export(ctx: typer.Context, fmt: str, revision: str, out: Path, fps: int | None, as_json: bool,
            index: Path | None, raw_dir: Path | None) -> None:
    from rplat.data.export import ExportRefused, export_revision
    from rplat.data.export.base import RetractionFailed
    from rplat.schema import DatasetRevision

    ds = _datasets(index, raw_dir)
    try:
        rev = ds.meta.get(DatasetRevision, revision)
    except KeyError:
        typer.echo(f"no dataset revision {revision}", err=True)
        raise typer.Exit(2) from None
    from rplat.data.export.base import render_retraction

    try:
        done = export_revision(ds, rev, fmt, out, fps=fps)
    except RetractionFailed as e:
        typer.echo(f"retraction failed, the export is still readable at {e.path}: {e}", err=True)
        for r in e.retractions:
            typer.echo(render_retraction(r), err=True)
        raise typer.Exit(3) from None
    except ExportRefused as e:
        typer.echo(f"refused: {e}", err=True)
        for r in e.retractions:  # CHI-995: what this start retried is reported on a refusal too
            typer.echo(render_retraction(r), err=True)
        raise typer.Exit(1) from None
    except (ValueError, KeyError, OSError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from None
    emit(done.to_dict(), wants_json(ctx, as_json), done.render())


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Export a dataset revision as a derived view.", no_args_is_help=True)

    def make(fmt: str, what: str) -> None:
        @grp.command(fmt, help=f"Export a revision's train view as {what}. Exit 1 when it is refused (an episode "
                               "is not allowed to export, or the training view refuses), 2 on a bad input, 3 when "
                               "an export that had to be retracted is still readable (its path is printed; the "
                               "next export or retention apply retries).")
        def cmd(ctx: typer.Context, revision: str = typer.Argument(..., help="A dataset revision id (ds_...)."),
                out: Path = typer.Option(..., "--out", help="A new or empty directory."),
                fps: int | None = typer.Option(None, "--fps", help="Export rate (default: the rate the episodes "
                                               "state, exactly). A rate given here also takes episodes stated within "
                                               "0.2 percent of it (29.97 Hz at --fps 30), each recorded with its "
                                               "stated rate."),
                as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
            _export(ctx, fmt, revision, out, fps, as_json, index, raw_dir)

    make("lerobot", "a LeRobot v3.0 dataset")
    make("gr00t", "a GR00T flavoured LeRobot v2.1 dataset")
    make("rlds", "RLDS steps (parquet)")
    app.add_typer(grp, name="export")

    ret = typer.Typer(help="Retention of raw sessions: nothing that is still referenced is ever deleted.",
                      no_args_is_help=True)

    @ret.command("run")
    def run(ctx: typer.Context,
            older_than_days: float = typer.Option(..., "--older-than-days", help="Candidates ended this long ago."),
            apply: bool = typer.Option(False, "--apply", help="Delete (default: a dry run that deletes nothing)."),
            workspace: str | None = typer.Option(None, "--workspace", help="Only this workspace's sessions."),
            as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Dry run by default. A session that a revision, derivation, held-out set, stats artifact or export still
        references is kept and the dependents are named."""
        from rplat.data import retention

        ds = _datasets(index, raw_dir)
        rule = retention.Rule(older_than_days=older_than_days, workspace_id=workspace)
        from rplat.data.retention_lease import LeaseLost

        try:
            result = retention.apply(ds, rule) if apply else retention.plan(ds, rule)
        except LeaseLost as e:
            typer.echo(f"stopped: {e}. The run that took the lease over resolves what this one left", err=True)
            raise typer.Exit(1) from None
        except (LookupError, ValueError, OSError) as e:
            typer.echo(f"nothing deleted: {e}", err=True)
            raise typer.Exit(1) from None
        emit(result.to_dict(), wants_json(ctx, as_json), result.render())
        if apply and result.still_readable:  # as export does (CHI-999)
            for r in result.still_readable:
                typer.echo(f"export {r['export_id']} had to be retracted and is STILL READABLE at {r['path']}",
                           err=True)
            raise typer.Exit(3)

    @ret.command("resolve")
    def resolve(ctx: typer.Context, marker: str = typer.Argument(..., help="A raw_session_deleting event id."),
                run_is_over: bool = typer.Option(False, "--run-is-over",
                                                 help="You know the run that wrote the marker is over."),
                as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Resolve a retention marker whose lease cannot be read (no run can prove it is over, so it stays fenced).
        Only with --run-is-over: you state that the run that wrote it is over. The marker is then resolved as an
        interrupted delete: aborted (session kept) if anything depends on the session now, else the delete is
        finished. Exit 1 when it is left as is, 2 when the event is not such a marker."""
        from rplat.data import retention
        from rplat.data.retention_lease import LeaseLost

        if not run_is_over:
            typer.echo("refused: pass --run-is-over once you know the run that wrote the marker is over "
                       "(a marker whose lease can be read is resolved by `rplat retention run --apply`)", err=True)
            raise typer.Exit(2)
        ds = _datasets(index, raw_dir)
        try:
            got = retention.resolve_unreadable(ds, marker)
        except ValueError as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        except (LookupError, LeaseLost, OSError) as e:
            typer.echo(f"left as is: {e}", err=True)
            raise typer.Exit(1) from None
        emit({"resolved": [v.to_dict() for v in got]}, wants_json(ctx, as_json),
             "\n".join(f"{v.session_id}  {v.reason}" + (f"  ({v.detail})" if v.detail else "") for v in got))

    app.add_typer(ret, name="retention")
