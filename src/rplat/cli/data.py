"""`rplat data`: check recorded sessions before they are used."""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def _home() -> Path:
    from rplat.config import Config

    return Config.load().home


def _resolve(session: str, index: Path | None, raw_dir: Path | None) -> tuple[Path, "object | None"]:
    """The raw file of a session, from a path or from an id in the index. Second value: the index row, if any."""
    if session.endswith(".mcap") or Path(session).is_file():
        return Path(session), None
    from rplat.data.index import Index

    idx = Index(index or _home() / "index")
    try:
        ses = idx.session(session)
    except KeyError:
        typer.echo(f"no session {session} in the index {idx.root}", err=True)
        raise typer.Exit(2) from None
    key = ses.recovered_log_key or ses.raw_log_key or ""
    path = (raw_dir / Path(key).name) if raw_dir is not None else _home() / key
    if not path.is_file():
        typer.echo(f"raw file {path} for session {session} not found: pass --raw-dir", err=True)
        raise typer.Exit(2)
    return path, (idx, ses)


def _meta():
    try:
        from rplat.platform import Platform

        return Platform().meta
    except Exception:  # no store set up: no recorded exceptions
        return None


def _recorded_exceptions(session_id: str, station_id: str) -> list:
    from rplat.schema import CheckException

    meta = _meta()
    if meta is None:
        return []
    return [*meta.find(CheckException, session_id=session_id), *meta.find(CheckException, station_id=station_id)]


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Check recorded data before it is used.", no_args_is_help=True)

    @grp.command("gate")
    def gate(ctx: typer.Context, session: str = typer.Argument(..., help="A session id, or the path of a .mcap file."),
             as_json: bool = JsonOption,
             index: Path | None = typer.Option(None, "--index", help="Index directory (default: <home>/index)."),
             raw_dir: Path | None = typer.Option(None, "--raw-dir", help="Where the raw files are (default: <home>)."),
             record: bool = typer.Option(False, "--record", help="Flag the session's episodes in the index: "
                                         "invalid when a check failed, exception when one is covered.")) -> None:
        """Run the integrity gate. Exit 0 when every check passed or is covered by a recorded exception, 1 when
        a check failed (each is named)."""
        from rplat.data.gate import gate_session
        from rplat.data.session import SessionReader

        path, found = _resolve(session, index, raw_dir)
        head = SessionReader(path).meta
        report = gate_session(path, exceptions=_recorded_exceptions(head.session_id, head.station_id))
        if record:
            if found is None:
                from rplat.data.index import Index

                idx = Index(index or _home() / "index")
            else:
                idx = found[0]
            _record(idx, report)
        emit(report.to_dict(), wants_json(ctx, as_json), report.render())
        if not report.passed:
            raise typer.Exit(1)

    @grp.command("except")
    def except_(ctx: typer.Context, session: str = typer.Argument(..., help="A session id, or the path of a .mcap file."),
                check: str = typer.Option(..., "--check", help="The check to skip, such as frame_age, or integrity for all."),
                reason: str = typer.Option(..., "--reason", help="Why it is skipped."),
                skipped_by: str = typer.Option(..., "--skipped-by", help="Member id of who skips it."),
                approved_by: str | None = typer.Option(None, "--approved-by", help="Member id of who approved it."),
                episode: str | None = typer.Option(None, "--episode", help="Cover this one episode only."),
                whole_session: bool = typer.Option(False, "--whole-session", help="Cover every episode of the session."),
                as_json: bool = JsonOption,
                index: Path | None = typer.Option(None, "--index", help="Index directory (default: <home>/index)."),
                raw_dir: Path | None = typer.Option(None, "--raw-dir", help="Where the raw files are.")) -> None:
        """Record that a gate check is skipped, for one episode or (asked for explicitly) the whole session. It is
        refused unless that check fails there now. The session then passes the gate as excepted, and trials on
        what it covers are left out of clean comparisons."""
        from rplat.data.gate import ALL_CHECKS, CHECKS, gate_session
        from rplat.data.session import SessionReader
        from rplat.schema import CheckException

        if check not in (*CHECKS, ALL_CHECKS):
            raise typer.BadParameter(f"unknown check {check!r}, expected one of {[*CHECKS, ALL_CHECKS]}",
                                     param_hint="--check")
        if bool(episode) == whole_session:
            raise typer.BadParameter("give exactly one of --episode <id> or --whole-session", param_hint="--episode")
        path, _ = _resolve(session, index, raw_dir)
        head = SessionReader(path).meta
        meta = _meta()
        if meta is None:
            typer.echo("no meta store is set up: cannot record the exception", err=True)
            raise typer.Exit(2)
        try:
            exc = CheckException(workspace_id=head.workspace_id, check=check, skipped_by=skipped_by,
                                 approved_by=approved_by, reason=reason, session_id=head.session_id,
                                 episode_id=episode)
        except ValueError as e:
            raise typer.BadParameter(str(e)) from None
        if exc.id not in gate_session(path, exceptions=[exc]).exception_ids:  # it must cover a failed finding now
            where = f"episode {episode}" if episode else f"session {head.session_id}"
            typer.echo(f"refused: {check} did not fail for {where} in the current gate report, so there is "
                       "nothing to skip (run `rplat data gate` to see what fails)", err=True)
            raise typer.Exit(2)
        meta.put(exc)
        emit({"exception_id": exc.id, "check": check, "session_id": head.session_id, "episode_id": episode},
             wants_json(ctx, as_json), f"recorded exception {exc.id}: {check} skipped for "
             + (f"episode {episode}" if episode else f"session {head.session_id}"))

    _register_datasets(grp)
    app.add_typer(grp, name="data")


# ---------------------------------------------------------------- dataset revisions (A03)


def _datasets(index: Path | None, raw_dir: Path | None):
    from rplat.data.index import Index
    from rplat.data.revision import Datasets
    from rplat.platform import Platform

    platform = Platform()
    return Datasets.from_platform(platform, index=Index(index or platform.home / "index"), raw_dir=raw_dir)


def _revision(ds, rev_id: str):
    from rplat.schema import DatasetRevision

    try:
        return ds.meta.get(DatasetRevision, rev_id)
    except KeyError:
        typer.echo(f"no dataset revision {rev_id}", err=True)
        raise typer.Exit(2) from None


def _register_datasets(grp: typer.Typer) -> None:
    IndexOpt = typer.Option(None, "--index", help="Index directory (default: <home>/index).")
    RawOpt = typer.Option(None, "--raw-dir", help="Where the raw files are (default: <home>).")

    @grp.command("revise")
    def revise_cmd(ctx: typer.Context, recipe: Path = typer.Option(..., "--recipe", help="A revision recipe (yaml)."),
                   member: str | None = typer.Option(None, "--member", help="Member id locking a new held-out set."),
                   as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Make a dataset revision from a recipe of pipeline steps. Exit 0 and the revision id, or 1 when a
        revision is refused (the refusal is logged)."""
        from rplat.data.derive import RevisionRecipe, revise
        from rplat.data.revision import RevisionRefused

        try:
            rc = RevisionRecipe.load(recipe)
        except (ValueError, OSError) as e:
            typer.echo(f"recipe {recipe}: {e}", err=True)
            raise typer.Exit(2) from None
        ds = _datasets(index, raw_dir)
        try:
            done = revise(ds, rc, member_id=member)
        except RevisionRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        except (ValueError, KeyError) as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from None
        emit(done.to_dict(), wants_json(ctx, as_json), done.render())

    @grp.command("lineage")
    def lineage_cmd(ctx: typer.Context, revision: str = typer.Argument(..., help="A dataset revision id (ds_...)."),
                    as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Walk a revision back through its derivations to the raw sessions and their file hashes."""
        from rplat.data.revision import lineage, render_lineage

        ds = _datasets(index, raw_dir)
        _revision(ds, revision)
        info = lineage(ds, revision)
        emit(info, wants_json(ctx, as_json), render_lineage(info))

    @grp.command("add")
    def add_cmd(ctx: typer.Context, revision: str = typer.Argument(..., help="The revision to build on (ds_...)."),
                episode: list[str] = typer.Argument(..., help="Episode ids to add."),
                split: str = typer.Option("train", "--split", help="Split to add them to."),
                as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Make a new revision with more episodes. A revision never changes; the old one stays. Refused (exit 1,
        logged) when an episode is held out, flagged invalid, test only or forced handoff, or for another task."""
        from rplat.data.revision import RevisionRefused, add_episodes

        ds = _datasets(index, raw_dir)
        rev = _revision(ds, revision)
        role = next((s.role for s in rev.splits if s.name == split), "eval" if split == "eval" else "train")
        try:
            new = add_episodes(ds, rev, episode, split=split, role=role)
        except RevisionRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        except KeyError as e:
            typer.echo(f"error: {e.args[0]}", err=True)
            raise typer.Exit(2) from None
        emit({"revision_id": new.id, "parent_id": rev.id, "episodes": len(new.episode_ids)}, wants_json(ctx, as_json),
             f"revision {new.id} made from {rev.id}: {len(new.episode_ids)} episodes")

    @grp.command("audit")
    def audit_cmd(ctx: typer.Context, revision: str = typer.Argument(..., help="A dataset revision id (ds_...)."),
                  recompute: bool = typer.Option(True, "--recompute/--no-recompute",
                                                 help="Recompute stats from the pinned episodes (default)."),
                  as_json: bool = JsonOption, index: Path | None = IndexOpt, raw_dir: Path | None = RawOpt) -> None:
        """Audit what a trainer would read from a revision, without a model: held-out and flagged episodes,
        frames that must not train, widths, order, and its norm stats if it has them. Exit 1 on a finding."""
        from rplat.data.loader import audit_view
        from rplat.data.stats import stats_for

        ds = _datasets(index, raw_dir)
        rev = _revision(ds, revision)
        rep = audit_view(ds, rev, stats=stats_for(ds, rev), recompute_stats=recompute)
        emit(rep.to_dict(), wants_json(ctx, as_json), rep.render())
        if not rep.ok:
            raise typer.Exit(1)


def _record(idx, report) -> None:
    """Flag episodes in the index: ``invalid`` when a failed check names them, ``exception`` when one is covered."""
    for ep in idx.episodes(report.session_id):
        flags = set(ep.validity_flags)
        if report.failed_for(ep.id) and "invalid" not in flags:
            idx.add_label(ep.id, "validity_flag", "invalid")
        if report.exceptions_for(ep.id) and "exception" not in flags:
            idx.add_label(ep.id, "validity_flag", "exception")
