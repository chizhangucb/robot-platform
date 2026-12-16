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

    @grp.command("license")
    def license_cmd(ctx: typer.Context,
                    targets: list[str] = typer.Argument(..., help="Session ids (ses_...) for all their episodes, "
                                                        "or episode ids (ep_...)."),
                    licence: str = typer.Argument(..., help="The licence, as named: mit, apache-2.0, cc-by-4.0, "
                                                  "internal and so on. Not 'unknown' or 'other'."),
                    as_json: bool = JsonOption,
                    index: Path | None = typer.Option(None, "--index", help="Index directory (default: "
                                                      "<home>/index).")) -> None:
        """Record a licence decision (ADR 0016). Only an Admin of the episode's workspace decides: signed in, the
        signed-in member; with nobody signed in on a plain local home, its local owner, in the local workspace
        only. Exit 1 when refused (the reason is named), 2 on a bad input."""
        from rplat.data.index import RightsRefused, clean_license

        if clean_license(licence) is None:
            raise typer.BadParameter(f"{licence!r} is not a clear licence: name one (not 'unknown' or 'other')",
                                     param_hint="LICENCE")
        try:
            idx, meta, eps, member = _decision_target(targets, index)
        except _Refused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        try:  # all or nothing: who decides is checked for every workspace before anything is recorded
            _check_decider(meta, eps, member)
        except RightsRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        done = []
        for ep in eps:
            try:
                idx.add_label(ep.id, "license", licence, member_id=member, meta=meta)
            except RightsRefused as e:
                typer.echo(f"refused: {e}" + (f" ({len(done)} episode(s) before it were recorded)" if done else ""),
                           err=True)
                raise typer.Exit(1) from None
            done.append(ep.id)
        by = idx.license_row(done[-1])["member_id"]
        from rplat.api.local_owner import LOCAL_SUBJECT_PREFIX
        from rplat.schema import Member

        rec = meta.try_get(Member, by)
        local = rec is not None and (rec.login_subject or "").startswith(LOCAL_SUBJECT_PREFIX)
        emit({"license": licence.strip(), "member_id": by, "local_owner": local, "episodes": done},
             wants_json(ctx, as_json),
             f"licence {licence.strip()} recorded for {len(done)} episode(s) by {by}"
             + (" (the local owner)" if local else ""))

    @grp.command("allow-export")
    def allow_export_cmd(ctx: typer.Context,
                         targets: list[str] = typer.Argument(..., help="Session ids (ses_...) for all their "
                                                             "episodes, or episode ids (ep_...)."),
                         fmt: str = typer.Argument(..., metavar="FORMAT", help="The export format: lerobot, gr00t "
                                                   "or rlds."),
                         withdraw: bool = typer.Option(False, "--withdraw", help="Take the permission back. The "
                                                       "grant stays in the history; the next export is refused."),
                         as_json: bool = JsonOption,
                         index: Path | None = typer.Option(None, "--index", help="Index directory (default: "
                                                           "<home>/index).")) -> None:
        """Allow episodes to be exported as FORMAT, or with --withdraw take that back. Decided like a licence
        (ADR 0016): only an Admin of the episode's workspace, signed in, or with nobody signed in on a plain local
        home its local owner, in the local workspace only. Who and when is recorded and shows in `rplat data audit`
        and `rplat data lineage`. A grant is refused when the export would refuse the episode's rights (a missing
        or unknown licence, no_export or no_export:FORMAT) on any copy it reads, the meta store's copy included:
        when that copy is older than a licence decision, run `rplat data revise` again first. All or nothing. A revision reads the meta store's one
        copy of each episode, written by the latest `rplat data revise` that holds it: a revision whose copy was
        written before a grant exports once `rplat data revise` runs again with those episodes, or, for a derived
        copy (trim_idle, a split piece), once that revision's own recipe runs again (the command names such
        revisions). A withdrawal refuses the next export of every revision. Exit 1 when refused (the reason
        is named), 2 on a bad input."""
        from rplat.data.export import FORMATS
        from rplat.data.index import RightsRefused

        if fmt not in FORMATS:
            raise typer.BadParameter(f"unknown export format {fmt!r}, expected one of {list(FORMATS)}",
                                     param_hint="FORMAT")
        try:
            idx, meta, eps, member = _decision_target(targets, index)
            _check_decider(meta, eps, member)  # who decides is checked for every workspace before anything else
            by, done = idx.decide_export([t for t in dict.fromkeys(targets) if t.startswith("ep_")], fmt,
                                         allow=not withdraw, member_id=member, meta=meta,
                                         session_ids=[t for t in dict.fromkeys(targets) if t.startswith("ses_")])
        except (_Refused, RightsRefused) as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        except KeyError as e:
            typer.echo(f"error: {e.args[0]}", err=True)
            raise typer.Exit(2) from None
        from rplat.api.local_owner import LOCAL_SUBJECT_PREFIX
        from rplat.schema import Member

        rec = meta.try_get(Member, by)
        local = rec is not None and (rec.login_subject or "").startswith(LOCAL_SUBJECT_PREFIX)
        action = "withdrawn" if withdraw else "allowed"
        stale, revs, derived = ([], [], []) if withdraw else _held_without(meta, {e.workspace_id for e in eps},
                                                                           done, fmt)
        own = [r for r in revs if r not in derived]
        emit({"format": fmt, "action": action, "member_id": by, "local_owner": local, "episodes": done,
              "revise_again": stale, "revisions": revs, "rerun_recipe_of": derived}, wants_json(ctx, as_json),
             f"{fmt} export {action} for {len(done)} episode(s) by {by}" + (" (the local owner)" if local else "")
             + (f"\n{len(stale)} episode(s) are in revision(s) {', '.join(revs)} through a meta store copy written "
                f"before this grant, without {fmt}: exporting those stays refused until that copy is written again"
                if stale else "")
             + (f"\nRevision(s) {', '.join(own)} hold the episode's own copy: `rplat data revise` again with these "
                "episodes rewrites it, and since revisions share one copy per episode the older revisions export too"
                if own else "")
             + (f"\nRevision(s) {', '.join(derived)} hold a derived copy (trim_idle, a split piece): only the revise "
                "that derives it writes it again, so run `rplat data revise` again with each one's own recipe; a "
                "revise of the episodes alone leaves it as it is" if derived else ""))

    _register_datasets(grp)
    app.add_typer(grp, name="data")


class _Refused(Exception):
    pass


def _held_without(meta, workspaces, granted, fmt) -> tuple[list[str], list[str], list[str]]:
    """``(episodes, revisions, revisions through a derived copy)``: the granted episodes some revision holds through
    a meta store copy (the episode's own or one derived from it) that does not list ``fmt``, those revisions, and the
    ones among them where the copy without ``fmt`` is a derived one. The meta store keeps one copy per episode,
    written by the latest revise that holds it; a copy no revision holds (a capture's) is no revision. A derived
    copy is written only by the revise that derives it, so a revise of the captured episode alone does not reach
    it (CHI-1031): those revisions need their own recipe run again."""
    from rplat.schema import DatasetRevision, Episode

    want, eps, revs, derived = set(granted), set(), [], []
    for ws in sorted(workspaces):
        for rev in sorted(meta.find(DatasetRevision, workspace_id=ws), key=lambda r: r.id):
            hit = via_derived = False
            for eid in rev.episode_ids:
                chain, cur, seen = [], eid, set()
                while cur is not None and cur not in seen:  # down the copies to the captured episode
                    seen.add(cur)
                    c = meta.try_get(Episode, cur)
                    if c is None:
                        break
                    chain.append(c)
                    cur = c.derived_from
                mine = want & {c.id for c in chain}
                if mine and any(fmt not in c.allowed_exports for c in chain):
                    eps |= mine
                    hit = True
                    via_derived = via_derived or any(fmt not in c.allowed_exports for c in chain
                                                     if c.derived_from is not None)
            if hit:
                revs.append(rev.id)
            if via_derived:
                derived.append(rev.id)
    return [i for i in granted if i in eps], revs, derived


def _check_decider(meta, eps, member) -> None:
    """``RightsRefused`` before anything is written when the decider could not decide for every episode: a named
    member must be an Admin of each workspace; with none named (the local owner) every episode must be in the
    plain local workspace."""
    from rplat.data.index import RightsRefused, check_rights_decider
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    spaces = sorted({e.workspace_id for e in eps})
    if member is None:
        other = [w for w in spaces if w != LOCAL_WORKSPACE_ID]
        if other:
            raise RightsRefused(f"nobody is signed in, and the local owner decides only in {LOCAL_WORKSPACE_ID}, "
                                f"not in {other}: nothing was recorded")
        return
    for ws in spaces:
        check_rights_decider(meta, ws, member)


def _decision_target(targets: list[str], index: Path | None):
    """``(index, meta, episodes, member id or None)`` for ``rplat data license`` and ``allow-export``. The member is the signed-in one's in
    the episodes' workspace; None with no login state at all, so ``add_label`` lets the system pick the local owner
    (or refuses). Login state that cannot be used is refused, never read as signed out."""
    from rplat.api.local_owner import SIGNED_IN, home_problem, login_state, upgrade_older_licence_rows
    from rplat.config import Config
    from rplat.data.index import Index, IndexCorrupt
    from rplat.platform import Platform

    cfg = Config.load()
    why = home_problem(cfg.home, index)  # before any store is opened: named, never a sqlite traceback (CHI-1011)
    if why:
        raise _Refused(f"home {cfg.home} cannot be used: {why}; fix its permissions, nothing was recorded")
    platform = Platform(cfg)
    idx = Index(index or platform.home / "index")
    try:
        upgrade_older_licence_rows(idx, platform.meta)
        idx.episodes()  # an index this build cannot read (another format, CHI-993) is refused here, by name
    except IndexCorrupt as e:
        raise _Refused(f"{e}; nothing was recorded") from None
    eps = []
    for target in dict.fromkeys(targets):  # every target is found before anything is recorded
        if target.startswith("ses_"):
            found = idx.episodes(target)
        elif target.startswith("ep_"):
            try:
                found = [idx.episode(target)]
            except KeyError:
                found = []
        else:
            raise typer.BadParameter(f"{target!r} is neither a session id (ses_...) nor an episode id (ep_...)",
                                     param_hint="TARGETS")
        if not found:
            typer.echo(f"no session or episode {target} in the index {idx.root}", err=True)
            raise typer.Exit(2)
        eps += [e for e in found if e.id not in {x.id for x in eps}]
    spaces = sorted({e.workspace_id for e in eps})
    how = login_state(platform.home)  # any login state at all: never the local owner
    if not how:
        return idx, platform.meta, eps, None
    if how not in SIGNED_IN:
        raise _Refused(f"login state is unclear ({how}): it never means nobody is signed in; run `rplat login` "
                       "again or `rplat logout`")
    return idx, platform.meta, eps, _signed_in_member(spaces, how, platform.meta)


def _signed_in_member(spaces: list[str], how: str, meta) -> str:
    """The signed-in caller's member id in the one workspace ``spaces`` names, read fresh, or ``_Refused``."""
    from rplat.api.auth import Access, Forbidden, NotFound
    from rplat.cli import login as login_cli
    from rplat.slots import AuthError

    token = login_cli.saved_token()
    if not token:
        raise _Refused(f"signed in ({how}) but no token can be read from it: run `rplat login` again or "
                       "`rplat logout`")
    if len(spaces) != 1:
        raise _Refused(f"the episodes are in several workspaces {spaces}: decide each workspace's on its own")
    try:
        access = Access(meta, login_cli._login(), cache_s=0)
        return access.authorize(token, spaces[0], "workspace:read", fresh=True).member_id
    except RuntimeError as e:
        raise _Refused(f"signed in ({how}) but who you are cannot be checked: {e}") from None
    except AuthError:
        raise _Refused("your sign-in is not valid any more: run `rplat login`") from None
    except (NotFound, Forbidden):
        raise _Refused(f"you are not a member of workspace {spaces[0]}: only a member there holding rights:decide "
                       "(an Admin) decides a licence there") from None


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
            typer.echo(str(e), err=True)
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
