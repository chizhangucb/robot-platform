"""`rplat rollout`: move a checkpoint across a fleet in stages, canary first, with automatic rollback on regression.

  rplat rollout start ck_... --template t                 every station of t's fleet; stages 1, 2, 4, ...
  rplat rollout start ck_... -t t --canary t-03 --stages 1,3,6
  rplat rollout status [ro_...]                           one rollout station by station, or every rollout
  rplat rollout resume ro_...                             finish an interrupted or held rollout (one rolling
                                                          back is only rolled back)
  rplat rollout abort ro_...                              take the checkpoint back off every station it reached
                                                          (again, for stations a rollback could not bring back)

Who acts is never named on the command line: the signed-in member (``rplat login``), or with nobody signed in on a
plain local home its local owner, in the local workspace only. Only a person whose roles grant the rollout
permission may (``rplat.fleet.rollout.PERMISSION``). Each station's regression check follows the ``regression``
section of the improve settings (``<home>/improve.yaml``), read once at start and kept with the rollout.

Exit codes, the same for start, resume and abort: 0 done (or, for status, read), 1 held or a station could not be
restored, 2 refused before anything changed, 3 rolled back (a regression was caught, or an abort, and the checkpoint
is off every station it reached).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json


def _fail(msg: str, code: int = 2) -> None:
    typer.echo(f"refused: {msg}", err=True)
    raise typer.Exit(code)


def _open(workspace: str | None) -> tuple[Any, str, bool]:
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.schema import is_id
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    ws = workspace or LOCAL_WORKSPACE_ID
    if not is_id(ws, "ws"):
        raise typer.BadParameter(f"{ws!r} is not a workspace id (ws_...)", param_hint="--workspace")
    try:
        cfg = Config.load(create_home=False)
    except ConfigError as e:
        _fail(str(e))
    if not cfg.home.is_dir():
        _fail(f"{cfg.home} holds no platform yet: nothing to roll out")
    return Platform(cfg), ws, cfg.allow_fakes


def _who(platform: Any, ws: str) -> str:
    """The member acting: the signed-in one in ``ws`` (read fresh), or the local owner of a plain local home with no
    login state at all. Unclear login state is refused, never read as nobody signed in."""
    from rplat.api.local_owner import SIGNED_IN, LocalOwnerRefused, current_decider, login_state
    from rplat.data.index import Index

    how = login_state(platform.home)
    if how and how not in SIGNED_IN:
        _fail(f"login state is unclear ({how}): it never means nobody is signed in; run `rplat login` again or "
              "`rplat logout`")
    if how:
        from rplat.api.auth import Access, Forbidden, NotFound
        from rplat.cli import login as login_cli

        token = login_cli.saved_token()
        if not token:
            _fail(f"signed in ({how}) but no token can be read from it: run `rplat login` again or `rplat logout`")
        try:
            return Access(platform.meta, login_cli._login(), cache_s=0).authorize(
                token, ws, "workspace:read", fresh=True).member_id
        except (Forbidden, NotFound) as e:
            _fail(f"the signed-in login is not a member of {ws}: {e}")
        except Exception as e:  # noqa: BLE001 (a login that cannot be checked is nobody, refused by name)
            _fail(f"the signed-in login cannot be checked: {type(e).__name__}: {e}")
    try:
        with Index(platform.home / "index").locked():
            member, _ = current_decider(platform.home / "index", ws, platform.meta)
    except LocalOwnerRefused as e:
        _fail(f"nobody is signed in, and the local owner cannot act here: {e}")
    return member


def _stages(text: str | None) -> list[int] | None:
    if text is None:
        return None
    try:
        out = [int(x) for x in text.split(",")]
    except ValueError:
        raise typer.BadParameter(f"{text!r}: give stage sizes as whole numbers, comma separated (1,2,4,3)",
                                 param_hint="--stages") from None
    return out


def _text(rep: Any) -> str:
    unfinished = rep.status in ("planned", "in_progress", "halted")
    if rep.running is None or not unfinished:
        note = ""
    elif rep.running:
        note = "  [a run holds it now]"
    elif rep.rolling_back:  # an abort or rollback stopped part way: it is only ever finished, never advanced
        note = (f"  [ROLLING BACK, interrupted: no run holds it; `rplat rollout abort {rep.rollout_id}` finishes "
                "taking the checkpoint back off every station it reached]")
    elif rep.status == "in_progress":
        note = "  [no run holds it: interrupted, resume it]"
    else:
        note = ""
    lines = [f"rollout {rep.rollout_id} of {rep.checkpoint_id}: {rep.status.upper()} (stage {rep.current_stage + 1} "
             f"of {len(rep.stages)})" + note]
    if rep.started:
        lines.append(f"  started by {rep.started.get('started_by')} at {rep.started.get('at')}, canary "
                     f"{rep.started.get('canary_name')} ({rep.started.get('canary')})")
    for k, stage in enumerate(rep.stages):
        lines.append(f"  stage {k + 1}" + (" (canary)" if k == 0 else ""))
        for s in stage:
            why = ""
            if s["comparison_id"]:
                why = (f"  check {s['check_event_id']} comparison {s['comparison_id']}: baseline {s['p_baseline']}, "
                       f"candidate {s['p_candidate']}, drop {s['drop']} (max {s['max_drop']})")
            lines.append(f"    {s['station']:10} {s['state']:9} runs {s['runs'] or 'NOTHING: ' + str(s['runs_problem'])}"
                         + why)
    lines += [f"  {r}" for r in rep.reasons]
    lines += [f"  NOT RESTORED: {r}" for r in rep.not_restored]
    if rep.not_restored and rep.status == "rolled_back":
        lines.append(f"  `rplat rollout abort {rep.rollout_id}` tries those stations again once the cause is fixed; "
                     "a station a person moved on stays as they left it")
    return "\n".join(lines)


def _exit(rep: Any) -> None:
    if rep.not_restored:
        raise typer.Exit(1)
    if rep.status == "rolled_back":
        raise typer.Exit(3)
    if rep.status != "done":
        raise typer.Exit(1)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Move a checkpoint across a fleet in stages, canary first, rolled back on regression.",
                      no_args_is_help=True)
    Workspace = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")

    @grp.command("start")
    def start_cmd(ctx: typer.Context, checkpoint: str = typer.Argument(..., help="Checkpoint id (ck_...)."),
                  template: str = typer.Option(..., "--template", "-t", help="The fleet's template, name or id."),
                  station: list[str] = typer.Option([], "--station", help="Only these stations of the fleet "
                                                    "(default: all)."),
                  canary: str = typer.Option(None, "--canary", help="The first station (default: the first by "
                                             "name)."),
                  stages: str = typer.Option(None, "--stages", help="Stage sizes, the canary's first: 1,2,4,3 "
                                             "(default: 1 then doubling)."),
                  settings: Path = typer.Option(None, "--settings", help="Improve settings with the regression "
                                                "rule (default: <home>/improve.yaml)."),
                  workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Record a rollout of CHECKPOINT over a fleet and run it: each stage is promoted and checked before the next
        starts; a regression is restored and the checkpoint comes back off every station it reached."""
        from rplat.fleet import rollout as ro
        from rplat.fleet.template import TemplateError, find_template
        from rplat.improve.promote import RegressionRule

        sizes = _stages(stages)
        platform, ws, allow = _open(workspace)
        member = _who(platform, ws)
        try:
            t = find_template(platform.meta, ws, template)
        except TemplateError as e:
            _fail(str(e))
        rule = RegressionRule.load(platform.home, settings)
        try:
            rec = ro.start(platform, checkpoint, workspace_id=ws, member_id=member, template=t, rule=rule,
                           stations=station or None, stages=sizes, canary=canary, allow_fakes=allow)
        except ro.RolloutRefused as e:
            _fail("rollout not started:\n" + "\n".join(f"  {r}" for r in e.reasons))
        typer.echo(f"rollout {rec.id} recorded: {len(rec.station_ids)} stations in {len(rec.stages)} stages", err=True)
        _run(ctx, platform, rec.id, ws, member, allow, as_json)

    def _run(ctx: typer.Context, platform: Any, ro_id: str, ws: str, member: str, allow: bool, as_json: bool) -> None:
        import os
        import time

        from rplat.fleet import rollout as ro

        load0, t0 = list(os.getloadavg()), time.perf_counter()
        try:
            rep = ro.advance(platform, ro_id, workspace_id=ws, member_id=member, allow_fakes=allow)
        except ro.RolloutRefused as e:
            _fail("\n".join(e.reasons))
        secs = time.perf_counter() - t0
        timing = {"seconds": round(secs, 3), "load_before": load0, "load_after": list(os.getloadavg())}
        emit(rep.to_dict() | {"timing": timing}, wants_json(ctx, as_json),
             _text(rep) + f"\n  {secs:.1f} s (load average {load0[0]:.2f} before, {os.getloadavg()[0]:.2f} after)")
        _exit(rep)

    @grp.command("resume")
    def resume_cmd(ctx: typer.Context, rollout: str = typer.Argument(..., help="Rollout id (ro_...)."),
                   workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Finish an interrupted rollout, or run a held stage again, from its records."""
        platform, ws, allow = _open(workspace)
        _run(ctx, platform, rollout, ws, _who(platform, ws), allow, as_json)

    @grp.command("abort")
    def abort_cmd(ctx: typer.Context, rollout: str = typer.Argument(..., help="Rollout id (ro_...)."),
                  reason: str = typer.Option("", "--reason", help="Why, recorded with it."),
                  workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """End an unfinished rollout: the checkpoint comes back off every station it reached."""
        from rplat.fleet import rollout as ro

        platform, ws, allow = _open(workspace)
        member = _who(platform, ws)
        try:
            rep = ro.abort(platform, rollout, workspace_id=ws, member_id=member, allow_fakes=allow, reason=reason)
        except ro.RolloutRefused as e:
            _fail("\n".join(e.reasons))
        emit(rep.to_dict(), wants_json(ctx, as_json), _text(rep))
        _exit(rep)  # what happened, as resume says it: 3 rolled back, 1 a station not brought back

    @grp.command("status")
    def status_cmd(ctx: typer.Context, rollout: str = typer.Argument(None, help="Rollout id (ro_...); none: list "
                                                                      "every rollout."),
                   workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Where a rollout stands, station by station, read from its records and the stations' promotion
        histories; with no id, every rollout of the workspace."""
        from rplat.fleet import rollout as ro

        platform, ws, _ = _open(workspace)
        if rollout is None:
            rows = [{"rollout_id": r.id, "checkpoint_id": r.checkpoint_id, "status": r.status,
                     "current_stage": r.current_stage, "stages": len(r.stages), "stations": len(r.station_ids),
                     "created_at": r.created_at.isoformat()} for r in ro.rollouts(platform.meta, ws)]
            emit({"rollouts": rows}, wants_json(ctx, as_json), "\n".join(
                [f"{len(rows)} rollouts in {ws}"] + [f"  {r['rollout_id']}  {r['checkpoint_id']}  {r['status']:11} "
                                                     f"stage {r['current_stage'] + 1}/{r['stages']}  "
                                                     f"{r['stations']} stations" for r in rows]))
            return
        try:
            rep = ro.status(platform, rollout, workspace_id=ws)
        except ro.RolloutRefused as e:
            _fail("\n".join(e.reasons), 1)
        emit(rep.to_dict(), wants_json(ctx, as_json), _text(rep))

    app.add_typer(grp, name="rollout")
