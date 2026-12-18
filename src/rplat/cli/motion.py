"""`rplat motion`: motion an agent wrote, as a reviewed, hashed artifact bound to a station and its calibration.

  rplat motion submit motion.json --station sim6     the agent: its cell key in RPLAT_AGENT_KEY (R1 or above)
  rplat motion review <sha256>                       a person reads exactly the stored bytes
  rplat motion review <sha256> --approve             ... and approves them (or --reject)
  rplat motion run <sha256> --station sim6           a reviewed artifact, through System 0, as one recorded session
  rplat motion show <sha256>                         the artifact and its reviews

An artifact is named by the sha256 of its bytes. Submit dry-runs the motion and stores nothing unless it passes. A
review is of those bytes: who reviews is never named on the command line (the signed-in member, or with nobody signed
in on a plain local home its local owner), and a shell holding an agent key cannot review. A run reads the bytes once,
refuses them unless exactly they were approved, checks the binding against the station's calibration now, dry-runs
again, and only then runs on the cell's own path. See ``rplat.agent.motion``.

Exit codes: 0 done (a run: the motion ran to its end); 1 a run that started but did not finish (stopped, or the motion
did not complete); 2 refused, nothing stored or moved; 130 (or 128 + the signal) interrupted.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json


def _fail(msg: str, code: int = 2) -> None:
    from rplat.agent.fence import flat

    typer.echo(f"refused: {flat(msg)}", err=True)
    raise typer.Exit(code)


def _open(config: Path | None, station: str | None, workspace: str | None) -> tuple[Any, Any, str, bool]:
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.schema import is_id
    from rplat.station.discovery import load_wiring
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    ws = workspace or LOCAL_WORKSPACE_ID
    if not is_id(ws, "ws"):
        raise typer.BadParameter(f"{ws!r} is not a workspace id (ws_...)", param_hint="--workspace")
    try:
        cfg = Config.load(create_home=False)
        wiring = load_wiring(config)
    except ConfigError as e:
        _fail(str(e))
    if not cfg.home.is_dir():
        _fail(f"{cfg.home} holds no platform yet: no station to bind motion to")
    if station is not None and wiring.station != station:
        _fail(f"the station config is for {wiring.station!r}, not {station!r}")
    return Platform(cfg), wiring, ws, cfg.allow_fakes


def _who(platform: Any, ws: str) -> str:
    from rplat.cli.rollout import _who as who  # one reader of who is acting: the signed-in member or the local owner

    return who(platform, ws)


def _timing(t0: float, l0: tuple[float, ...]) -> dict[str, Any]:
    return {"wall_seconds": round(time.perf_counter() - t0, 3), "load_before": round(l0[0], 2),
            "load_after": round(os.getloadavg()[0], 2)}


def _submit_text(r: dict[str, Any]) -> str:
    from rplat.agent.dryrun import warning

    dr, b = r["dry_run"], r["binding"]
    return "\n".join([f"agent motion {r['sha256']}",
                      f"  station {r['station']} ({r['station_id']})  bound to snapshot {b['snapshot_id']}, "
                      f"calibration {b['calibration_digest'][:16]}",
                      f"  dry run passed: {dr['rows']} steps, {dr['seconds']} s on an arm that tracks exactly",
                      *([f"  {warning(dr)}"] if warning(dr) else []),
                      "  not reviewed: a person runs `rplat motion review <sha256>` before it can run"])


def _run_text(r: dict[str, Any]) -> str:
    lines = [f"agent motion {r['sha256']}  approved by {', '.join(r['approved_by']) or 'nobody'} (the final check, "
             "once System 0 armed)",
             f"  session {r['session_id']} ({r['file_state']})  episode {r['episode_id']}  {r['end_reason']}",
             f"  motion {'ran to its end' if r['completed'] else 'did not finish'}; steps: "
             + "; ".join(f"{s['skill']} {s['state']}" for s in r["steps"])]
    if r.get("stopped"):
        lines.append(f"  stopped: {r['stopped']}")
    if r.get("clamped_rows"):
        lines.append(f"  System 0 clamped {r['clamped_rows']} of the motion's rows (the arm lagged its path; the dry "
                     "run's arm tracks exactly)")
    if r.get("stopped_by_check"):
        lines.append(f"  stopped by the check at {r['stopped_by_check']['stage']}: {r['stopped_by_check']['reason']}")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Agent-authored motion: submit, review, run, show.", no_args_is_help=True)
    app.add_typer(grp, name="motion")

    @grp.command("submit")
    def submit_cmd(ctx: typer.Context, path: Path = typer.Argument(..., help="The motion (JSON) the agent wrote."),
                   station: str = typer.Option(..., "--station", help="The station the motion is for."),
                   config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                   workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                   as_json: bool = JsonOption) -> None:
        """Store an agent's motion as an artifact bound to the station and its calibration now, after a dry run.
        The agent's cell key is read from RPLAT_AGENT_KEY, never from the command line."""
        from rplat.agent.motion import AGENT_KEY_ENV, MotionRefused, submit

        platform, wiring, ws, allow = _open(config, station, workspace)
        try:
            data = path.read_bytes()
        except OSError as e:
            _fail(f"cannot read {path}: {type(e).__name__}")
        t0, l0 = time.perf_counter(), os.getloadavg()
        try:
            r = submit(platform, wiring, data, key=os.environ.get(AGENT_KEY_ENV), workspace_id=ws, allow_fakes=allow)
        except MotionRefused as e:
            _fail(str(e))
        r["timing"] = _timing(t0, l0)
        emit(r, wants_json(ctx, as_json), _submit_text(r))

    @grp.command("review")
    def review_cmd(ctx: typer.Context, sha: str = typer.Argument(..., help="The artifact's sha256."),
                   approve: bool = typer.Option(False, "--approve", help="Approve exactly these bytes."),
                   reject: bool = typer.Option(False, "--reject", help="Reject exactly these bytes."),
                   workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                   as_json: bool = JsonOption) -> None:
        """Read an artifact's stored bytes (verified against its sha256) and, with --approve or --reject, record a
        person's decision on exactly them. Who decides is the signed-in member, or the local owner."""
        from rplat.agent.motion import AGENT_KEY_ENV, MotionRefused, render_artifact, review, show

        if approve and reject:
            _fail("give --approve or --reject, not both")
        platform, _, ws, _ = _open(None, None, workspace)
        try:
            shown_ = show(platform, sha, workspace_id=ws)
        except MotionRefused as e:
            _fail(str(e))
        if not (approve or reject):
            emit(shown_, wants_json(ctx, as_json), render_artifact(shown_) + "\n  (read only: --approve or --reject "
                                                                              "to decide)")
            return
        if AGENT_KEY_ENV in os.environ:  # before anything else: an agent never reaches the reviewer lookup
            try:
                review(platform, sha, member_id=None, workspace_id=ws, approve=approve)
            except MotionRefused as e:
                _fail(str(e))
        member = _who(platform, ws)
        try:
            r = review(platform, sha, member_id=member, workspace_id=ws, approve=approve)
        except MotionRefused as e:
            _fail(str(e))
        emit({**shown_, **r}, wants_json(ctx, as_json),
             render_artifact({**shown_, "reviews": r["reviews"]}) + f"\n  {r['decision']} by {member}")

    @grp.command("run")
    def run_cmd(ctx: typer.Context, sha: str = typer.Argument(..., help="The artifact's sha256."),
                station: str = typer.Option(..., "--station", help="The station to run it on."),
                config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                seed: int = typer.Option(0, "--seed", help="Initial condition seed of the episode."),
                episode_s: float = typer.Option(None, "--episode-s", min=0.5, help="Seconds of control (default "
                                                "the cell's)."),
                as_json: bool = JsonOption) -> None:
        """Run a reviewed artifact on STATION as one recorded session: every command through System 0."""
        from rplat.agent.cell import RunRecordFailed
        from rplat.agent.motion import MotionRefused, run_motion
        from rplat.station.loop import SessionInterrupted

        platform, wiring, ws, allow = _open(config, station, workspace)
        t0, l0 = time.perf_counter(), os.getloadavg()
        with stop_signals.as_interrupt(), stop_signals.watching():
            try:
                out = run_motion(platform, wiring, sha, workspace_id=ws, allow_fakes=allow, episode_s=episode_s,
                                 seed=seed)
            except MotionRefused as e:
                _fail(f"{e}; nothing moved")
            except SessionInterrupted as e:
                typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
            except RunRecordFailed as e:
                typer.echo(f"stopped: {e}", err=True)
                raise typer.Exit(1) from None
            except KeyboardInterrupt as e:
                typer.echo(f"interrupted: {type(e).__name__}", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
        r = out.to_dict()
        r["timing"] = _timing(t0, l0)
        emit(r, wants_json(ctx, as_json), _run_text(r) + f"\n  wall time {r['timing']['wall_seconds']} s (load "
                                                          f"average {r['timing']['load_before']} before)")
        if not out.completed:
            raise typer.Exit(1)

    @grp.command("show")
    def show_cmd(ctx: typer.Context, sha: str = typer.Argument(..., help="The artifact's sha256."),
                 workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                 as_json: bool = JsonOption) -> None:
        """The artifact as its verified bytes say, with its reviews."""
        from rplat.agent.motion import MotionRefused, render_artifact, show

        platform, _, ws, _ = _open(None, None, workspace)
        try:
            r = show(platform, sha, workspace_id=ws)
        except MotionRefused as e:
            _fail(str(e))
        emit(r, wants_json(ctx, as_json), render_artifact(r))
