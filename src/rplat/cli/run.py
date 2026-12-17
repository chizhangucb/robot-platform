"""`rplat run`: run a policy on a station for some episodes, into one recorded session.

  rplat run --station sim6 --policy scripted --episodes 3
  rplat run --station sim6 --checkpoint ck_... --episodes 10
  rplat run --station sim6 --episodes 10        # the station's promoted checkpoint (rplat promotion)

Only simulated stations exist today (real arms come later). The policy is the scripted baseline, a trained
checkpoint (A10), or with neither given the station's promoted checkpoint (A11), never a fallback: a station with
no runnable promoted checkpoint refuses the start (exit 2 naming why). A trained checkpoint starts only after its
artifact, norm stats, execution settings and a latency result on this host are verified (exit 2 naming why). A station never enrolled is enrolled on first use; a station that fails
its check does not move (exit 1). The loop rate is the station's ``control_hz`` (set it in the station config).
``--sim-time`` runs the loop in sim time, as fast as the simulator answers: the same seeds give the same episodes
whatever the link's delay (a station on a remote Isaac server, ``--config .../sim6-isaac.yaml``).
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)
POLICIES = ("scripted",)


def _source(r) -> str:
    return f"promoted, {r.promotion_id}" if r.selected_by == "promotion" else "given"


def _text(r) -> str:
    j = r.jitter.get("lateness_ms", {})
    lines = [f"session {r.session_id}  station {r.station_id}  snapshot {r.snapshot_id}",
             f"  file {r.path}  ({r.file_state})",
             f"  checkpoint {r.checkpoint_id} ({_source(r)})  {r.rate_hz:g} Hz  lateness p50 {j.get('p50', 0):.3f} ms  "
             f"p99 {j.get('p99', 0):.3f} ms  max {j.get('max', 0):.3f} ms"]
    if r.enrolled:
        lines.append("  station enrolled on first use")
    for e in r.episodes:
        flags = "  ".join(f"{k} {v}" for k, v in sorted(e.flags.items())) or "no flags"
        lines.append(f"  #{e.index} {e.episode_id}  {e.end_reason}  {e.outcome}  {e.ticks} ticks "
                     f"({e.home_ticks} home)  {flags}")
    if r.blob_problem:
        lines.append(f"  not in the blob store: {r.blob_problem}")
    if r.stopped:
        lines.append(f"  stopped: {r.stopped}")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    @app.command("run")
    def run(ctx: typer.Context,
            station: str = typer.Option(..., "--station", help=f"Which station: {', '.join(STATIONS)}."),
            policy: str = typer.Option(None, "--policy", help=f"Which policy: {', '.join(POLICIES)} (or give "
                                       "--checkpoint; neither runs the station's promoted checkpoint)."),
            checkpoint: str = typer.Option(None, "--checkpoint", help="A trained checkpoint id (ck_...) to run."),
            episodes: int = typer.Option(1, "--episodes", "-n", min=1, help="How many episodes."),
            config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for `rplat station`."),
            workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
            seed: int = typer.Option(0, "--seed", help="Initial condition seed of the first episode; +1 each."),
            episode_s: float = typer.Option(12.0, "--episode-s", min=0.1, help="Seconds of policy control per episode."),
            steps_per_call: int = typer.Option(None, "--steps-per-call", min=1,
                                               help="Chunk rows run per policy call (scripted default 5; a checkpoint "
                                                    "runs its own)."),
            horizon: int = typer.Option(None, "--horizon", min=2,
                                        help="Rows per chunk (scripted default 10; a checkpoint has its own)."),
            sim_time: bool = typer.Option(False, "--sim-time",
                                          help="Run in sim time: each tick waits for the simulator, so a slow link "
                                               "(a remote Isaac server) slows the run and never changes it."),
            as_json: bool = JsonOption) -> None:
        """Run POLICY on STATION for some episodes, recorded as one session (indexed, with the station snapshot)."""
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.executor import LoadRefused
        from rplat.station.loop import (SensorsFailed, SessionInterrupted, StationBlocked, run_sim_session,
                                        with_notes)
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if station not in STATIONS:
            raise typer.BadParameter(f"unknown station {station!r}; known: {', '.join(STATIONS)}",
                                     param_hint="--station")
        if checkpoint is None and policy is not None and policy not in POLICIES:
            raise typer.BadParameter(f"unknown policy {policy!r}; known: {', '.join(POLICIES)} (a trained policy, A10, "
                                     "runs from --checkpoint)", param_hint="--policy")
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)  # before anything is created or written
            wiring = load_wiring(config)
            platform = Platform(Config.load())
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        try:
            r = run_sim_session(platform, wiring, episodes=episodes, workspace_id=workspace or LOCAL_WORKSPACE_ID,
                                policy_name=policy, seed=seed, episode_s=episode_s, steps_per_call=steps_per_call,
                                horizon=horizon, allow_fakes=cfg.allow_fakes, checkpoint_id=checkpoint,
                                sim_time=sim_time, threaded=not sim_time)
        except SessionInterrupted as e:  # Ctrl-C: the session is ended first; say what state its file is in
            emit(e.result.to_dict(), wants_json(ctx, as_json), _text(e.result))
            typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}", err=True)
            raise typer.Exit(130) from None
        except StationBlocked as e:
            typer.echo(f"station check did not pass, nothing moved:\n{with_notes(e)}", err=True)
            raise typer.Exit(1) from None
        except SensorsFailed as e:
            typer.echo(f"stopped, the station's sensors failed: {with_notes(e)}", err=True)
            raise typer.Exit(1) from None
        except (LoadRefused, ConfigError, ValueError) as e:
            typer.echo(with_notes(e), err=True)
            raise typer.Exit(2) from None
        emit(r.to_dict(), wants_json(ctx, as_json), _text(r))
        if r.stopped:
            raise typer.Exit(1)
