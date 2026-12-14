"""`rplat collect`: collect episodes with a teleop device into one recorded session, labelled, with a coverage map.

  rplat collect --station sim6 --teleop scripted_expert -n 20

Hands free: it runs every episode without waiting for anyone, labels each committed episode afterwards (its outcome
from the simulator, ``teleop:<device>`` and any ``--label``) and prints where the episodes started. Every command goes
through System 0 and the control loop, as for `rplat run`. A station that fails its check does not move (exit 1).
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)


def _text(r) -> str:
    j = r.jitter.get("lateness_ms", {})
    lines = [f"session {r.session_id}  station {r.station_id}  snapshot {r.snapshot_id}  teleop {r.teleop}",
             f"  file {r.path}  ({r.file_state})",
             f"  {r.committed} episodes committed  {r.rate_hz:g} Hz  lateness p50 {j.get('p50', 0):.3f} ms  "
             f"p99 {j.get('p99', 0):.3f} ms  max {j.get('max', 0):.3f} ms"]
    if r.enrolled:
        lines.append("  station enrolled on first use")
    if r.caught_up:
        lines.append(f"  indexed {len(r.caught_up)} sealed session(s) an interrupted run left: {', '.join(r.caught_up)}")
    lines += [f"  {line}" for line in r.catch_up_skipped]
    for e in r.episodes:
        labels = " ".join(f"{k}={v}" for k, v in r.labels.get(e.episode_id or "", []))
        lines.append(f"  #{e.index} {e.episode_id}  {e.end_reason}  {e.outcome}  {e.ticks} ticks  [{labels}]")
    lines.append(r.coverage_text)
    lines.append(f"  gate: {'PASS' if r.gate_passed else 'BLOCKED' if r.gate_passed is False else 'not run'}")
    if r.stopped:
        lines.append(f"  stopped: {r.stopped}")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    @app.command("collect")
    def collect(ctx: typer.Context,
                station: str = typer.Option(..., "--station", help=f"Which station: {', '.join(STATIONS)}."),
                teleop: str = typer.Option(..., "--teleop", help="Which teleop device: keyboard, scripted_expert, "
                                           "sim_leader (any registered teleop adapter)."),
                episodes: int = typer.Option(1, "--episodes", "-n", min=1, help="How many episodes."),
                config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for `rplat station`."),
                workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                seed: int = typer.Option(0, "--seed", help="Scene seed of the first episode; +1 each."),
                episode_s: float = typer.Option(10.0, "--episode-s", min=0.1, help="Seconds of teleop control per episode."),
                placement: str = typer.Option("seeded", "--placement", help="seeded: the seed draws the ball; spread: "
                                              "put it in the emptiest cells of the coverage grid."),
                grid: str = typer.Option("4x4", "--grid", help="Coverage grid, COLUMNSxROWS."),
                stall_s: float = typer.Option(0.5, "--stall-s", min=0.05, help="Seconds a teleop source may stay silent."),
                sim_time: bool = typer.Option(False, "--sim-time", hidden=True, help="Run in sim time, as fast as the "
                                              "machine (tests)."),
                label: list[str] = typer.Option([], "--label", help="A label added to every committed episode."),
                as_json: bool = JsonOption) -> None:
        """Collect episodes on STATION with TELEOP, recorded as one session: labelled, indexed, with coverage."""
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform
        from rplat.station.collect import PLACEMENTS, collect_sim_session
        from rplat.station.coverage import SIM6_BALL_GRID, Grid
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.executor import LoadRefused
        from rplat.station.loop import SessionInterrupted, StationBlocked
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if station not in STATIONS:
            raise typer.BadParameter(f"unknown station {station!r}; known: {', '.join(STATIONS)}",
                                     param_hint="--station")
        if placement not in PLACEMENTS:
            raise typer.BadParameter(f"known: {', '.join(PLACEMENTS)}", param_hint="--placement")
        try:
            g = Grid.parse(grid, SIM6_BALL_GRID)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="--grid") from None
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)  # before anything is created or written
            require_allowed("teleop", teleop, cfg.allow_fakes)
            wiring = load_wiring(config)
            platform = Platform(Config.load())
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        keys = None
        if teleop == "keyboard":
            from rplat.adapters.teleop.keyboard import TerminalKeys

            keys = TerminalKeys()
        try:
            if keys is not None:
                keys.open()
            r = collect_sim_session(platform, wiring, teleop=teleop, episodes=episodes,
                                    workspace_id=workspace or LOCAL_WORKSPACE_ID, seed=seed, episode_s=episode_s,
                                    placement=placement, grid=g, tags=tuple(label), stall_s=stall_s,
                                    allow_fakes=cfg.allow_fakes, sim_time=sim_time, threaded=not sim_time,
                                    device_kwargs={"keys": keys} if keys else None)
        except SessionInterrupted as e:  # Ctrl-C: the session is sealed and indexed first; say where it is
            emit(e.result.to_dict(), wants_json(ctx, as_json), _text(e.result))
            typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}", err=True)
            raise typer.Exit(130) from None
        except StationBlocked as e:
            typer.echo(f"station check did not pass, nothing moved:\n{e}", err=True)
            raise typer.Exit(1) from None
        except (LoadRefused, ConfigError, ValueError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        finally:
            if keys is not None:
                keys.close()
        emit(r.to_dict(), wants_json(ctx, as_json), _text(r))
        if r.stopped or r.gate_passed is False:
            raise typer.Exit(1)
