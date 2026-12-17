"""`rplat collect`: collect episodes with a teleop device into one recorded session, labelled, with a coverage map.

  rplat collect --station sim6 --teleop scripted_expert -n 20
  rplat collect --station sim6 --teleop sim_leader --leader-path leader.yaml -n 5
  rplat collect --station sim6 --teleop sim_leader --leader-scripted -n 5

The sim leader follows a path a person's hand would: ``--leader-path`` (a YAML file stating units, joints, speed and
waypoints) or ``--leader-scripted`` (the station arm's own scripted ball into tray path). It needs exactly one:
without a path it would only hold still, so the command refuses by name (exit 2) before anything is recorded.

Hands free: it runs every episode without waiting for anyone, labels each committed episode afterwards (its outcome
from the simulator, ``teleop:<device>`` and any ``--label``) and prints where the episodes started. Every command goes
through System 0 and the control loop, as for `rplat run`. A station that fails its check does not move (exit 1).

Stops: Ctrl-C, SIGTERM and SIGHUP all latch System 0 first, then end the run with its session sealed and indexed
(exit 130, or 128 + the signal). A stop during the command's own imports waits for them and exits with one line.
"""
from __future__ import annotations

import contextlib
from pathlib import Path

import typer

from rplat import stop_signals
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
    if r.blob_problem:
        lines.append(f"  not in the blob store: {r.blob_problem}")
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
                leader_path: Path = typer.Option(None, "--leader-path", help="sim_leader only: the path it follows, "
                                                 "a YAML file with units (rad), joints, speed and waypoints."),
                leader_scripted: bool = typer.Option(False, "--leader-scripted", help="sim_leader only: follow the "
                                                     "station arm's scripted ball into tray path."),
                as_json: bool = JsonOption) -> None:
        """Collect episodes on STATION with TELEOP, recorded as one session: labelled, indexed, with coverage."""
        # SIGTERM and SIGHUP stop the run like a Ctrl-C (sealed and indexed), and the stop handler is in place for
        # the whole command: every thread it starts leaves stop signals to the stop thread
        with stop_signals.as_interrupt(), stop_signals.watching():
            try:
                with stop_signals.held():  # a stop here lands after the imports, never inside a C module's init
                    _imports()
            except KeyboardInterrupt as e:
                typer.echo("interrupted before the run started: nothing was recorded", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
            _collect(ctx, station, teleop, episodes, config, workspace, seed, episode_s, placement, grid, stall_s,
                     sim_time, label, as_json, leader_path, leader_scripted)


def _imports() -> None:
    """What the run imports before its first arm write, native modules included (MuJoCo, Pillow): held, so a stop
    lands after them, never inside a module's init."""
    import PIL.Image  # noqa: F401

    import rplat.config  # noqa: F401
    import rplat.platform  # noqa: F401
    import rplat.station.collect  # noqa: F401
    import rplat.station.coverage  # noqa: F401
    import rplat.station.discovery  # noqa: F401
    import rplat.station.executor  # noqa: F401
    import rplat.station.loop  # noqa: F401
    import rplat.station.snapshot  # noqa: F401
    from rplat.adapters.robot import sim6

    with contextlib.suppress(ImportError):  # no MuJoCo: the station check names it
        sim6.load_engine()


def _leader_path(teleop: str, leader_path: Path | None, leader_scripted: bool) -> dict | None:
    """The sim leader's path from the command line: the file's ``SimLeader`` arguments, ``{}`` for the station arm's
    scripted path (resolved once the station config is read), or None for any other teleop device. Exactly one
    source with ``sim_leader``, none with anything else; every other case is a usage error that names it."""
    from rplat.adapters.teleop.sim_leader import read_path

    if teleop != "sim_leader":
        if leader_path is not None or leader_scripted:
            raise typer.BadParameter(f"only --teleop sim_leader follows a path; {teleop!r} does not take one",
                                     param_hint="--leader-path/--leader-scripted")
        return None
    if leader_path is not None and leader_scripted:
        raise typer.BadParameter("give one path for the sim leader, not both", param_hint="--leader-path/--leader-scripted")
    if leader_path is None and not leader_scripted:
        raise typer.BadParameter("--teleop sim_leader needs a path to follow: --leader-path FILE or --leader-scripted. "
                                 "Without one it holds still and every episode fails; nothing was recorded",
                                 param_hint="--leader-path/--leader-scripted")
    if leader_scripted:
        return {}
    try:
        text = Path(leader_path).read_bytes().decode("utf-8")  # read once: the bytes parsed are the bytes used
    except (OSError, UnicodeError) as e:
        raise typer.BadParameter(f"{leader_path}: cannot read the leader path: {type(e).__name__}: "
                                 f"{getattr(e, 'strerror', None) or e}", param_hint="--leader-path") from None
    try:
        return read_path(text)
    except ValueError as e:
        raise typer.BadParameter(f"{leader_path}: {e}", param_hint="--leader-path") from None


def _leader_for(leader: dict | None, wiring) -> dict | None:
    """The sim leader's path checked against the arm the station config names, before the station is touched:
    ``{}`` (``--leader-scripted``) becomes that arm's own scripted path, and a file's joints must be that arm's
    joints by name. Refused (``ConfigError``) when the arm states no joints or no scripted path, or they differ."""
    from rplat import slots
    from rplat.config import ConfigError
    from rplat.improve.round import device_kwargs

    if leader is None:
        return None
    cls = slots.adapters("robot").get(getattr(wiring, "robot", None))
    if leader == {}:
        found = device_kwargs("sim_leader", wiring)
        if found is None:
            raise ConfigError(f"--leader-scripted: robot {getattr(wiring, 'robot', None)!r} states no scripted path; "
                              "give --leader-path")
        return found
    joints = tuple(getattr(cls, "JOINTS", None) or ())
    if not joints:
        raise ConfigError(f"--leader-path: robot {getattr(wiring, 'robot', None)!r} states no joints to match the "
                          "leader path's joints against; nothing was recorded")
    if set(leader["joints"]) != set(joints):
        raise ConfigError(f"--leader-path: the path names joints {list(leader['joints'])}, the arm's joints are "
                          f"{list(joints)}; joints are matched by name only, nothing was recorded")
    return leader


def _collect(ctx, station, teleop, episodes, config, workspace, seed, episode_s, placement, grid, stall_s, sim_time,
             label, as_json, leader_path=None, leader_scripted=False) -> None:
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.station.collect import PLACEMENTS, collect_sim_session
    from rplat.station.coverage import SIM6_BALL_GRID, Grid
    from rplat.station.discovery import load_wiring, require_allowed
    from rplat.station.executor import LoadRefused
    from rplat.station.loop import SensorsFailed, SessionInterrupted, StationBlocked, with_notes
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
    leader = _leader_path(teleop, leader_path, leader_scripted)  # before anything is created or written
    try:
        cfg = Config.load(create_home=False)
        require_allowed("robot", "sim6", cfg.allow_fakes)  # before anything is created or written
        require_allowed("teleop", teleop, cfg.allow_fakes)
        wiring = load_wiring(config)
        leader = _leader_for(leader, wiring)  # still before anything is created or written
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
                                device_kwargs={"keys": keys} if keys else leader)
    except SessionInterrupted as e:  # a stop signal: the session is ended first; say what state its file is in
        emit(e.result.to_dict(), wants_json(ctx, as_json), _text(e.result))
        typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    except KeyboardInterrupt as e:  # before the session existed (station check, setup): nothing to seal
        typer.echo(f"interrupted before the session started: {type(e).__name__}: {with_notes(e)}".rstrip(": "),
                   err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    except StationBlocked as e:
        typer.echo(f"station check did not pass, nothing moved:\n{with_notes(e)}", err=True)
        raise typer.Exit(1) from None
    except SensorsFailed as e:
        typer.echo(f"stopped, the station's sensors failed: {with_notes(e)}", err=True)
        raise typer.Exit(1) from None
    except (LoadRefused, ConfigError, ValueError) as e:
        typer.echo(with_notes(e), err=True)
        raise typer.Exit(2) from None
    except Exception as e:
        if not stop_signals.interrupted(e):
            raise
        # a stop that landed inside a lazy import came back as that import's error (``initialization failed``)
        typer.echo(f"interrupted: {type(e).__name__}: {with_notes(e)}", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    finally:
        if keys is not None:
            keys.close()
    emit(r.to_dict(), wants_json(ctx, as_json), _text(r))
    if r.stopped or r.gate_passed is False:
        raise typer.Exit(1)
