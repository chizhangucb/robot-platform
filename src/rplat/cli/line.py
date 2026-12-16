"""`rplat line run`: a station that waits for the line (C03).

  rplat line run --station sim6 --line fake --cycles 2 --simulate-line
  rplat line run --station sim6 --line modbus --line-config plc.yaml --cycles 100

Each cycle: wait for a rising cycle_start from the line, run one episode, raise done. Every signal is logged with
its time (meta events ``line_signal`` on the station, and the output). The changeover gate runs before anything
moves and again at every cycle start: an open, skipped or cancelled changeover, or one to another task, stops the
station (exit 1). ``--line-config`` is a YAML mapping of the adapter's settings (host, port, signals, ...).
``--simulate-line`` drives the line's side from this process too (fake PLC or a local test server; for proofs).
Only simulated stations exist today; a real line on a simulated station still needs a start token for its outputs.
Exit 0 when every cycle ran and finished, 1 when the station stopped early, was blocked or failed (named, never a
traceback), 2 on a bad argument, 128 + the signal on a stop signal (130 for Ctrl-C).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)


def _text(r: Any) -> str:
    s = r.session
    lines = [f"line session {s.session_id}  station {s.station_id}  cycles {r.cycles}", f"  file {s.path}"]
    for e in r.log:
        what = (f"{e['signal']} = {e['value']}" if e["kind"] == "signal" else
                f"motion started ({e['signal_to_motion_ms']:.2f} ms after cycle start seen)"
                if e["kind"] == "motion_started" and e.get("signal_to_motion_ms") is not None else
                f"{e['kind']}: {e.get('why', '')}")
        lines.append(f"  cycle {e['cycle']}  t {e['t_ns']} ns  wall {e['wall_ns']}  {what}")
    for ep in s.episodes:
        lines.append(f"  episode #{ep.index} {ep.episode_id}  {ep.end_reason}  {ep.outcome}")
    if r.signal_to_motion_ms():
        lines.append("  signal to motion start (line raised to System 0 armed): "
                     + ", ".join(f"{x:.2f} ms" for x in r.signal_to_motion_ms()))
    for k, v in (("ended", r.ended), ("stopped", s.stopped), ("line error", r.line_error)):
        if v:
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def _notes(e: BaseException) -> str:
    """The notes a run added to what ended it (where its session is, a line log not stored), one per line."""
    return "".join(f"\n  {n}" for n in getattr(e, "__notes__", ()))


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Stations on a production line: cycle start in, done out.", no_args_is_help=True)
    app.add_typer(grp, name="line")

    @grp.command("run")
    def run(ctx: typer.Context,
            station: str = typer.Option(..., "--station", help=f"Which station: {', '.join(STATIONS)}."),
            line: str = typer.Option(..., "--line", help="The line I/O adapter: fake, modbus, opcua, ..."),
            cycles: int = typer.Option(..., "--cycles", "-n", min=1, help="How many cycles to answer at most."),
            line_config: Path = typer.Option(None, "--line-config", help="The line adapter's settings (YAML)."),
            simulate_line: bool = typer.Option(False, "--simulate-line",
                                               help="Drive the line's side from this process too (needs inject)."),
            wait_s: float = typer.Option(60.0, "--wait-s", min=0.001, help="Seconds to wait for each cycle start."),
            episode_s: float = typer.Option(12.0, "--episode-s", min=0.1, help="Seconds of policy control per cycle."),
            policy: str = typer.Option(None, "--policy", help="scripted (or give --checkpoint)."),
            checkpoint: str = typer.Option(None, "--checkpoint", help="A trained checkpoint id (ck_...) to run."),
            config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for `rplat station`."),
            workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
            as_json: bool = JsonOption) -> None:
        """Run STATION on the line: each cycle start answered with one episode and a done."""
        from rplat import slots, stop_signals, yamlfile
        from rplat.config import Config, ConfigError
        from rplat.fleet.changeover import ChangeoverRefused
        from rplat.fleet.line import LineRefused, run_line_session
        from rplat.platform import Platform
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.executor import LoadRefused
        from rplat.station.loop import SessionInterrupted, StationBlocked
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if station not in STATIONS:
            raise typer.BadParameter(f"unknown station {station!r}; known: {', '.join(STATIONS)}",
                                     param_hint="--station")
        if policy is None and checkpoint is None:
            policy = "scripted"
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)
            require_allowed("line_io", line, cfg.allow_fakes)
            settings: Any = {}
            if line_config is not None:
                settings = yamlfile.load(line_config.read_text(encoding="utf-8")) or {}
                if not isinstance(settings, dict):
                    raise ConfigError(f"{line_config}: the line settings must be a mapping")
            wiring = load_wiring(config)
            platform = Platform(Config.load())
        except (ConfigError, OSError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        from rplat.slots import unmet

        missing = [unmet(r) for r in slots.adapters("line_io")[line].REQUIRES if r.startswith("pkg:") and unmet(r)]
        if missing:  # a hardware need is the operator's to meet; a missing package is refused here, by name
            typer.echo(f"line {line}: {'; '.join(missing)} (install the extra that has it)", err=True)
            raise typer.Exit(2)
        try:
            adapter = slots.create("line_io", line, **settings)
        except (TypeError, ValueError) as e:
            typer.echo(f"line {line}: {e}", err=True)
            raise typer.Exit(2) from None
        try:
            # SIGTERM and SIGHUP stop the run like a Ctrl-C (sealed, indexed, the line log stored), the station
            # waiting for the line included, and the stop handler is in place for the whole run
            with stop_signals.as_interrupt(), stop_signals.watching():
                r = run_line_session(platform, wiring, adapter, cycles=cycles,
                                     workspace_id=workspace or LOCAL_WORKSPACE_ID, wait_s=wait_s,
                                     allow_fakes=cfg.allow_fakes, simulate=simulate_line,
                                     policy_name=None if checkpoint else policy, checkpoint_id=checkpoint,
                                     episode_s=episode_s)
        except SessionInterrupted as e:
            # what else went wrong on the way out (a line log that could not be stored) is said too, by name
            why = f"\n  stopped: {e.result.stopped}" if e.result.stopped else ""
            typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}{why}{_notes(e)}", err=True)
            raise typer.Exit(stop_signals.exit_code(e)) from None
        except KeyboardInterrupt as e:  # before the session existed (station check, setup): nothing to seal
            typer.echo(f"interrupted before the session started: {type(e).__name__}{_notes(e)}", err=True)
            raise typer.Exit(stop_signals.exit_code(e)) from None
        except (ChangeoverRefused, StationBlocked) as e:
            typer.echo(f"station blocked, nothing moved:\n{e}", err=True)
            raise typer.Exit(1) from None
        except (LineRefused, LoadRefused, ConfigError, ConnectionError, ValueError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        except Exception as e:  # noqa: BLE001 (a failure inside the run, System 0's start included: said by name)
            if stop_signals.interrupted(e):  # a stop that landed inside a lazy import came back as that import's error
                typer.echo(f"interrupted: {type(e).__name__}: {e}{_notes(e)}", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
            typer.echo(f"station stopped: {type(e).__name__}: {e}{_notes(e)}", err=True)
            raise typer.Exit(1) from None
        emit(r.to_dict(), wants_json(ctx, as_json), _text(r))
        ok = (r.cycles == cycles and not r.ended and not r.session.stopped and not r.line_error
              and all(e.end_reason == "finished" for e in r.session.episodes))
        if not ok:
            raise typer.Exit(1)
