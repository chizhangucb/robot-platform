"""`rplat rescue`: stations waiting for a person, and a monitored sim station that asks for one.

  rplat rescue queue                      # stations waiting for a person, most urgent first
  rplat rescue queue --all                # also the claimed ones and the last closed requests
  rplat rescue resolve sim6-b --by pat --how "cleared the jam"   # [--request ev_...] that request only
  rplat rescue run --name sim6-b --stuck-after 2   # a sim station with its monitors on, a stuck arm seeded
  rplat rescue run --name sim6-b --stuck-after 2 --console --episode-s 120   # a person rescues it from the console

Exit codes: 0 done, 1 the run stopped early or a request was refused, 2 bad input.
"""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def _queue(workspace: str | None):
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.rescue.queue import RescueQueue
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    platform = Platform(Config.load())
    return platform, RescueQueue(platform.meta, workspace or LOCAL_WORKSPACE_ID)


def _station_id(platform, workspace: str, station: str) -> str:
    """A station id as given, or the id of the station with that name in the workspace. Unknown or two: refused."""
    from rplat.schema import Station

    if station.startswith("sta_"):
        return station
    found = [s for s in platform.meta.find(Station, name=station) if s.workspace_id == workspace]
    if len(found) != 1:
        raise typer.BadParameter(f"{len(found)} stations named {station!r} in {workspace}: give the station id",
                                 param_hint="STATION")
    return found[0].id


def _queue_text(rows: list[dict], closed: list[dict] | None) -> str:
    if not rows:
        lines = ["no station is waiting for a person"]
    else:
        lines = [f"{len([r for r in rows if r['state'] == 'waiting'])} waiting, "
                 f"{len([r for r in rows if r['state'] == 'claimed'])} claimed (most urgent first)"]
        for i, r in enumerate(rows, 1):
            who = f"  claimed by {r['claimed_by']}" if r["state"] == "claimed" else ""
            lines.append(f"  {i}. {r['station']} ({r['station_id']})  {r['rung']}  waiting {r['waited_s']:.1f} s"
                         f"{who}\n     {r['cause']}")
    if closed is not None:
        lines.append(f"last {len(closed)} closed")
        for h in closed:
            lines.append(f"  {h['station']}  {h['rung']}  resolved by {h['resolved_by']}: {h['how']}")
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Stations waiting for a person: the rescue queue.", no_args_is_help=True)

    @grp.command("queue")
    def queue_(ctx: typer.Context, show_all: bool = typer.Option(False, "--all", help="Also claimed stations and "
                                                                 "the last closed requests."),
               workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
               as_json: bool = JsonOption) -> None:
        """List the stations waiting for a person, most urgent first (higher rung, then longest wait)."""
        from rplat.rescue.queue import QueueRefused, describe

        platform, q = _queue(workspace)
        try:
            entries = q.open() if show_all else q.waiting()
            closed = q.history()[:10] if show_all else None
        except QueueRefused as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        now = time.time_ns()
        rows = [describe(e, now) for e in entries]
        data = {"workspace_id": q.workspace_id, "waiting": rows} if not show_all else \
            {"workspace_id": q.workspace_id, "open": rows, "closed": closed}
        emit(data, wants_json(ctx, as_json), _queue_text(rows, closed))

    @grp.command("resolve")
    def resolve(ctx: typer.Context, station: str = typer.Argument(..., help="Station id (sta_...) or name."),
                by: str = typer.Option(..., "--by", help="Who resolved it (a member id or name)."),
                how: str = typer.Option(..., "--how", help="What was done, in plain words."),
                request: str = typer.Option(None, "--request", help="The request id (ev_...) to close, as `rplat "
                                            "rescue queue --json` lists it (default: the one open now)."),
                workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                as_json: bool = JsonOption) -> None:
        """Close a station's request: claim it (if nobody else has) and resolve it. Only that request: if it was
        closed or another took its place meanwhile, nothing is changed and the command says so."""
        from rplat.rescue.queue import QueueRefused

        platform, q = _queue(workspace)
        sid = _station_id(platform, q.workspace_id, station)
        try:
            if request is None:  # read once, here: the write below acts on this request only
                cur = q.current(sid)
                if cur is None:
                    raise QueueRefused(f"station {sid} has no open request")
                request = cur.request_id
            done = q.resolve(sid, by, how, request_id=request, claim=True)  # one write: a failure leaves it waiting
        except (QueueRefused, ValueError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        emit(done, wants_json(ctx, as_json), f"resolved {done['station']} ({sid}) by {done['resolved_by']}: "
                                             f"{done['how']}")

    @grp.command("run")
    def run(ctx: typer.Context,
            name: str = typer.Option("sim6", "--name", help="The station's name (one sim6 station per name)."),
            config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for `rplat station`."),
            episodes: int = typer.Option(1, "--episodes", "-n", min=1, help="How many episodes."),
            episode_s: float = typer.Option(12.0, "--episode-s", min=0.1, help="Seconds of control per episode."),
            stuck_after: float = typer.Option(None, "--stuck-after", min=0.0,
                                              help="Seed a stuck arm this many seconds into the first episode."),
            claim_after: float = typer.Option(1.0, "--claim-after", min=0.0,
                                              help="Seconds the sim person takes to come and claim the station."),
            correct_s: float = typer.Option(1.0, "--correct-s", min=0.0, help="Seconds the sim person corrects."),
            nobody: bool = typer.Option(False, "--nobody", help="No sim person: a station that asks waits."),
            console: bool = typer.Option(False, "--console", help="No sim person: a person at the rescue console "
                                         "(web or API) claims the station, takes the arm over and hands it back. "
                                         "Real time only."),
            sim_time: bool = typer.Option(False, "--sim-time", help="Run in sim time (as fast as it computes)."),
            seed: int = typer.Option(0, "--seed", help="Initial condition seed of the first episode; +1 each."),
            workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
            as_json: bool = JsonOption) -> None:
        """Run the scripted baseline on a sim station with the monitors on. A monitor that fires climbs the escalation
        ladder; a rung that needs a person queues the station, and the sim person takes the arm over."""
        from rplat.adapters.robot.sim6 import SCRIPTED_WAYPOINTS
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform
        from rplat.rescue.escalation import (
            ConsoleRescuer,
            Ladder,
            ScriptedRescuer,
            run_rescue_session,
            sim_availability,
        )
        from rplat.rescue.queue import RescueQueue
        from rplat.rescue.takeover import TakeoverSettings
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.executor import LoadRefused
        from rplat.station.loop import SensorsFailed, SessionInterrupted, StationBlocked, with_notes
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if console and (nobody or sim_time):
            typer.echo("--console is a person acting in real time: not with --nobody or --sim-time", err=True)
            raise typer.Exit(2)
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)
            require_allowed("teleop", "sim_leader", cfg.allow_fakes)
            wiring = dataclasses.replace(load_wiring(config), station=name)
            platform = Platform(Config.load())
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        ws = workspace or LOCAL_WORKSPACE_ID
        try:
            r = run_rescue_session(
                platform, wiring, workspace_id=ws, queue=RescueQueue(platform.meta, ws),
                ladder=Ladder(sim_availability(in_episode=False)),
                rescuer=ConsoleRescuer() if console else None if nobody else ScriptedRescuer(
                    claim_after_s=claim_after, correct_s=correct_s),
                settings=TakeoverSettings(leader_drive=True), stuck_after_s=stuck_after, episodes=episodes,
                seed=seed, episode_s=episode_s, leader_waypoints=[(*SCRIPTED_WAYPOINTS[0][:5], 0.02)],
                sim_time=sim_time, threaded=not sim_time, allow_fakes=cfg.allow_fakes)
        except SessionInterrupted as e:
            typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}", err=True)
            if e.result.stopped and "not labelled" in e.result.stopped:  # a second Ctrl-C: say what was left
                typer.echo(e.result.stopped, err=True)
            raise typer.Exit(130) from None
        except StationBlocked as e:
            typer.echo(f"station check did not pass, nothing moved:\n{e}", err=True)
            raise typer.Exit(1) from None
        except SensorsFailed as e:
            typer.echo(f"stopped, the station's sensors failed: {with_notes(e)}", err=True)
            raise typer.Exit(1) from None
        except (LoadRefused, ConfigError, ValueError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        d = r.to_dict()
        emit(d, wants_json(ctx, as_json), _run_text(d))
        if r.session.stopped or r.problems:
            raise typer.Exit(1)

    app.add_typer(grp, name="rescue")


def _run_text(d: dict) -> str:
    s = d
    lines = [f"station {s['station']} ({s['station_id']})  session {s['session_id']}  {s['file_state']}"]
    for e in s["episodes"]:
        lines.append(f"  #{e['index']} {e['episode_id']}  {e['end_reason']}  {e['outcome']}")
    for a in s["alerts"]:
        lines.append(f"  alert {a['monitor']} ({a['severity']}): {a['cause']}")
    for st in s["steps"]:
        skip = ", ".join(r for r, _ in st["skipped"]) or "none"
        lines.append(f"  ladder: {st['rung']} (level {st['level']}, skipped {skip})")
    for ev in s["desk"]:
        if ev["type"].startswith("rescue_"):
            lines.append(f"  {ev['type']}  {ev.get('by', ev.get('rung', ''))}")
    for lab in s["labels"]:
        lines.append(f"  label {lab['episode_id']}: {lab['outcome']} {lab['tag'] or ''}  {lab['cause']}")
    for ep, w in s["written"].items():
        lines.append(f"  index {ep}: {', '.join(w) or 'nothing'}")
    arm = next(iter(s["handover"].get("arms", {}).values()), None)
    if arm:
        ph = ", ".join(f"{k} {v['train']}/{v['frames']}" for k, v in sorted(arm["phases"].items()))
        lines.append(f"  frames that train / frames, by phase: {ph}")
    m = s["monitor_us"]
    if m:
        lines.append(f"  monitors per tick: p50 {m['p50']} us, p99 {m['p99']} us, max {m['max']} us "
                     f"({int(m['ticks'])} ticks)")
    if s["waiting"]:
        lines.append(f"  still waiting for a person: {s['waiting']['rung']}: {s['waiting']['cause']}")
    if s["stopped"]:
        lines.append(f"  stopped: {s['stopped']}")
    for p in s["problems"]:
        lines.append(f"  problem: {p}")
    return "\n".join(lines)
