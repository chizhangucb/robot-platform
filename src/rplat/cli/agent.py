"""`rplat agent`: the station agent. Runs the control loop locally and syncs what it records to the shared server.

  rplat agent run --server server.yaml --station sim6 --policy scripted -n 10
  rplat agent sync --server server.yaml --wait-s 60     send what is buffered (resumable, safe to run again)
  rplat agent status                                    what is buffered, refused and why, and sync throughput
  rplat agent verify --server server.yaml               the server holds exactly what this station sent

``server.yaml`` is the server's own config in ``rplat.yaml`` form: its ``meta`` and ``blob`` stores, every path given,
and optionally its ``quota``. The station's own stores come from ``rplat.yaml`` and ``RPLAT_*`` as for every command;
those never apply to the server. A server that cannot be reached is normal: the session runs anyway and what it
recorded stays buffered until the server is back.

Exit: 0 everything is on the server; 3 something is still buffered, or the server could not be checked (nothing marked
synced is confirmed until a check finishes); 4 the server refused something (``status`` says what and why); 2 refused
to start (a bad config, another sync running); 1 the session stopped early or the station check failed; 130 or 128 +
the signal on a stop.
"""
from __future__ import annotations

import time
from pathlib import Path

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)
POLICIES = ("scripted",)


def _server(server: Path):
    from rplat.config import ConfigError
    from rplat.store.sync import ServerSpec

    try:
        return ServerSpec.load(server)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None


def _station(spec=None):
    """The station's own Platform; with ``spec``, refused (exit 2) when that server is the station's own store."""
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform

    try:
        platform = Platform(Config.load())
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    if spec is not None and (why := spec.problem_with(platform)) is not None:
        typer.echo(f"{spec.path}: not a sync target: {why}", err=True)
        raise typer.Exit(2)
    return platform


def _sync_text(s: dict) -> str:
    c, sent = s["counts"], s["sent"]
    rate = f"{sent['bytes_per_s'] / 1e6:.2f} MB/s" if sent["bytes_per_s"] else "n/a"
    lines = [f"sync to {s['server']}: {c['synced']} synced, {c['pending']} buffered, {c['refused']} refused",
             f"  sent {sent['records']} records and {sent['blobs']} files ({sent['bytes']} bytes) in "
             f"{sent['sending_s']:.3f} s of sending, {rate}"]
    if s.get("unconfirmed"):
        lines.append(f"  not confirmed: {s['unconfirmed']}")
    lines += [f"  found on the server {f['item']}: {f['why']}; now {f['now']}" for f in s.get("found", [])]
    lines += [f"  repaired {k}: the server's copy was not what this station sent; written again and read back"
              for k in s.get("repaired", [])]
    lines += [f"  buffered {p['item']}: {p['why'] or 'not sent yet'}" for p in s["pending"]]
    lines += [f"  refused {p['item']}: {p['why']}" for p in s["refused"]]
    return "\n".join(lines)


def _code(counts: dict, unconfirmed: bool = False) -> int:
    return 3 if counts.get("pending") or unconfirmed else 4 if counts.get("refused") else 0


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="The station agent: run the loop locally, sync to the shared server.",
                      no_args_is_help=True)

    @grp.command("run")
    def run(ctx: typer.Context,
            server: Path = typer.Option(..., "--server", help="The server's config (rplat.yaml form)."),
            station: str = typer.Option(..., "--station", help=f"Which station: {', '.join(STATIONS)}."),
            policy: str = typer.Option(None, "--policy", help=f"Which policy: {', '.join(POLICIES)} (or give "
                                       "--checkpoint; neither runs the station's promoted checkpoint)."),
            checkpoint: str = typer.Option(None, "--checkpoint", help="A trained checkpoint id (ck_...) to run."),
            episodes: int = typer.Option(1, "--episodes", "-n", min=1, help="How many episodes."),
            config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for `rplat station`."),
            workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
            seed: int = typer.Option(0, "--seed", help="Initial condition seed of the first episode; +1 each."),
            episode_s: float = typer.Option(12.0, "--episode-s", min=0.1, help="Seconds of policy control per episode."),
            interval_s: float = typer.Option(2.0, "--interval-s", min=0.05, help="Seconds between sync passes."),
            wait_s: float = typer.Option(60.0, "--wait-s", min=0.0, help="After the session, how long to keep "
                                         "trying to send what is buffered."),
            sim_time: bool = typer.Option(False, "--sim-time", hidden=True, help="Run in sim time (tests)."),
            as_json: bool = JsonOption) -> None:
        """Run POLICY on STATION as `rplat run` does, with a sync worker sending what it records to the server."""
        from rplat.cli.run import _text as session_text
        from rplat.config import Config, ConfigError
        from rplat.station.agent import WorkerFailed, start_worker, sync_summary
        from rplat.station.buffer import BufferBusy, Outbox, outbox_path
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.executor import LoadRefused
        from rplat.station.loop import SensorsFailed, SessionInterrupted, StationBlocked, run_sim_session, with_notes
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if station not in STATIONS:
            raise typer.BadParameter(f"unknown station {station!r}; known: {', '.join(STATIONS)}",
                                     param_hint="--station")
        if checkpoint is None and policy is not None and policy not in POLICIES:
            raise typer.BadParameter(f"unknown policy {policy!r}; known: {', '.join(POLICIES)}",
                                     param_hint="--policy")
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)  # before anything is created or written
            wiring = load_wiring(config)
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        spec = _server(server)
        platform = _station(spec)
        outbox = Outbox(outbox_path(platform.home))
        try:
            with outbox.lock():
                pass  # refuse now, before the worker starts, if another sync holds this station's buffer
            # started before any stop scope opens, so it never inherits blocked stop signals
            worker = start_worker(platform.home, spec.path, interval_s=interval_s, wait_s=wait_s)
        except (BufferBusy, WorkerFailed) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        as_j = wants_json(ctx, as_json)
        result, code, problem = None, 0, None
        try:
            with stop_signals.as_interrupt(), stop_signals.watching():
                result = run_sim_session(platform, wiring, episodes=episodes,
                                         workspace_id=workspace or LOCAL_WORKSPACE_ID, policy_name=policy, seed=seed,
                                         episode_s=episode_s, allow_fakes=cfg.allow_fakes, checkpoint_id=checkpoint,
                                         sim_time=sim_time, threaded=not sim_time)
        except SessionInterrupted as e:
            worker.stop()
            s = sync_summary(outbox, spec.identity, worker.started_ns)
            emit({"session": e.result.to_dict(), "sync": s, "worker_exit": None}, as_j,
                 session_text(e.result) + "\n" + _sync_text(s))
            typer.echo(f"interrupted: session {e.result.path} is {e.result.file_state}; what is buffered goes with "
                       "the next `rplat agent sync`", err=True)
            raise typer.Exit(stop_signals.exit_code(e)) from None
        except BaseException as e:
            worker.stop()
            if isinstance(e, KeyboardInterrupt):
                typer.echo(f"interrupted before the session started: {type(e).__name__}", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
            if isinstance(e, StationBlocked):
                typer.echo(f"station check did not pass, nothing moved:\n{e}", err=True)
                raise typer.Exit(1) from None
            if isinstance(e, SensorsFailed):
                typer.echo(f"stopped, the station's sensors failed: {with_notes(e)}", err=True)
                raise typer.Exit(1) from None
            if isinstance(e, (LoadRefused, ConfigError, ValueError)):
                typer.echo(str(e), err=True)
                raise typer.Exit(2) from None
            raise
        try:
            wexit = worker.finish(wait_s + 30.0)
        except KeyboardInterrupt as e:
            wexit = worker.stop()
            code = stop_signals.exit_code(e)
            problem = "interrupted while the last of the sync ran; what is buffered goes with the next sync"
        s = sync_summary(outbox, spec.identity, worker.started_ns)
        emit({"session": result.to_dict(), "sync": s, "worker_exit": wexit}, as_j,
             session_text(result) + "\n" + _sync_text(s) + f"\n  sync worker exit {wexit} (log {worker.log})")
        if problem:
            typer.echo(problem, err=True)
        if code:
            raise typer.Exit(code)
        if result.stopped:
            raise typer.Exit(1)
        if wexit not in (0, 3, 4):
            typer.echo(f"the sync worker ended with exit {wexit}; see {worker.log}", err=True)
            raise typer.Exit(3)
        raise typer.Exit(_code(s["counts"], bool(s["unconfirmed"])))

    @grp.command("sync")
    def sync(ctx: typer.Context,
             server: Path = typer.Option(..., "--server", help="The server's config (rplat.yaml form)."),
             wait_s: float = typer.Option(0.0, "--wait-s", min=0.0, help="Keep trying this long while something is "
                                          "still buffered (0: one pass)."),
             interval_s: float = typer.Option(2.0, "--interval-s", min=0.05, help="Seconds between passes."),
             retry_refused: bool = typer.Option(False, "--retry-refused", help="Try refused items once more."),
             as_json: bool = JsonOption) -> None:
        """Send what this station holds and the server does not. Safe to run again: nothing is sent twice."""
        from rplat.station.buffer import BufferBusy, Outbox, outbox_path
        from rplat.store.sync import Syncer, SyncRefused

        spec = _server(server)
        platform = _station(spec)
        outbox = Outbox(outbox_path(platform.home))
        t0 = time.time_ns()
        with stop_signals.as_interrupt(), stop_signals.watching():
            try:
                with outbox.lock():
                    if retry_refused:
                        outbox.retry_refused(spec.identity)
                    rep = Syncer.for_spec(platform, outbox, spec).drain(wait_s, interval_s=interval_s)
            except (BufferBusy, SyncRefused) as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(2) from None
            except KeyboardInterrupt as e:
                typer.echo("interrupted: what was not marked sent goes with the next sync", err=True)
                raise typer.Exit(stop_signals.exit_code(e)) from None
        from rplat.station.agent import sync_summary

        s = sync_summary(outbox, spec.identity, t0)
        if rep.stopped:
            s["stopped"] = rep.stopped
        s["found"], s["repaired"] = rep.found, rep.repaired
        emit({**s, "local_only": rep.local_only}, wants_json(ctx, as_json),
             _sync_text(s) + (f"\n  last pass stopped: {rep.stopped}" if rep.stopped else ""))
        raise typer.Exit(rep.exit_code)

    @grp.command("status")
    def status(ctx: typer.Context,
               server: Path = typer.Option(None, "--server", help="Only this server (default: every server this "
                                           "station has synced to)."),
               as_json: bool = JsonOption) -> None:
        """What this station's buffer holds for each server: synced, buffered, refused (with why), and throughput."""
        from rplat.station.agent import sync_summary
        from rplat.station.buffer import Outbox, outbox_path

        ids = [_server(server).identity] if server is not None else None
        platform = _station()
        outbox = Outbox(outbox_path(platform.home))
        out = [{**sync_summary(outbox, sid), "runs": outbox.runs(sid)} for sid in (ids or outbox.servers())]
        emit(out, wants_json(ctx, as_json), "\n".join(_sync_text(s) for s in out) or "nothing buffered yet")
        if any(_code(s["counts"], bool(s["unconfirmed"])) for s in out):
            raise typer.Exit(_code({k: sum(s["counts"][k] for s in out) for k in ("pending", "refused")},
                                   any(s["unconfirmed"] for s in out)))

    @grp.command("verify")
    def verify(ctx: typer.Context,
               server: Path = typer.Option(..., "--server", help="The server's config (rplat.yaml form)."),
               as_json: bool = JsonOption) -> None:
        """Check that the server holds exactly what this station sent: every record equal, every file the same
        sha256. Exit 0 only when everything this station sends is there and the same."""
        from rplat.station.buffer import BufferBusy, Outbox, outbox_path
        from rplat.store.sync import Syncer, SyncRefused

        spec = _server(server)
        platform = _station(spec)
        outbox = Outbox(outbox_path(platform.home))
        with stop_signals.as_interrupt(), stop_signals.watching():
            try:
                with outbox.lock():
                    v = Syncer.for_spec(platform, outbox, spec).verify()
            except (BufferBusy, SyncRefused) as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(2) from None
            except Exception as e:  # noqa: BLE001 - the server cannot be reached: nothing is verified
                if stop_signals.interrupted(e):
                    raise
                typer.echo(f"could not reach the server to verify: {type(e).__name__}: {e}", err=True)
                raise typer.Exit(3) from None
        text = [f"verify {spec.label}: {v['ok']['records']} records and {v['ok']['files']} files the same on the "
                f"server; {len(v['differs'])} differ; {len(v['missing'])} not synced"]
        text += [f"  differs {d['item']}: {d['why']} (server {d['server_sha256']}, station {d['station_sha256']})"
                 for d in v["differs"]]
        text += [f"  not synced {m['item']} ({m['state']}): {m['why']}" for m in v["missing"][:20]]
        emit(v, wants_json(ctx, as_json), "\n".join(text))
        if not v["same"]:
            raise typer.Exit(1)

    app.add_typer(grp, name="agent")
