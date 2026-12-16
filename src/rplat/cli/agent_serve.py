"""`rplat agent serve`, `rplat agent key ...`, `rplat agent calls`, `rplat agent compare`: the cell tool server
(C06, ADR 0020). Added to the `agent` group `rplat.cli.agent` makes, as commands of their own file."""
from __future__ import annotations

import ipaddress
import json
import os
import signal
from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)
TRANSPORTS = ("stdio", "http")
DEFAULT_PORT = 20300
DEFAULT_INSTRUCTION = "sweep the ball into the tray, then retract"


def _group(app: typer.Typer) -> typer.Typer:
    for info in app.registered_groups:
        if info.name == "agent" and info.typer_instance is not None:
            return info.typer_instance
    grp = typer.Typer(help="Agents: the station agent and the cell tool server.", no_args_is_help=True)
    app.add_typer(grp, name="agent")
    return grp


def _config_arg(text: str | None, what: str) -> dict | None:
    if text is None:
        return None
    try:
        v = json.loads(text)
    except ValueError:
        raise typer.BadParameter(f"{what} must be a JSON object") from None
    if not isinstance(v, dict):
        raise typer.BadParameter(f"{what} must be a JSON object")
    return v


def _setup(config: Path | None, station: str):
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.station.discovery import load_wiring

    if station not in STATIONS:
        raise typer.BadParameter(f"unknown station {station!r}; agents serve {', '.join(STATIONS)}",
                                 param_hint="--station")
    try:
        cfg = Config.load(create_home=False)
        wiring = load_wiring(config)
        platform = Platform(Config.load())
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(2) from None
    if wiring.station != station:
        typer.echo(f"the station config is for {wiring.station!r}, not {station!r}", err=True)
        raise typer.Exit(2)
    return cfg, platform, wiring


def _planner_choice(cfg, planner: str | None, planner_config: str | None) -> tuple[str, dict | None]:
    """--planner, else the config's planner slot, else the rule planner. Its config: --planner-config, else the
    config file's when it names the same adapter, else the cell's default for that adapter."""
    given = _config_arg(planner_config, "--planner-config")
    if planner is None and cfg.planner is not None:
        return cfg.planner.adapter, given if given is not None else dict(cfg.planner.config) or None
    name = planner or "rule"
    if given is None and cfg.planner is not None and cfg.planner.adapter == name and cfg.planner.config:
        given = dict(cfg.planner.config)
    return name, given


def _serve(station: str, planner: str | None, planner_config: str | None, transport: str, host: str, port: int,
           config: Path | None, workspace: str | None, episode_s: float, as_json: bool = False) -> int | None:
    """Set the cell up and serve it until the input ends or a stop signal comes. Returns the signal's number, or
    None when the server ended by itself (stdin closed)."""
    import anyio

    from rplat import stop_signals
    from rplat.agent.cell import Cell
    from rplat.agent.permissions import KeyStore, Refused
    from rplat.agent.server import TOOL_SERVER_VERSION, CellToolServer, mcp_server
    from rplat.agent.serving import StopRequest, serve_http, serve_stdio
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    cfg, platform, wiring = _setup(config, station)
    name, pconf = _planner_choice(cfg, planner, planner_config)
    ws = workspace or LOCAL_WORKSPACE_ID
    try:
        cell = Cell(platform, wiring=wiring, workspace_id=ws, planner=name, planner_config=pconf,
                    allow_fakes=cfg.allow_fakes, episode_s=episode_s, tool_server_version=TOOL_SERVER_VERSION)
    except (Refused, ValueError, TypeError) as e:
        typer.echo(f"cannot serve: {e}", err=True)
        raise typer.Exit(2) from None
    core = CellToolServer(cell, KeyStore(platform.home))
    default_key = os.environ.get("RPLAT_AGENT_KEY") if transport == "stdio" else None
    srv = mcp_server(core, default_key=default_key)
    where = f"http://{host}:{port}/mcp" if transport == "http" else "stdio"
    stop = StopRequest()
    core.closing = lambda: stop.signum is not None or stop_signals.stopped()
    platform.event("agent_serve_started", workspace_id=ws, station_id=cell.station_id, transport=transport,
                   where=where, planner_config_id=cell.planner_record.id, tool_server_version=TOOL_SERVER_VERSION)
    # stdout is the protocol on stdio: everything for people (or, with --json, for scripts) goes to stderr
    _say(as_json, {"serving": station, "planner": name, "planner_config_id": cell.planner_record.id,
                   "transport": transport, "where": where},
         f"serving cell {station} ({name} planner, {cell.planner_record.id}) on {where}")
    ended: BaseException | None = None
    try:
        # the stop handler in place on the main thread for the whole serve (runs off it can arm), with the stop
        # request as each signal's effect, after the latch
        with stop.installed(), stop_signals.watching():
            if transport == "http":
                anyio.run(lambda: serve_http(srv, stop, host=host, port=port))
            else:
                anyio.run(lambda: serve_stdio(srv, stop))
    except BaseException as e:
        ended = e
        raise
    finally:
        why = stop.name or (f"{type(ended).__name__}: {ended}" if ended is not None else "input ended")
        platform.event("agent_serve_stopped", workspace_id=ws, station_id=cell.station_id, where=where,
                       signal=stop.name, reason=why, calls_in_flight=core.in_flight)
    return stop.signum


def _say(as_json: bool, data: dict, text: str) -> None:
    """One status line on stderr (stdout is the protocol on stdio): JSON with --json, else the text."""
    typer.echo(json.dumps(data, sort_keys=True) if as_json else text, err=True)


def register(app: typer.Typer) -> None:
    grp = _group(app)
    keys = typer.Typer(help="The cell's agent keys: issue, list, revoke.", no_args_is_help=True)
    grp.add_typer(keys, name="key")

    @grp.command("serve")
    def serve(ctx: typer.Context,
              station: str = typer.Option(..., "--station", help=f"Which cell: {', '.join(STATIONS)}."),
              planner: str = typer.Option(None, "--planner", help="Planner adapter (default: the config's "
                                          "planner slot, else rule)."),
              planner_config: str = typer.Option(None, "--planner-config", help="Planner settings as JSON."),
              transport: str = typer.Option("stdio", "--transport", help=f"{' or '.join(TRANSPORTS)}."),
              host: str = typer.Option("127.0.0.1", "--host", help="HTTP only: a loopback address."),
              port: int = typer.Option(DEFAULT_PORT, "--port", min=1024, max=65535, help="HTTP only."),
              config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
              workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
              episode_s: float = typer.Option(20.0, "--episode-s", min=0.1, help="Seconds of control per run."),
              as_json: bool = JsonOption,
              ) -> None:
        """Serve STATION's tools to agents over MCP: stdio (the key from RPLAT_AGENT_KEY) or HTTP (a bearer key
        on each request). Every call is logged; R2 runs only on a simulated station. Ctrl-C, SIGTERM or SIGHUP
        latch a run at once, answer it (sealed with its episode end), then stop the server: exit 128 + the signal.
        With --json the status lines (serving, stopped) are JSON, on stderr like the text ones."""
        from rplat import stop_signals

        as_json = wants_json(ctx, as_json)
        if transport not in TRANSPORTS:
            raise typer.BadParameter(f"transport is {' or '.join(TRANSPORTS)}", param_hint="--transport")
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if transport == "http" and not loopback:
            raise typer.BadParameter("the HTTP transport serves on a loopback address only (no TLS is built): "
                                     "put a TLS proxy in front for anything else", param_hint="--host")
        # SIGTERM and SIGHUP end the command like a Ctrl-C while it sets up; while it serves, every stop signal
        # latches first (the stop scope), then asks the server to stop (``StopRequest``)
        with stop_signals.as_interrupt():
            try:
                stopped_by = _serve(station, planner, planner_config, transport, host, port, config, workspace,
                                    episode_s, as_json)
            except KeyboardInterrupt as e:
                code = stop_signals.exit_code(e)
                _say(as_json, {"stopped": type(e).__name__, "exit": code},
                     f"interrupted ({type(e).__name__}): the server stopped")
                raise typer.Exit(code) from None
        if stopped_by is not None:
            sig = signal.Signals(stopped_by).name
            _say(as_json, {"stopped": sig, "exit": 128 + stopped_by}, f"stopped by {sig}")
            raise typer.Exit(128 + stopped_by)

    @keys.command("add")
    def key_add(ctx: typer.Context,
                station: str = typer.Option(..., "--station", help="The cell the key is for."),
                level: str = typer.Option(..., "--level", help="R0 observe, R1 plan, R2 act."),
                name: str = typer.Option("", "--name", help="Who or what holds it."),
                workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                as_json: bool = JsonOption) -> None:
        """Issue an agent key for one cell. The key is shown once; the cell keeps only its hash."""
        from rplat.agent.permissions import LEVELS, KeyStore
        from rplat.config import Config
        from rplat.platform import Platform
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        if level not in LEVELS:
            raise typer.BadParameter(f"level is one of {', '.join(LEVELS)}", param_hint="--level")
        if station not in STATIONS:
            raise typer.BadParameter(f"unknown station {station!r}; agents serve {', '.join(STATIONS)}",
                                     param_hint="--station")
        platform = Platform(Config.load())
        ws = workspace or LOCAL_WORKSPACE_ID

        def record(g):
            platform.event("agent_key_issued", workspace_id=ws, key_id=g.key_id, level=g.level, station=g.station,
                           name=g.name)

        def failed(g, e):
            platform.event("agent_key_not_issued", workspace_id=ws, severity="warn", key_id=g.key_id,
                           reason=f"{type(e).__name__}: {e}")

        g, key = KeyStore(platform.home).issue(level=level, station=station, workspace_id=ws, name=name,
                                               on_issue=record, on_fail=failed)
        emit({**g.public(), "key": key}, wants_json(ctx, as_json),
             f"key {g.key_id} ({g.level} on {g.station}); shown once, keep it safe:\n{key}")

    @keys.command("list")
    def key_list(ctx: typer.Context, as_json: bool = JsonOption) -> None:
        """The cell's agent keys (never the keys themselves)."""
        from rplat.agent.permissions import KeyStore, Refused
        from rplat.config import Config

        try:
            grants = KeyStore(Config.load(create_home=False).home).list()
        except Refused as e:
            typer.echo(f"{e}{f' ({e.detail})' if e.detail else ''}", err=True)  # the owner's own CLI: the path too
            raise typer.Exit(1) from None
        rows = [g.public() for g in grants]
        emit(rows, wants_json(ctx, as_json), "\n".join(
            f"{g['key_id']}  {g['level']}  {g['station']}  {'revoked' if g['revoked_ns'] else 'live'}  {g['name']}"
            for g in rows) or "no agent keys")

    @keys.command("revoke")
    def key_revoke(ctx: typer.Context, key_id: str = typer.Argument(..., help="The key id."),
                   workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                   as_json: bool = JsonOption) -> None:
        """Revoke a key: its next call is refused."""
        from rplat.agent.permissions import KeyStore, Refused
        from rplat.config import Config
        from rplat.platform import Platform
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        platform = Platform(Config.load())
        ws = workspace or LOCAL_WORKSPACE_ID
        try:
            g = KeyStore(platform.home).revoke(key_id, on_revoke=lambda g: platform.event(
                "agent_key_revoked", workspace_id=ws, key_id=g.key_id, station=g.station), on_fail=lambda g, e:
                platform.event("agent_key_not_revoked", workspace_id=ws, severity="warn", key_id=g.key_id,
                               station=g.station, reason=f"{type(e).__name__}: {e}: the key is still live"))
        except (KeyError, Refused, OSError) as e:
            detail = getattr(e, "detail", None)
            typer.echo(str(e).strip("'\"") + (f" ({detail})" if detail else ""), err=True)
            raise typer.Exit(1) from None
        emit(g.public(), wants_json(ctx, as_json), f"key {g.key_id} revoked")

    @grp.command("calls")
    def calls(ctx: typer.Context, limit: int = typer.Option(50, "--limit", min=1, help="How many, newest last."),
              as_json: bool = JsonOption) -> None:
        """The agent call log: every call and its answer."""
        from rplat.agent.server import CHANNEL_END_EVENT, CHANNEL_EVENT
        from rplat.config import Config
        from rplat.platform import Platform
        from rplat.schema import Event

        meta = Platform(Config.load()).meta
        evs = [*meta.find(Event, type=CHANNEL_EVENT), *meta.find(Event, type=CHANNEL_END_EVENT)]
        evs.sort(key=lambda e: (e.created_at, e.type))
        rows = [{"type": e.type, "at": str(e.created_at), **e.model_dump(mode="json")["data"]} for e in evs][-limit:]
        emit(rows, wants_json(ctx, as_json), "\n".join(
            (f"{r['at']}  {r['call_id']}  call  {r['tool']}  key {r.get('key_id') or r.get('key_fingerprint')}  "
             f"level {r.get('level')}") if r["type"] == CHANNEL_EVENT else
            (f"{r['at']}  {r['call_id']}  {r['outcome']}  {r['tool']}  {r.get('duration_ms')} ms"
             f"{'  ' + r['reason'] if r.get('reason') else ''}") for r in rows) or "no agent calls")

    @grp.command("compare")
    def compare_cmd(ctx: typer.Context,
                    station: str = typer.Option(..., "--station", help=f"Which cell: {', '.join(STATIONS)}."),
                    baseline: str = typer.Option(..., "--baseline", help="Baseline planner adapter."),
                    candidate: str = typer.Option(..., "--candidate", help="Candidate planner adapter."),
                    baseline_config: str = typer.Option(None, "--baseline-config", help="JSON settings."),
                    candidate_config: str = typer.Option(None, "--candidate-config", help="JSON settings."),
                    instruction: str = typer.Option(DEFAULT_INSTRUCTION, "--instruction"),
                    pairs: int = typer.Option(2, "--pairs", min=1, help="Paired trials."),
                    seed: int = typer.Option(0, "--seed"),
                    episode_s: float = typer.Option(20.0, "--episode-s", min=0.1),
                    config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                    workspace: str = typer.Option(None, "--workspace"),
                    as_json: bool = JsonOption) -> None:
        """Compare two planners on STATION: a planner config each, a frozen paired plan, every trial run and
        stored, then the comparison (as `rplat eval compare` reads it)."""
        from rplat.agent.permissions import Refused
        from rplat.agent.trials import compare_planners
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        cfg, platform, wiring = _setup(config, station)
        try:
            r = compare_planners(platform, wiring, workspace_id=workspace or LOCAL_WORKSPACE_ID,
                                 baseline=(baseline, _config_arg(baseline_config, "--baseline-config")),
                                 candidate=(candidate, _config_arg(candidate_config, "--candidate-config")),
                                 instruction=instruction, pairs=pairs, seed=seed, allow_fakes=cfg.allow_fakes,
                                 episode_s=episode_s)
        except (Refused, ValueError) as e:
            typer.echo(f"cannot compare: {e}", err=True)
            raise typer.Exit(2) from None
        emit(r, wants_json(ctx, as_json),
             f"plan {r['plan_id']}, comparison {r['comparison_id']}: {baseline} {r['p_baseline']:.3f}, "
             f"{candidate} {r['p_candidate']:.3f} over {r['pairs_judged']} of {r['pairs_planned']} pairs")
