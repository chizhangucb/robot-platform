"""`rplat experiment`: an Experimenter and a plain grid search, the same budget, inside the fence.

  rplat experiment run --budget 6 --member mem_... --agent fake_llm     both arms, the re-runs, which won
  rplat experiment run --budget 6 --member mem_... --config exp.yaml    search space and thresholds from a file
  rplat experiment resume ev_...                                       finish a run that stopped (no budget: sealed)
  rplat experiment show ev_...                                         the report as its records say

The budget is the rounds each arm may run, given with ``--budget`` and nowhere else: a config file that states one is
refused, a resume takes none (it reads the sealed one), and the agent cannot raise it (``rplat.agent.fence``). The
station's promoted checkpoint is the baseline; candidates train on its dataset revision. See
``rplat.agent.experimenter`` for what is recorded.

Exit codes: 0 the run finished (the report says which arm won, with intervals); 1 it stopped part way (the fence was
breached, a record could not be written; the report says where); 2 refused before anything ran; 130 (or 128 + the
signal) interrupted: resume it with ``rplat experiment resume``.
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)


def _platform(config: Path | None, station: str):
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform
    from rplat.station.discovery import load_wiring

    if station not in STATIONS:
        raise typer.BadParameter(f"unknown station {station!r}; experiments run on {', '.join(STATIONS)}",
                                 param_hint="--station")
    try:
        cfg = Config.load(create_home=False)
        wiring = load_wiring(config)
        platform = Platform(Config.load())
    except ConfigError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    if wiring.station != station:
        typer.echo(f"refused: the station config is for {wiring.station!r}, not {station!r}", err=True)
        raise typer.Exit(2)
    return cfg, platform, wiring


def _finish(js: bool, fn) -> None:
    import os
    import time

    from rplat.agent.experimenter import ExperimentRefused, ExperimentStopped, render
    from rplat.agent.fence import flat

    t0, l0 = time.perf_counter(), os.getloadavg()
    try:
        report = fn()
    except ExperimentRefused as e:
        typer.echo(f"refused: {flat(e)}", err=True)
        raise typer.Exit(2) from None
    except ExperimentStopped as e:
        typer.echo(f"stopped: {flat(e.reason)}", err=True)
        if e.report is not None:
            emit(dict(e.report), js, render(e.report))
        raise typer.Exit(1) from None
    except KeyboardInterrupt as e:
        typer.echo(f"interrupted: {type(e).__name__}: {flat(e)}".rstrip(": ") + "; what ran is recorded: finish it "
                   "with `rplat experiment resume <run id>`", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    wall, l1 = time.perf_counter() - t0, os.getloadavg()
    report["timing"] = {"wall_seconds": round(wall, 1), "load_before": [round(x, 2) for x in l0],
                        "load_after": [round(x, 2) for x in l1]}
    emit(report, js, render(report) + f"\n  wall time {wall:.1f} s (load average {l0[0]:.2f} before, "
                                      f"{l1[0]:.2f} after; this host, not a record)")


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="An Experimenter and a grid search, the same budget, inside the fence.",
                      no_args_is_help=True)
    app.add_typer(grp, name="experiment")

    @grp.command("run")
    def run_cmd(ctx: typer.Context,
                budget: int = typer.Option(None, "--budget", help="Rounds each arm may run (required)."),
                member: str = typer.Option(..., "--member", help="Member id of who starts the run (mem_...)."),
                station: str = typer.Option("sim6", "--station", help=f"Which station: {', '.join(STATIONS)}."),
                agent: str = typer.Option(None, "--agent", help="The Experimenter's model: fake_llm (tests), "
                                          "local_vlm or frontier (need their key). Default: the config file's, "
                                          "else fake_llm."),
                exp_config: Path = typer.Option(None, "--config", help="Experiment config (YAML): space, "
                                                "selection_episodes, pairs, min_effect, alpha, episode_s, judge, "
                                                "agent, agent_config. No budget."),
                judge: str = typer.Option(None, "--judge", help="Judge id (jdg_...) that scores every episode; it "
                                          "must count (validated or a reference). Default: the station's own "
                                          "recorded outcome."),
                station_config: Path = typer.Option(None, "--station-config", help="Station config (YAML)."),
                workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                as_json: bool = JsonOption) -> None:
        """Run an Experimenter and a grid search with the same budget, re-run each claimed gain, say which won."""
        from rplat.agent.experimenter import ExperimentRefused, ExperimentSettings, load_config, start
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID

        js = wants_json(ctx, as_json)
        if budget is None:
            typer.echo("refused: no budget: give --budget n, the rounds each arm may run", err=True)
            raise typer.Exit(2)
        try:
            over, info = load_config(exp_config) if exp_config is not None else ({}, None)
        except ExperimentRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        if agent is not None:
            over["agent"] = agent
        if judge is not None:
            if over.get("judge_id") not in (None, judge):
                typer.echo(f"refused: --judge {judge} and the config file's judge {over['judge_id']} differ: name "
                           "one", err=True)
                raise typer.Exit(2)
            over["judge_id"] = judge
        try:
            settings = ExperimentSettings(budget=budget, station=station, config_file=info, **over)
        except TypeError as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        cfg, platform, wiring = _platform(station_config, station)
        say = (lambda m: None) if js else (lambda m: typer.echo(m, err=True))
        with stop_signals.as_interrupt(), stop_signals.watching():
            _finish(js, lambda: start(platform, settings, member_id=member,
                                      workspace_id=workspace or LOCAL_WORKSPACE_ID, wiring=wiring,
                                      allow_fakes=cfg.allow_fakes, progress=say))

    @grp.command("resume")
    def resume_cmd(ctx: typer.Context, run_id: str = typer.Argument(..., help="The run id (ev_...)."),
                   station_config: Path = typer.Option(None, "--station-config", help="Station config (YAML)."),
                   as_json: bool = JsonOption) -> None:
        """Finish a run from where its records stop. Every fenced value, the budget included, is read from the
        sealed start record; nothing on the command line can change it."""
        from rplat.agent.experimenter import ExperimentRefused, load_seal, resume
        from rplat.agent.fence import flat

        js = wants_json(ctx, as_json)
        cfg, platform, wiring = _platform(station_config, "sim6")
        try:
            seal = load_seal(platform, run_id)
        except ExperimentRefused as e:
            typer.echo(f"refused: {flat(e)}", err=True)
            raise typer.Exit(2) from None
        if wiring.station != seal["station"]:
            typer.echo(f"refused: run {run_id} is on {seal['station']}, the station config is for {wiring.station}",
                       err=True)
            raise typer.Exit(2)
        say = (lambda m: None) if js else (lambda m: typer.echo(m, err=True))
        with stop_signals.as_interrupt(), stop_signals.watching():
            _finish(js, lambda: resume(platform, run_id, wiring=wiring, allow_fakes=cfg.allow_fakes, progress=say))

    @grp.command("show")
    def show_cmd(ctx: typer.Context, run_id: str = typer.Argument(..., help="The run id (ev_...)."),
                 as_json: bool = JsonOption) -> None:
        """The report of a run as its records say: rounds, fence attempts, re-runs, which won."""
        from rplat.agent.experimenter import ExperimentRefused, build_report, render
        from rplat.agent.fence import flat
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform

        try:
            platform = Platform(Config.load())
            report = build_report(platform, run_id)
        except (ConfigError, ExperimentRefused) as e:
            typer.echo(f"refused: {flat(e)}", err=True)
            raise typer.Exit(2) from None
        emit(report, wants_json(ctx, as_json), render(report))
