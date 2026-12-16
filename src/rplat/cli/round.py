"""`rplat round`: one round on a station as one command.

  rplat round --station sim6 --member mem_...                 # baseline, collect, gate, revise, train,
                                                              # compare, advisor verdict, promote

The baseline is the station's promoted checkpoint; a station with none is refused (``rplat demo`` gives a fresh
home a starting point). The candidate is promoted only when the comparison says it is better and is not
exploratory. Every number in the report names the record it was read from: ``rplat lineage <id>`` opens it.

Exit codes: 0 the round finished (promoted or not: the report says which), 1 it stopped part way (recorded as
stopped, with the step and the reason), 2 refused before anything ran, 130 (or 128 + the signal) interrupted. A
stopped or interrupted round says how its end is recorded, read from the record it wrote; when that write failed it
says the end could NOT be recorded (never that it was).
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json

STATIONS = ("sim6",)


def timings_text(timings: list[dict]) -> str:
    """Wall time per step with the load average around it: this run on this host, not records."""
    lines = ["  timings (this host; not records):"]
    for t in timings:
        lb, la = t.get("load_before") or [], t.get("load_after") or []
        lines.append(f"    {t['step']:<16} {t['seconds']:>8.2f} s  load average {lb[:1]} before, {la[:1]} after")
    return "\n".join(lines)


def interrupted_text(e: BaseException) -> str:
    """What an interrupted round says about its record: only what was written (``round_report.recorded``)."""
    head = f"interrupted: {type(e).__name__}: {e}".rstrip(": ")
    rep = getattr(e, "round_report", None)
    if rep is None:
        return f"{head}; no round was recorded"
    if not rep.recorded:
        return (f"{head}; round {rep.round_id}'s end could NOT be recorded ({rep.record_error}): its record still "
                "shows the step it was at")
    if rep.status == "promoted":
        return f"{head}; round {rep.round_id} is recorded as promoted ({rep.promotion_id} had landed)"
    return f"{head}; round {rep.round_id} is recorded as stopped at {rep.stopped_at}"


def register(app: typer.Typer) -> None:
    @app.command("round")
    def round_cmd(ctx: typer.Context,
                  station: str = typer.Option(..., "--station", help=f"Which station: {', '.join(STATIONS)}."),
                  member: str = typer.Option(..., "--member", help="Member id of who runs the round (mem_...)."),
                  teleop: str = typer.Option("sim_leader", "--teleop", help="Teleop device for the collect step."),
                  episodes: int = typer.Option(30, "--episodes", "-n", min=1, help="Episodes to collect."),
                  episode_s: float = typer.Option(10.0, "--episode-s", min=0.1, help="Seconds per collected episode."),
                  seed: int = typer.Option(None, "--seed", min=0, help="First collect seed (default from the round)."),
                  recipe: Path = typer.Option(None, "--recipe", help="Recipe (YAML, A11). Default: rung 1's own."),
                  pairs: int = typer.Option(30, "--pairs", min=1, help="Paired trials in the comparison."),
                  min_effect: float = typer.Option(0.3, "--min-effect", help="Smallest gain the comparison is "
                                                   "planned to see (sets when a result is exploratory)."),
                  trial_seed: int = typer.Option(None, "--trial-seed", min=0, help="First trial seed (default from "
                                                 "the round)."),
                  trial_episode_s: float = typer.Option(12.0, "--trial-episode-s", min=0.1,
                                                        help="Seconds per trial."),
                  target: float = typer.Option(None, "--target", help="Target success rate for the advisor."),
                  config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                  workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                  as_json: bool = JsonOption) -> None:
        """Run one round on STATION: baseline, collect, gate, revise, train, compare, advise, promote."""
        with stop_signals.as_interrupt(), stop_signals.watching():
            _round(ctx, station, member, teleop, episodes, episode_s, seed, recipe, pairs, min_effect, trial_seed,
                   trial_episode_s, target, config, workspace, as_json)


def _round(ctx, station, member, teleop, episodes, episode_s, seed, recipe, pairs, min_effect, trial_seed,
           trial_episode_s, target, config, workspace, as_json) -> None:
    from rplat.config import Config, ConfigError
    from rplat.improve.recipe import RecipeConfig, RecipeRefused
    from rplat.improve.round import RoundRefused, RoundSettings, RoundStopped, run_round
    from rplat.platform import Platform
    from rplat.station.discovery import load_wiring, require_allowed
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    if station not in STATIONS:
        raise typer.BadParameter(f"unknown station {station!r}; known: {', '.join(STATIONS)}", param_hint="--station")
    try:
        rc = RecipeConfig.load(recipe) if recipe is not None else None
    except RecipeRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    try:
        cfg = Config.load(create_home=False)
        require_allowed("robot", station, cfg.allow_fakes)
        require_allowed("teleop", teleop, cfg.allow_fakes)
        wiring = load_wiring(config)
        platform = Platform(Config.load())
    except ConfigError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    settings = RoundSettings(station=station, teleop=teleop, episodes=episodes, episode_s=episode_s, seed=seed,
                             recipe=rc, pairs=pairs, min_effect=min_effect, trial_seed=trial_seed,
                             trial_episode_s=trial_episode_s, target=target)
    js = wants_json(ctx, as_json)
    try:
        report = run_round(platform, member_id=member, workspace_id=workspace or LOCAL_WORKSPACE_ID,
                           settings=settings, wiring=wiring, allow_fakes=cfg.allow_fakes,
                           progress=None if js else (lambda m: typer.echo(m, err=True)))
    except RoundRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    except RoundStopped as e:
        emit(e.report.to_dict(), js, e.report.render() + "\n" + timings_text(e.report.timings))
        if not e.report.recorded:
            typer.echo(f"the round's end could NOT be recorded: {e.report.record_error}", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt as e:
        typer.echo(interrupted_text(e), err=True)
        rep = getattr(e, "round_report", None)
        if rep is not None:
            emit(rep.to_dict(), js, rep.render() + "\n" + timings_text(rep.timings))
        raise typer.Exit(stop_signals.exit_code(e)) from None
    emit(report.to_dict(), js, report.render() + "\n" + timings_text(report.timings))
