"""`rplat demo`: the v0 loop on a simulated station, offline, in a fresh home, in minutes.

  uv run rplat demo                     # a new home under <home>/demos/, then the round
  uv run rplat demo --home /tmp/d1      # or this (new or empty) directory

What it does, all on ``sim6`` in sim time, through the same functions as ``rplat round``:

1. **Starting point.** A station needs a promoted checkpoint before a round has a baseline. The demo collects
   ``--start-episodes`` takes with the simulated leader arm, trains rung 1's recipe on them for only
   ``STARTER_STEPS`` steps (a smoke fit, so the baseline is known weak) and promotes it as the station's first
   default. This is the one step that is set up for the demo; it is printed as such.
2. **One round** (``rplat.improve.round``): baseline (that checkpoint), collect ``--episodes`` more takes, gate,
   revise (the starting takes plus the new ones), train rung 1's own recipe, compare on ``--pairs`` paired trials,
   the advisor's verdict, and promotion when the comparison confirms the gain.

It runs only simulated stations and test devices (it sets ``allow_fakes`` for its own home and nothing else) and
needs no network, account or key. Who acts is the home's local owner (``rplat.api.local_owner``): a fresh plain
local home with nobody signed in. Exit 0 when it ends with a promoted checkpoint and a comparison report, 1 when the
round stopped or did not promote, 2 when refused before it started.
"""
from __future__ import annotations

import time
from pathlib import Path

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json

STARTER_STEPS = 5
START_EPISODES = 5


def starter_recipe() -> object:
    """Rung 1's recipe with ``STARTER_STEPS`` training steps: the demo's known-weak starting checkpoint."""
    from rplat.improve.ladder import rung
    from rplat.improve.recipe import RecipeConfig

    d = dict(rung(1).default_recipe)
    d = {**d, "key": "bc-sim6-start", "name": "bc sim6 starting point (smoke fit)",
         "train": {**d["train"], "steps": STARTER_STEPS}}
    return RecipeConfig.from_dict(d)


def fresh_home(home: Path | None) -> Path:
    """The demo's own home: ``home`` if it is new or an empty directory, else refused; none given, a new directory
    under the configured home's ``demos/``."""
    from rplat.config import Config
    from rplat.schema import new_id

    if home is None:
        base = Path(Config.load(create_home=False).home) / "demos"
        return base / f"{time.strftime('%Y%m%d-%H%M%S')}-{new_id('ev').split('_', 1)[1][:6]}"
    home = Path(home)
    if home.exists() and (not home.is_dir() or any(home.iterdir())):
        raise ValueError(f"{home} is not a new or empty directory: the demo runs in a fresh home so every number "
                         "in its report is its own")
    return home


def register(app: typer.Typer) -> None:
    @app.command("demo")
    def demo(ctx: typer.Context,
             home: Path = typer.Option(None, "--home", help="A new or empty directory for the demo's home "
                                       "(default: a new one under <home>/demos/)."),
             start_episodes: int = typer.Option(START_EPISODES, "--start-episodes", min=1,
                                                help="Takes behind the starting checkpoint."),
             episodes: int = typer.Option(30, "--episodes", "-n", min=1, help="Takes the round collects."),
             pairs: int = typer.Option(30, "--pairs", min=1, help="Paired trials in the round's comparison."),
             as_json: bool = JsonOption) -> None:
        """Run the v0 loop offline on sim6: a starting checkpoint, then one round from baseline to promotion."""
        with stop_signals.as_interrupt(), stop_signals.watching():
            _demo(ctx, home, start_episodes, episodes, pairs, as_json)


def _demo(ctx, home, start_episodes, episodes, pairs, as_json) -> None:
    import os

    from rplat.cli.round import interrupted_text, timings_text
    from rplat.improve.round import RoundRefused, RoundSettings, RoundStopped, run_round, start_station

    js = wants_json(ctx, as_json)
    say = (lambda m: None) if js else (lambda m: typer.echo(m, err=True))
    try:
        where = fresh_home(home)
    except ValueError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    t0, l0 = time.perf_counter(), os.getloadavg()
    say(f"demo home {where}")
    platform, member, ws = _setup(where)
    try:
        start = start_station(platform, member_id=member, workspace_id=ws, recipe=starter_recipe(),
                              episodes=start_episodes, allow_fakes=True, progress=say)
        report = run_round(platform, member_id=member, workspace_id=ws, allow_fakes=True, progress=say,
                           settings=RoundSettings(episodes=episodes, pairs=pairs))
    except RoundRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    except RoundStopped as e:
        emit({"home": str(where), "round": e.report.to_dict()}, js, e.report.render())
        if not e.report.recorded:
            typer.echo(f"the round's end could NOT be recorded: {e.report.record_error}", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt as e:
        typer.echo(f"{interrupted_text(e)}; what ran is kept in {where}", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    wall, l1 = time.perf_counter() - t0, os.getloadavg()
    data = {"home": str(where), "member_id": member, "start": start.to_dict(), "round": report.to_dict(),
            "wall_seconds": round(wall, 1), "load_before": [round(x, 2) for x in l0],
            "load_after": [round(x, 2) for x in l1]}
    text = "\n".join([
        "rplat demo: the v0 loop on sim6, offline",
        "",
        "set up for the demo (a weak starting checkpoint, so the round has a known baseline to beat):",
        start.render(),
        "",
        report.render(),
        "",
        timings_text(start.timings + report.timings),
        f"  demo wall time {wall:.1f} s (load average {l0[0]:.2f} before, {l1[0]:.2f} after)",
        "",
        f"home {where}; open any number's lineage with:",
        f"  RPLAT_HOME={where} uv run rplat lineage {report.comparison_id or report.round_id}"])
    emit(data, js, text)
    if report.status != "promoted":
        raise typer.Exit(1)


def _setup(where: Path):
    """The demo's platform (a plain local home at ``where``), its local owner and workspace."""
    from rplat.api.local_owner import ensure_local_owner
    from rplat.data.index import Index
    from rplat.platform import Platform
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    platform = Platform.ephemeral(where)
    with Index(platform.home / "index").locked():
        member = ensure_local_owner(platform.meta)
    return platform, member, LOCAL_WORKSPACE_ID
