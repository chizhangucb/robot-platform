"""`rplat accept`: the acceptance report for one station, one document that signs it off or says why not.

  rplat accept --station sim6 --min-success 0.3                  # the bundled sim6 config, the owner's bar
  rplat accept --station sim7 --policy http --min-success 0.3    # another arm, the policy behind a server
  rplat accept --station sim6 --config my.yaml --min-success 0.3 # a station config file

It reads what the station runs and why (its promotion history and the comparison that promoted it), checks the
checkpoint verifies on this host, runs the regression suite on it now (``--cases`` fixed cases from ``--seed``, the
same cases every time), shows the twin when there is one, and writes the report under
``<home>/reports/acceptance/<station id>/``. Every number in it names the record it was read from:
``rplat lineage <record>`` opens its chain. See ``rplat.eval.acceptance`` for each check.

Simulated stations only run with fakes allowed (``RPLAT_ALLOW_FAKES=1`` or ``allow_fakes: true``).

Exit codes: 0 accepted, 1 not accepted (the report says why), 2 refused before anything ran (bad input, an unknown
config, fakes not allowed), 4 the report was recorded but its document could not be written.
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat import stop_signals
from rplat.cli import JsonOption, emit, wants_json


def register(app: typer.Typer) -> None:
    from rplat.eval import regression as rg

    @app.command("accept")
    def accept(ctx: typer.Context,
               station: str = typer.Option(..., "--station", help="The station's name (as enrolled)."),
               config: str = typer.Option(None, "--config", "-c", help="Station config: a bundled name (sim6, sim7) "
                                          "or a path to a station .yaml (default: the bundled one named --station)."),
               policy: str = typer.Option(None, "--policy", help="Where the policy runs: a bundled name (local, http) "
                                          "or a path to a policy runtime .yaml (default: the station config's)."),
               cases: int = typer.Option(rg.DEFAULT_CASES, "--cases", help="Regression suite cases (one seed each)."),
               seed: int = typer.Option(rg.DEFAULT_FIRST_SEED, "--seed", help="The suite's first case seed."),
               episode_s: float = typer.Option(rg.DEFAULT_EPISODE_S, "--episode-s", help="Seconds per case."),
               min_success: float = typer.Option(None, "--min-success",
                                                 help="The bar: the regression suite passes when the success rate's "
                                                 "95% lower bound is at least this. Required: the bar is the "
                                                 "station owner's, never a default."),
               workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
               as_json: bool = JsonOption) -> None:
        """Write the acceptance report for STATION: accepted only when every check passes."""
        with stop_signals.as_interrupt(), stop_signals.watching():
            _accept(ctx, station, config, policy, rg.RegressionSuite(first_seed=seed, cases=cases, episode_s=episode_s,
                                                                     min_success=min_success), workspace, as_json)


def _accept(ctx, station, config, policy, suite, workspace, as_json) -> None:
    from rplat.cli.demo import demo_wiring
    from rplat.config import Config, ConfigError
    from rplat.eval.acceptance import AcceptanceRefused, ReportNotWritten, build_report, write_report
    from rplat.platform import Platform
    from rplat.schema import Event
    from rplat.schema.ids import is_id
    from rplat.station.discovery import require_allowed
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    js = wants_json(ctx, as_json)
    try:
        wiring, used = demo_wiring(config or station, policy)
        if wiring.station != station:
            raise ValueError(f"the station config {used['station']['file']} is for station {wiring.station!r}, not "
                             f"{station!r}")
        problems = suite.problems()
        if problems:
            raise ValueError("the regression suite does not check: " + "; ".join(problems))
        if workspace is not None and not is_id(workspace, "ws"):
            raise ValueError(f"{workspace!r} is not a workspace id")
        cfg = Config.load(create_home=False)
        require_allowed("robot", wiring.robot, cfg.allow_fakes)
        platform = Platform(Config.load())
    except (ValueError, ConfigError) as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    say = (lambda m: None) if js else (lambda m: typer.echo(m, err=True))
    ws = LOCAL_WORKSPACE_ID if workspace is None else workspace
    rep = None
    try:
        rep = build_report(platform, station=station, workspace_id=ws, wiring=wiring, suite=suite,
                           allow_fakes=cfg.allow_fakes, progress=say)
        rep = write_report(platform, rep)
    except AcceptanceRefused as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    except ReportNotWritten as e:
        emit(e.report.to_dict() | {"config": used}, js, e.report.render())
        typer.echo(str(e), err=True)
        raise typer.Exit(4) from None
    except KeyboardInterrupt as e:
        rep = rep if rep is not None else getattr(e, "acceptance_report", None)
        rid = rep.report_id if rep is not None else None
        if rid is not None and platform.meta.try_get(Event, rid) is not None:
            told = f"report {rid} is recorded as not written (no document)"
        elif rep is not None and rep.regression_event_id is not None:
            told = (f"no report was recorded; the regression suite's verdict is recorded as "
                    f"{rep.regression_event_id}")
        else:
            told = "no report was recorded (trials the suite already ran stay recorded, with no verdict)"
        typer.echo(f"interrupted: {type(e).__name__}; {told}", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    try:
        text = "\n".join([rep.render(), f"report {Path(rep.files['md']['path'])}",
                          f"recorded as {rep.report_id}: rplat lineage {rep.report_id}"])
        emit(rep.to_dict() | {"config": used}, js, text)
    except KeyboardInterrupt as e:  # the report is recorded and written: say so, even if the rest was cut
        typer.echo(f"interrupted: {type(e).__name__}; report {rep.report_id} is recorded and written "
                   f"({rep.verdict}): rplat lineage {rep.report_id}", err=True)
        raise typer.Exit(stop_signals.exit_code(e)) from None
    if not rep.accepted:
        raise typer.Exit(1)
