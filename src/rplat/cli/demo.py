"""`rplat demo`: the v0 loop on a simulated station, offline, in a fresh home, in minutes.

  uv run rplat demo                     # a new home under <home>/demos/, then the round
  uv run rplat demo --home /tmp/d1      # or this (new or empty) directory
  uv run rplat demo --station sim7 --policy http    # another arm, the policy behind a server: config only

Which station and where its policy runs are config files, never code (B01): ``--station`` names a bundled station
config (``rplat/assets/stations/<name>.yaml``: sim6, sim7) or gives a path to one, ``--policy`` names a bundled policy
runtime (``rplat/assets/policies/<name>.yaml``: local, http) or a path. The report names both files and their sha256.

What it does, on the configured station (default ``sim6``) in sim time, through the same functions as ``rplat round``:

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
STATIONS_DIR = "stations"  # under rplat/assets
POLICIES_DIR = "policies"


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


def config_file(which: str, kind: str) -> Path:
    """The config file ``which`` names: a path to a file, else a bundled one (``rplat/assets/<kind>/<which>.yaml``).
    Anything else is refused, naming what is bundled."""
    from rplat import assets

    what = {STATIONS_DIR: "station", POLICIES_DIR: "policy"}[kind]
    bundled = assets.HERE / kind
    p = Path(which)
    if p.suffix in (".yaml", ".yml") or len(p.parts) > 1:
        if not p.is_file():
            raise ValueError(f"{what} config {which!r} is not a file")
        return p
    known = sorted(f.stem for f in bundled.glob("*.yaml"))
    if which not in known:
        raise ValueError(f"no bundled {what} config {which!r}; bundled: {known} (or give a path to a .yaml file)")
    return bundled / f"{which}.yaml"


def demo_wiring(station: str, policy: str | None) -> tuple[object, dict[str, dict[str, str]]]:
    """The station config (``--station``) with the policy runtime (``--policy``) in it, and which files they came
    from with their sha256. A file that does not parse or check is refused (``ValueError``)."""
    import dataclasses
    import hashlib

    import yaml

    from rplat import yamlfile
    from rplat.station.discovery import check_policy_runtime, load_wiring

    def read(f: Path) -> tuple[str, str]:  # read once: the bytes hashed are the bytes parsed
        try:
            data = f.read_bytes()
            return data.decode("utf-8"), hashlib.sha256(data).hexdigest()
        except (OSError, UnicodeError) as e:
            raise ValueError(f"{f}: cannot read the config: {' '.join(str(e).split())}") from None

    sfile = config_file(station, STATIONS_DIR)
    text, sha = read(sfile)
    wiring = load_wiring(sfile, text=text)
    used = {"station": {"file": str(sfile), "sha256": sha}}
    if policy is not None:
        pfile = config_file(policy, POLICIES_DIR)
        text, sha = read(pfile)
        try:
            raw = yamlfile.load(text)
        except yaml.YAMLError as e:
            raise ValueError(f"{pfile}: cannot read the policy config: {' '.join(str(e).split())}") from None
        wiring = dataclasses.replace(wiring, policy=check_policy_runtime(raw, f"{pfile}"))
        used["policy"] = {"file": str(pfile), "sha256": sha}
    return wiring, used


def policy_runs(meta: object) -> list[dict[str, object]]:
    """Where the policy ran in every session the demo ran a policy in, read from the ``policy_selected`` events."""
    from rplat.schema import Event

    return [dict(e.data.get("runs") or {}) | {"session_id": e.data.get("session_id")}
            for e in meta.find(Event, type="policy_selected")]


def register(app: typer.Typer) -> None:
    @app.command("demo")
    def demo(ctx: typer.Context,
             home: Path = typer.Option(None, "--home", help="A new or empty directory for the demo's home "
                                       "(default: a new one under <home>/demos/)."),
             start_episodes: int = typer.Option(START_EPISODES, "--start-episodes", min=1,
                                                help="Takes behind the starting checkpoint."),
             episodes: int = typer.Option(30, "--episodes", "-n", min=1, help="Takes the round collects."),
             pairs: int = typer.Option(30, "--pairs", min=1, help="Paired trials in the round's comparison."),
             station: str = typer.Option("sim6", "--station", help="Station config: a bundled name (sim6, sim7) "
                                         "or a path to a station .yaml."),
             policy: str = typer.Option(None, "--policy", help="Where the policy runs: a bundled name (local, "
                                        "http) or a path to a policy runtime .yaml (default: the station config's)."),
             as_json: bool = JsonOption) -> None:
        """Run the v0 loop offline on a simulated station: a starting checkpoint, then one round from baseline to
        promotion."""
        with stop_signals.as_interrupt(), stop_signals.watching():
            _demo(ctx, home, start_episodes, episodes, pairs, as_json, station, policy)


def _demo(ctx, home, start_episodes, episodes, pairs, as_json, station="sim6", policy=None) -> None:
    import os

    from rplat.cli.round import interrupted_text, timings_text
    from rplat.improve.round import RoundRefused, RoundSettings, RoundStopped, run_round, start_station

    js = wants_json(ctx, as_json)
    say = (lambda m: None) if js else (lambda m: typer.echo(m, err=True))
    try:
        where = fresh_home(home)
        wiring, used = demo_wiring(station, policy)
    except ValueError as e:
        typer.echo(f"refused: {e}", err=True)
        raise typer.Exit(2) from None
    t0, l0 = time.perf_counter(), os.getloadavg()
    say(f"demo home {where}")
    say(f"station {wiring.station} (robot {wiring.robot}) from {used['station']['file']}; policy runs "
        f"{dict(wiring.policy) or 'in process'}")
    platform, member, ws = _setup(where)
    try:
        start = start_station(platform, member_id=member, workspace_id=ws, recipe=starter_recipe(),
                              episodes=start_episodes, allow_fakes=True, progress=say, station=wiring.station,
                              wiring=wiring)
        report = run_round(platform, member_id=member, workspace_id=ws, allow_fakes=True, progress=say,
                           settings=RoundSettings(station=wiring.station, episodes=episodes, pairs=pairs),
                           wiring=wiring)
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
    runs = policy_runs(platform.meta)
    data = {"home": str(where), "member_id": member, "station": wiring.station, "robot": wiring.robot,
            "config": used, "policy_runs": runs, "start": start.to_dict(), "round": report.to_dict(),
            "wall_seconds": round(wall, 1), "load_before": [round(x, 2) for x in l0],
            "load_after": [round(x, 2) for x in l1]}
    where_ran = sorted({str(r.get("adapter")) for r in runs})
    remote = [r for r in runs if r.get("adapter") != "in_process"]
    text = "\n".join([
        f"rplat demo: the v0 loop on {wiring.station} (robot {wiring.robot}), offline",
        f"  station config {used['station']['file']} (sha256 {used['station']['sha256'][:12]})"
        + (f"; policy config {used['policy']['file']} (sha256 {used['policy']['sha256'][:12]})"
           if "policy" in used else ""),
        f"  the policy ran {', '.join(where_ran) or 'nowhere'} in {len(runs)} sessions"
        + (f"; over the server: round trip p99 up to {max(float(r['p99_ms']) for r in remote):.3f} ms, server "
           f"{remote[0].get('server_version')}" if remote else ""),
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
