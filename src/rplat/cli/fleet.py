"""`rplat fleet`: stations made from one template, grouped by site, compared across stations and sites.

  rplat fleet template t [-c station.yaml]          a template from a simulated station config
  rplat fleet create --template t -n 10 --sites 2   ten stations from t over two sites, each enrolled and checked
  rplat fleet show --template t                     the fleet by site, each station checked against t
  rplat fleet run --template t -n 20                20 trials on every station, side by side, then the comparison
  rplat fleet compare tp_...                         the comparison of a stored fleet run

Only simulated stations exist today, so a fleet needs fakes allowed (`allow_fakes: true` or RPLAT_ALLOW_FAKES=1).
`--inject-delay NAME=SECONDS` seeds a bad station for a test of the comparison: that station's policy replies arrive
late. It is recorded with the run and shown with every comparison of it.
"""
from __future__ import annotations

import math
from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def _fail(msg: str, code: int = 2) -> None:
    typer.echo(msg, err=True)
    raise typer.Exit(code)


def _ws(workspace: str | None) -> str:
    from rplat.schema import is_id
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    ws = workspace or LOCAL_WORKSPACE_ID
    if not is_id(ws, "ws"):
        raise typer.BadParameter(f"{ws!r} is not a workspace id (ws_...)", param_hint="--workspace")
    return ws


def _open(workspace: str | None, robot: str | None = None):
    """``(platform, workspace id, allow_fakes)``. With ``robot`` the fake gate is passed before anything is created
    or written; without it the home must exist already (nothing is made just to read)."""
    from rplat.config import Config, ConfigError
    from rplat.platform import Platform

    ws = _ws(workspace)
    try:
        cfg = Config.load(create_home=False)
        if robot is not None:
            from rplat.station.discovery import require_allowed

            require_allowed("robot", robot, cfg.allow_fakes)
        elif not cfg.home.is_dir():
            _fail(f"{cfg.home} holds no platform yet: nothing to read")
        return Platform(Config.load()), ws, cfg.allow_fakes
    except ConfigError as e:
        _fail(str(e))


def _template(platform, ws: str, ref: str):
    from rplat.fleet.template import TemplateError, find_template

    try:
        return find_template(platform.meta, ws, ref)
    except TemplateError as e:
        _fail(str(e))


def _open_fleet(workspace: str | None, ref: str):
    """``(platform, workspace id, allow_fakes, template)`` for a command that runs stations of a template: an
    existing home, the template, then the fake gate on its arm, before anything is written."""
    from rplat.config import ConfigError
    from rplat.station.discovery import require_allowed

    platform, ws, allow = _open(workspace)
    t = _template(platform, ws, ref)
    arms = [d.adapter for d in t.devices if d.kind == "arm"]
    if len(arms) != 1:
        _fail(f"template {t.name} has {len(arms)} arms; a simulated station has one")
    try:
        require_allowed("robot", arms[0], allow)
    except ConfigError as e:
        _fail(str(e))
    return platform, ws, allow, t


def _delays(specs: list[str], names: dict[str, str]) -> dict[str, float]:
    """``NAME=SECONDS`` for stations of the fleet: station id -> seconds. Anything else is refused by name."""
    out: dict[str, float] = {}
    for spec in specs:
        name, eq, value = spec.partition("=")
        if not eq or name not in names:
            raise typer.BadParameter(f"{spec!r}: give NAME=SECONDS for a station of the fleet "
                                     f"({', '.join(sorted(names))})", param_hint="--inject-delay")
        try:
            s = float(value)
        except ValueError:
            s = math.nan
        if not math.isfinite(s) or s < 0:
            raise typer.BadParameter(f"{spec!r}: the delay is a number of seconds >= 0", param_hint="--inject-delay")
        if names[name] in out:
            raise typer.BadParameter(f"{name} is given twice", param_hint="--inject-delay")
        out[names[name]] = s
    return out


def _check_target(target: float | None) -> None:
    if target is not None and not (math.isfinite(target) and 0 < target < 1):
        raise typer.BadParameter(f"{target} is not a success rate between 0 and 1", param_hint="--target")


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Stations from one template, grouped by site, compared across the fleet.",
                      no_args_is_help=True)
    Workspace = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")
    TemplateOpt = typer.Option(..., "--template", "-t", help="Template name or id.")

    @grp.command("template")
    def template_cmd(ctx: typer.Context, name: str = typer.Argument(..., help="The template's name."),
                     config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML), as for "
                                                 "`rplat station`, without a station name. Default: nominal sim6."),
                     workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Make a template from a simulated station config: its devices, safety profile and control rate."""
        from rplat import yamlfile
        from rplat.config import ConfigError
        from rplat.data.index import Index
        from rplat.fleet.template import TemplateError, save_template, template_from_wiring
        from rplat.station.discovery import load_wiring

        text = None
        try:
            if config is not None:
                text = Path(config).read_text(encoding="utf-8")
                d = yamlfile.load(text)
                if isinstance(d, dict) and "station" in d:
                    _fail(f"{config}: a template names no station (leave `station:` out; `rplat fleet create` "
                          "names each station)")
            wiring = load_wiring(config, text)
        except (OSError, UnicodeError) as e:
            _fail(f"{config}: cannot read the station config: {e}")
        except ConfigError as e:
            _fail(str(e))
        platform, ws, allow = _open(workspace, wiring.robot)
        try:
            t = template_from_wiring(ws, name, wiring, allow)
            t, new = save_template(platform.meta, t, Index(platform.home / "index").locked())
        except TemplateError as e:
            _fail(str(e))
        data = {"template": t.name, "template_id": t.id, "new": new, "control_hz": t.control_hz,
                "devices": [{"role": d.role, "kind": d.kind, "adapter": d.adapter} for d in t.devices]}
        text_out = (f"template {t.name} {t.id}" + ("" if new else " (already stored, unchanged)") + "\n" +
                    "\n".join(f"  {d.role}: {d.kind} {d.adapter}" for d in t.devices))
        emit(data, wants_json(ctx, as_json), text_out)

    @grp.command("create")
    def create_cmd(ctx: typer.Context, template: str = TemplateOpt,
                   n: int = typer.Option(..., "-n", "--stations", min=1, help="How many stations."),
                   sites: int = typer.Option(None, "--sites", min=1, help="Spread them over this many sites "
                                             "(site-1, site-2, ...)."),
                   site: list[str] = typer.Option([], "--site", help="A site by name, in order (instead of --sites)."),
                   prefix: str = typer.Option(None, "--prefix", help="Station names are PREFIX-01, PREFIX-02, ... "
                                              "(default: the template's name)."),
                   workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Make N stations from a template over sites, enroll each and check it matches the template."""
        from rplat.fleet import site as _site
        from rplat.fleet.template import FleetRefused, create_fleet

        if site and sites is not None and sites != len(site):
            raise typer.BadParameter(f"--sites {sites} but {len(site)} --site names", param_hint="--sites")
        names = list(site) if site else _site.default_names(sites if sites is not None else 1)
        platform, ws, allow, t = _open_fleet(workspace, template)
        try:
            done = create_fleet(platform, workspace_id=ws, template=t, n=n, sites=names, prefix=prefix,
                                allow_fakes=allow)
        except FleetRefused as e:
            _fail("fleet not made:\n" + "\n".join(f"  {r}" for r in e.reasons), 1)
        d = done.to_dict()
        lines = [f"fleet of {t.name}: {len(done.stations)} stations at {len(done.sites)} sites "
                 f"({len(done.made)} made now), each matches the template"]
        for row in d["stations"]:
            lines.append(f"  {row['site']}  {row['station']}  {row['station_id']}  snapshot {row['snapshot_id']}")
        emit(d, wants_json(ctx, as_json), "\n".join(lines))

    @grp.command("show")
    def show_cmd(ctx: typer.Context, template: str = TemplateOpt, workspace: str = Workspace,
                 as_json: bool = JsonOption) -> None:
        """The fleet by site, each station checked against its template (exit 1 if one does not match)."""
        from rplat.fleet.template import FleetRefused, fleet_stations, match
        from rplat.schema import Site, StationSnapshot
        from rplat.store.scope import scoped

        platform, ws, _ = _open(workspace)
        meta = scoped(platform.meta, ws)
        t = _template(platform, ws, template)
        try:
            stations = fleet_stations(meta, ws, t)
        except FleetRefused as e:
            _fail("\n".join(e.reasons), 1)
        rows, bad = [], 0
        for s in stations:
            site = meta.try_get(Site, s.site_id)
            diffs = match(t, meta.try_get(StationSnapshot, s.current_snapshot_id))
            bad += bool(diffs)
            rows.append({"station": s.name, "station_id": s.id, "site": site.name if site else None,
                         "snapshot_id": s.current_snapshot_id, "matches": not diffs, "differences": diffs})
        lines = [f"fleet of {t.name}: {len(rows)} stations"] + [
            f"  {r['site']}  {r['station']}  " + ("matches" if r["matches"] else "differs: " + "; ".join(r["differences"]))
            for r in rows]
        emit({"template": t.name, "template_id": t.id, "stations": rows}, wants_json(ctx, as_json), "\n".join(lines))
        if bad:
            raise typer.Exit(1)

    @grp.command("run")
    def run_cmd(ctx: typer.Context, template: str = TemplateOpt,
                trials: int = typer.Option(20, "-n", "--trials", min=1, help="Trials per station."),
                policy: str = typer.Option(None, "--policy", help="scripted (default when no --checkpoint)."),
                checkpoint: str = typer.Option(None, "--checkpoint", help="A trained checkpoint id (ck_...)."),
                seed: int = typer.Option(0, "--seed", help="Initial condition seed of the first trial; +1 each."),
                episode_s: float = typer.Option(12.0, "--episode-s", min=0.1, help="Seconds of policy control "
                                                "per trial (simulated time)."),
                workers: int = typer.Option(None, "--workers", min=1, help="Stations run side by side (default: "
                                            "every station, up to this machine's CPUs)."),
                inject_delay: list[str] = typer.Option([], "--inject-delay", help="Fault injection: NAME=SECONDS "
                                                       "delays that station's policy replies (simulated stations)."),
                target: float = typer.Option(None, "--target", help="Success rate the policy should reach; with it "
                                             "a fleet below it with no station standing out is a policy problem."),
                workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Run the same trials on every station of the fleet, then compare each station and site with the rest."""
        import os
        import time

        from rplat import slots
        from rplat.fleet import compare as fc
        from rplat.fleet.template import FleetRefused, fleet_stations, match, wiring_for
        from rplat.schema import Checkpoint, Event, StationSnapshot, Task, derived_id
        from rplat.slots.base import is_fake
        from rplat.store.scope import scoped

        if policy is not None and policy != "scripted":
            raise typer.BadParameter(f"unknown policy {policy!r}; known: scripted (a trained policy runs from "
                                     "--checkpoint)", param_hint="--policy")
        if policy is not None and checkpoint is not None:
            raise typer.BadParameter("give --policy or --checkpoint, not both", param_hint="--policy")
        _check_target(target)
        if not math.isfinite(episode_s) or episode_s <= 0:
            raise typer.BadParameter(f"{episode_s} is not a number of seconds > 0", param_hint="--episode-s")
        if seed < 0:
            raise typer.BadParameter("seeds are whole numbers >= 0", param_hint="--seed")
        platform, ws, allow, t = _open_fleet(workspace, template)
        meta = scoped(platform.meta, ws)
        robot = next(d.adapter for d in t.devices if d.kind == "arm")
        try:
            stations = fleet_stations(meta, ws, t)
        except FleetRefused as e:
            _fail("\n".join(e.reasons), 1)
        if len(stations) < 2:
            _fail(f"template {t.name} has {len(stations)} stations in its fleet; a comparison needs two (make them "
                  f"with `rplat fleet create --template {t.name} -n 10 --sites 2`)", 1)
        differ = [f"  {s.name}: {d}" for s in stations
                  for d in match(t, meta.try_get(StationSnapshot, s.current_snapshot_id))]
        if differ:
            _fail("stations that do not match the template, nothing ran:\n" + "\n".join(differ), 1)
        try:
            wirings = {s.id: wiring_for(t, s.name) for s in stations}
        except ValueError as e:
            _fail(str(e))
        delays = _delays(inject_delay, {s.name: s.id for s in stations})
        if delays and not is_fake(slots.adapters("robot").get(robot)):
            _fail(f"fault injection is for simulated stations only; {robot!r} is not one")
        if checkpoint is not None:
            ck = meta.try_get(Checkpoint, checkpoint)
            if ck is None:
                raise typer.BadParameter(f"no checkpoint {checkpoint} in workspace {ws}", param_hint="--checkpoint")
            task = meta.try_get(Task, ck.task_id)
            if task is None:
                _fail(f"checkpoint {checkpoint} is for task {ck.task_id}, which is not in the store")
            policy_name = None
        else:
            task, ck = fc.scripted_checkpoint(platform, ws, wirings[stations[0].id], allow)
            policy_name = "scripted"
        try:
            plan = fc.fleet_plan(workspace_id=ws, task=task, template=t, stations=stations, checkpoint_id=ck.id,
                                 trials=trials, seed=seed)
        except fc.ResultError as e:
            _fail(str(e))
        n_workers = workers or min(len(stations), os.cpu_count() or 1)
        meta.put(plan)
        meta.put(Event(id=derived_id("ev", plan.id, fc.RUN_EVENT), workspace_id=ws, type=fc.RUN_EVENT, data={
            "plan_id": plan.id, "template_id": t.id, "checkpoint_id": ck.id, "trials": trials, "seed": seed,
            "episode_s": episode_s, "workers": n_workers, "delays": delays}))  # the fault is recorded before it runs
        t0 = time.monotonic()
        runs = fc.run_fleet(platform, plan, workspace_id=ws, wirings=wirings, episode_s=episode_s, allow_fakes=allow,
                            policy_name=policy_name, workers=n_workers, delays=delays)
        took = time.monotonic() - t0
        _, why = fc.record_trials(meta, plan, runs)
        meta.put(Event(id=derived_id("ev", plan.id, "fleet_run_ended"), workspace_id=ws, type="fleet_run_ended",
                       data={"plan_id": plan.id, "seconds": took, "unjudged": {str(k): v for k, v in why.items()},
                             "stations": [{"station_id": r.station_id, "name": r.name, "seconds": r.seconds,
                                           "session_id": (r.result or {}).get("session_id"), "error": r.error,
                                           "stopped": (r.result or {}).get("stopped")} for r in runs]}))
        cmp = fc.load_comparison(platform.meta, ws, plan.id, target=target)
        per = [r.seconds for r in runs]
        timing = {"seconds": took, "workers": n_workers, "station_seconds": {r.name: r.seconds for r in runs},
                  "station_seconds_max": max(per), "load_average": list(os.getloadavg())}
        data = {**cmp.to_dict(), "template": t.name, "timing": timing,
                "errors": {r.name: r.error for r in runs if r.error},
                "stopped": {r.name: r.result.get("stopped") for r in runs if r.result and r.result.get("stopped")}}
        lines = [f"fleet {t.name}: {len(stations)} stations x {trials} trials in {took:.1f} s with {n_workers} "
                 f"workers (slowest station {max(per):.1f} s, load {os.getloadavg()[0]:.2f})", cmp.text()]
        for r in runs:
            if r.error or (r.result and r.result.get("stopped")):
                lines.append(f"  {r.name} did not finish: {r.error or r.result.get('stopped')}")
        emit(data, wants_json(ctx, as_json), "\n".join(lines))
        if any(r.error or (r.result and r.result.get("stopped")) for r in runs):
            raise typer.Exit(1)

    @grp.command("compare")
    def compare_cmd(ctx: typer.Context, plan: str = typer.Argument(..., help="The fleet run's trial plan (tp_...)."),
                    target: float = typer.Option(None, "--target", help="Success rate the policy should reach."),
                    workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """The comparison of a stored fleet run: each station and site against the rest, with intervals."""
        from rplat.fleet import compare as fc

        _check_target(target)
        platform, ws, _ = _open(workspace)
        try:
            cmp = fc.load_comparison(platform.meta, ws, plan, target=target)
        except fc.ResultError as e:
            _fail(f"refused: {e}", 1)
        emit(cmp.to_dict(), wants_json(ctx, as_json), cmp.text())

    app.add_typer(grp, name="fleet")
