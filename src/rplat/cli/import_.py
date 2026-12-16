"""`rplat import`: bring data from outside into the platform as raw sessions, through the same gate as captured data."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

MB = 1_000_000
HUB_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _station_for(platform: Any, workspace: str, origin: str, revision: str, role: str, joints: tuple[str, ...], fps: float,
                 units: str):
    """The station and snapshot an imported dataset's sessions point at: no devices were used, so the 'device' is
    the source itself, named by where it came from and its revision."""
    from rplat.schema import DeviceBinding, StationSnapshot
    from rplat.station.snapshot import current_snapshot, ensure_station, save_snapshot

    station = ensure_station(platform.meta, f"import:{origin}"[:120], workspace)
    dev = DeviceBinding(role=role, kind="arm", adapter="lerobot_import", serial=f"{origin}@{revision}"[:200],
                        params={"units": units}, joint_names=joints, command_space="joint_position")
    cur = current_snapshot(platform.meta, station)
    snap = StationSnapshot(workspace_id=workspace, station_id=station.id, version=(cur.version + 1) if cur else 1,
                           devices=(dev,), control_hz=fps)
    return station, save_snapshot(platform.meta, station, snap)


def _import_task(meta: Any, workspace: str, origin: str, revision: str, texts: list[str]) -> Any:
    """The task recorded for one imported dataset revision, made on first use (CHI-1006): imported episodes carry
    no task of their own, so a revision recipe needs a task id to be written for them. One per workspace, origin and
    revision, at an id derived from them, so a re-import finds the same one. Its name and instruction are the
    dataset's own task text when it states exactly one; it states no success rule, and says so."""
    from rplat.schema import Task
    from rplat.schema.ids import derived_id

    tid = derived_id("task", workspace, origin, revision)
    found = meta.try_get(Task, tid)
    if found is not None:
        return found
    one = sorted({t.strip() for t in texts if t and t.strip()})
    text = one[0] if len(one) == 1 else ""
    task = Task(id=tid, workspace_id=workspace, key=f"import.{tid.split('_', 1)[1]}",
                name=text or f"imported from {origin}"[:200], instruction=text,
                success_criteria="none stated: imported data, recorded outside rplat")
    try:
        return meta.put(task)
    except ValueError:  # another import of the same dataset put it first
        found = meta.try_get(Task, tid)
        if found is None:
            raise
        return found


def _already(idx: Any, origin: str, revision: str) -> list[str]:
    """Sessions already imported from this origin and revision."""
    from rplat.data.index import IMPORT_EVENT

    found = set()
    for r in idx.rows("event"):
        if r["type"] == IMPORT_EVENT:
            d = json.loads(r["record_json"]).get("data", {})
            if d.get("origin") == origin and d.get("revision") == revision:
                found.add(r["session_id"])
    return sorted(found)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Import data from outside as raw sessions.", no_args_is_help=True)

    @grp.command("lerobot")
    def lerobot(
        ctx: typer.Context,
        source: str = typer.Argument(..., help="A LeRobot dataset folder, or a public hub dataset id (org/name)."),
        revision: str = typer.Option("main", "--revision", help="Hub branch or commit (pinned to its commit hash)."),
        group: str = typer.Option("episode", "--group", help="'episode': one session per episode (default); "
                                  "'dataset': all episodes in one session, so a split keeps them on one side."),
        limit: int = typer.Option(1_000_000, "--limit", min=1, help="Import at most this many episodes."),
        role: str = typer.Option("follower", "--role", help="Device role the arm gets in the sessions."),
        episode_source: str = typer.Option(None, "--source", help="real or sim. Required unless the dataset's "
                                           "meta/info.json states it: a name is never taken as evidence."),
        units: str = typer.Option(None, "--units", help="radians, degrees (converted to radians) or raw (kept, "
                                  "unit unknown). Required unless the dataset's metadata states its unit: "
                                  "nothing is assumed."),
        joints: str = typer.Option(None, "--joints", help="Comma separated joint names, when the dataset has none."),
        skip_bad: bool = typer.Option(False, "--skip-bad", help="Import the good episodes and record the refused "
                                      "ones, instead of refusing the whole dataset."),
        reimport: bool = typer.Option(False, "--reimport", help="Import again even if this revision is already in."),
        max_mb: int = typer.Option(200, "--max-mb", min=1, help="Hub: refuse to fetch more than this many MB."),
        workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
        as_json: bool = JsonOption,
        index: Path = typer.Option(None, "--index", help="Index directory (default: <home>/index)."),
        raw_dir: Path = typer.Option(None, "--raw-dir", help="Where raw files go (default: <home>/sessions)."),
    ) -> None:
        """Import a LeRobot dataset as sessions. Each session goes through the integrity gate; an episode a failed
        check names is flagged invalid in the index. Exit 0 when every session passed, 1 when any failed, 2 when
        the dataset or the fetch is refused. No code from the dataset is ever run, and no video is read."""
        from rplat.adapters.data_source.lerobot_import import FetchRefused, fetch_dataset
        from rplat.config import Config

        cfg = Config.load()
        fetched = None
        path = Path(source).expanduser()
        if path.is_dir():
            root, origin, rev = path, None, None
        elif HUB_REPO.match(source) and not source.startswith((".", "/", "~")):
            try:
                fetched = fetch_dataset(source, cfg.home / "imports", revision=revision, max_bytes=max_mb * MB)
            except FetchRefused as e:
                raise _refuse(str(e)) from None
            except Exception as e:  # noqa: BLE001 - a network failure is a refusal with its reason, never a traceback
                raise _refuse(f"could not read the hub: {type(e).__name__}: {e}") from None
            root, origin, rev = fetched.root, f"hf:{source}", fetched.commit
        else:
            raise _refuse(f"{source!r} is neither a dataset folder nor a hub dataset id (org/name)")
        try:
            _import(ctx, cfg, root, origin, rev, fetched, group=group, limit=limit, role=role,
                    episode_source=episode_source, units=units, joints=joints, skip_bad=skip_bad, reimport=reimport,
                    workspace=workspace, as_json=as_json, index=index, raw_dir=raw_dir)
        finally:
            if fetched is not None:  # no cache: the download is never reused, refused or not (its hashes are recorded)
                _remove_download(fetched.root, cfg.home / "imports")

    app.add_typer(grp, name="import")


def _refuse(msg: str) -> "typer.Exit":
    typer.echo(f"refused: {msg}", err=True)
    return typer.Exit(2)


def _remove_download(root: Path, imports: Path) -> None:
    """Remove a hub download, only ever inside ``<home>/imports``."""
    import shutil

    root, imports = Path(root).resolve(), Path(imports).resolve()
    if imports in root.parents:
        shutil.rmtree(root, ignore_errors=True)


def _import(ctx: Any, cfg: Any, root: Path, origin: str | None, rev: str | None, fetched: Any, *, group: str,
            limit: int, role: str, episode_source: str | None, units: str | None, joints: str | None, skip_bad: bool,
            reimport: bool, workspace: str | None, as_json: bool, index: Path | None, raw_dir: Path | None) -> None:
    from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport
    from rplat.data.index import Index
    from rplat.data.source_ingest import SinkRefused, Target, import_sessions, validate_episodes
    from rplat.platform import Platform
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    try:
        src = LeRobotImport(root, origin=origin, revision=rev, role=role, source=episode_source, units=units,
                            joints=[j.strip() for j in joints.split(",")] if joints else None, skip_bad=skip_bad)
        prov = src.provenance()
        eps = list(src.episodes(limit))
        rates = src.rates_hz(limit)  # each session's stated rate: recorded_hz of an rplat export, else fps (CHI-1025)
    except ImportRefused as e:
        raise _refuse("the dataset cannot be imported: " + "; ".join(e.reasons)) from None
    if not eps:
        raise _refuse("no episodes to import")
    if group == "dataset" and len(set(rates)) > 1:
        raise _refuse(f"the episodes were recorded at {sorted(set(rates))} Hz (recorded_hz), and one session states "
                      "one rate: import with --group episode")
    try:
        validate_episodes(eps)  # everything is checked before a station, a snapshot or a byte is written
    except SinkRefused as e:
        raise _refuse(str(e)) from None
    platform = Platform(cfg)
    idx = Index(index or cfg.home / "index")
    def once() -> None:  # checked first, and again under the index lock right before the switch
        found = _already(idx, src.origin, src.revision)
        if found and not reimport:
            raise ValueError(f"{src.origin}@{src.revision[:19]} is already imported ({len(found)} sessions, e.g. "
                             f"{found[0]}); pass --reimport to import it again")

    try:
        once()
    except ValueError as e:
        raise _refuse(str(e)) from None
    ws = workspace or LOCAL_WORKSPACE_ID
    one = sorted(set(rates))
    station, snap = _station_for(platform, ws, src.origin, src.revision, role, src.joints,
                                 one[0] if len(one) == 1 else src.fps, prov["units"])
    target = Target(workspace_id=ws, station_id=station.id, snapshot_id=snap.id, snapshot_digest=snap.digest,
                    raw_dir=raw_dir or cfg.home / "sessions")
    swept: list[str] = []
    outcome: dict[str, Any] = {"committed": False, "sessions": []}  # this import's own result, even when it raises
    t0 = time.perf_counter()
    try:
        results = import_sessions(eps, target, prov, idx, nominal_hz=src.fps, group=group, meta=platform.meta,
                                  report=swept, exclusive=once, outcome=outcome,
                                  episode_hz=rates)  # one index switch, or nothing
    except (KeyboardInterrupt, Exception) as e:  # noqa: BLE001 - say why, and whether this import is in
        stopped = isinstance(e, KeyboardInterrupt)
        why = str(e) if isinstance(e, (SinkRefused, ValueError)) else f"{type(e).__name__}: {e}"
        for line in swept:  # what the sweep did to other imports (a quarantine to review) is said whatever happens
            typer.echo(f"  {line}", err=True)
        if outcome.get("committed") is True:
            typer.echo(f"{'interrupted' if stopped else 'failed'} after the import was committed: "
                       f"{len(outcome['sessions'])} sessions are in the index"
                       + ("" if stopped else f": {why}"), err=True)
            raise typer.Exit(130 if stopped else 1) from None
        if outcome.get("committed") is None:
            typer.echo(f"{'interrupted' if stopped else 'failed'}, and the index cannot be read to tell whether the "
                       f"import is in (the next import or rebuild decides): {why}", err=True)
            raise typer.Exit(130 if stopped else 1) from None
        if stopped:
            typer.echo("interrupted: nothing was imported (what was written is removed, now or by the next import or "
                       "rebuild)", err=True)
            raise typer.Exit(130) from None
        raise _refuse(f"nothing was imported: {why}") from None
    took = time.perf_counter() - t0
    try:
        task = _import_task(platform.meta, ws, src.origin, src.revision, [e.task for e in eps])
    except Exception as e:  # noqa: BLE001 - the import is in; say that the task is not, and why
        typer.echo(f"imported and committed ({len(results)} sessions), but its task could not be recorded "
                   f"({type(e).__name__}: {e}); a revision recipe needs a task id for these episodes", err=True)
        raise typer.Exit(1) from None
    written = [r.written for r in results]
    data_s = sum(w.data_seconds for w in written)
    failed = [r for r in results if not r.gate_passed]
    out = {"origin": src.origin, "revision": src.revision, "license": src.license or "unknown",
           "license_source": src.license_source, "license_stated": prov["license_stated"],
           "units": prov["units"], "units_basis": prov["units_basis"],
           "source": prov["source"], "source_basis": prov["source_basis"], "warnings": prov["warnings"],
           "license_conflict": prov["license_conflict"], "swept": swept, "task_id": task.id, "task": task.name,
           "fps": src.fps, "rates_hz": sorted(set(rates)), "frame_times": prov["frame_times"],
           "imported_at_ns": written and _imported_at(written[0].path),
           "episodes_imported": sum(len(w.episode_ids) for w in written),
           "episodes_refused": prov["refused_episodes"], "not_imported": prov["not_imported"]["video_or_image_features"],
           "fetched_bytes": fetched.bytes if fetched else 0, "data_seconds": data_s, "import_seconds": took,
           "rate_x_real_time": data_s / took if took else None,
           "sessions": [{"session_id": r.written.session_id, "episodes": list(r.written.episode_ids),
                         "frames": r.written.frames, "gate": "pass" if r.gate_passed else "fail",
                         "failed_checks": list(r.failed_checks), "flagged_invalid": list(r.flagged),
                         "raw": str(r.written.path)} for r in results]}
    emit(out, wants_json(ctx, as_json), _render(out, fetched))
    if failed:
        raise typer.Exit(1)


def _imported_at(path: Path) -> int | None:
    from rplat.data.session import SessionReader

    for e in SessionReader(path).events():
        if e["type"] == "source_import":
            return e["data"].get("imported_at_ns")
    return None


def _render(d: dict, fetched: Any) -> str:
    when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime((d["imported_at_ns"] or 0) / 1e9))
    lines = [*(f"  {x}" for x in d["swept"]),
             f"imported {d['episodes_imported']} episodes as {len(d['sessions'])} sessions from {d['origin']}",
             f"  revision {d['revision']}",
             f"  licence {d['license']} (from {d['license_source']})  imported {when}",
             "  rights: " + ("recorded; no export is allowed until a person labels one"
                             if d["license"] != "unknown" else
                             "licence UNKNOWN, recorded as such: no export is allowed until a workspace admin labels "
                             "the licence and then an export (ADR 0016)")]
    lines.append(f"  source {d['source']} ({d['source_basis']})")
    if d["rates_hz"] == [d["fps"]] and d["frame_times"] == "timestamp":
        lines.append(f"  rate {d['fps']:g} Hz (meta/info.json fps, stated as is by each session)")
    else:  # an rplat export that states each episode's recorded rate (CHI-1025)
        lines.append(f"  rate {', '.join(f'{x:g}' for x in d['rates_hz'])} Hz: each session states its episode's "
                     f"recorded_hz with its capture times ({d['frame_times']}); exported at {d['fps']:g} fps")
    lines.append(f"  task {d['task_id']} ({d['task']}): the episodes have no task of their own; a revision recipe "
                 "with this task id picks them")
    lines.append(f"  units {d['units']} ({d['units_basis']})")
    for w in d["warnings"]:
        lines.append(f"  WARNING: {w}")
    if d["license_conflict"]:
        lines.append("  the README and info.json name different licences: treated as unknown")
    if d["units"] == "unknown":
        lines.append("  NOTE: the numbers are kept raw and the gate's motion tolerances are in radians, so its motion "
                     "checks do not fit this data")
    if fetched:
        lines.append(f"  fetched {fetched.bytes / MB:.2f} MB of data files (skipped: "
                     f"{len(fetched.skipped)} other files, never videos or code)")
    if d["not_imported"]:
        lines.append(f"  not imported (no video decoder): {', '.join(d['not_imported'])}")
    for k, why in d["episodes_refused"].items():
        lines.append(f"  REFUSED episode {k}: {why}")
    lines.append("sessions")
    for s in d["sessions"]:
        tail = f"  failed: {', '.join(s['failed_checks'])}" if s["gate"] == "fail" else ""
        lines.append(f"  {s['session_id']}  {len(s['episodes'])} ep  {s['frames']:>5} frames  gate {s['gate']}{tail}")
    n_fail = sum(1 for s in d["sessions"] if s["gate"] == "fail")
    lines.append(f"gate: {len(d['sessions']) - n_fail} passed, {n_fail} failed"
                 + ("  (failing episodes are flagged invalid in the index)" if n_fail else ""))
    rate = f"{d['rate_x_real_time']:.0f}x real time" if d["rate_x_real_time"] else "n/a"
    lines.append(f"{d['data_seconds']:.1f} s of data in {d['import_seconds']:.2f} s (write, index and gate): {rate}")
    return "\n".join(lines)
