"""`rplat station`: enroll a station, print its snapshot hash, check it before use, restore its calibration.

Only simulated stations (`sim6`) exist today; a real station's discovery plugs in beside `SimStation`. A simulated
station needs fakes allowed (`allow_fakes: true` in rplat.yaml or RPLAT_ALLOW_FAKES=1), like any fake.

  rplat station enroll sim6            record the devices, reference images, calibration file and first snapshot
  rplat station snapshot sim6          print the hash of the station as it is now
  rplat station check sim6             pass, or a named block (exit 1)
  rplat station restore sim6 -r follower   write the calibration file back to the device
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

TARGETS = ("sim6",)


class _Ctx:
    def __init__(self, target: str, config: Path | None, workspace: str | None):
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform
        from rplat.station import calibration as cal
        from rplat.station.discovery import load_wiring, require_allowed
        from rplat.station.folder import station_folder
        from rplat.data.index import Index
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID, ensure_station

        if target not in TARGETS:
            raise typer.BadParameter(f"unknown station {target!r}; known: {', '.join(TARGETS)}", param_hint="STATION")
        try:
            cfg = Config.load(create_home=False)
            self.allow_fakes = cfg.allow_fakes
            # the fake gate, before the platform opens its store or anything is created or written
            require_allowed("robot", "sim6", self.allow_fakes)
            self.wiring = load_wiring(config)
            self.platform = Platform(Config.load())  # creates the home folder, only now the gate has passed
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        self.workspace = workspace or LOCAL_WORKSPACE_ID
        self.name = target
        self.station = ensure_station(self.platform.meta, target, self.workspace,
                                      Index(self.platform.home / "index").locked())
        self.dir = station_folder(self.platform, self.workspace, self.station.id)
        self.files = cal.CalibrationFile(self.dir / "calibration", self.station.id, self.workspace)
        self.device = cal.SimCalibrationDevice(self.dir / "device")

    def live(self, nominal: bool = False):
        from rplat.config import ConfigError
        from rplat.station.discovery import SimStation

        try:
            sim = SimStation(self.wiring.nominal() if nominal else self.wiring, self.allow_fakes)
            sim.safety_profile()  # settings that do not fit the arm are a config error, before anything opens
            return sim
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None


def _live_snapshot(ctx: _Ctx, live, version: int):
    from rplat.station import snapshot as snap

    return snap.live_snapshot(ctx.platform.meta, ctx.platform.blob, ctx.station, live.found(), ctx.device,
                              ctx.wiring.control_hz, version, safety_profile=live.safety_profile())


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Station devices, snapshot and health.", no_args_is_help=True)
    Target = typer.Argument(..., help=f"Which station: {', '.join(TARGETS)}.")
    Config = typer.Option(None, "--config", "-c", help="Station config (YAML): cameras, renderer, size, control_hz, safety.")
    Workspace = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")

    @grp.command("enroll")
    def enroll(ctx: typer.Context, target: str = Target, config: Path = Config, workspace: str = Workspace,
               replace: bool = typer.Option(False, "--replace", help="Replace the approved calibration and reference "
                                            "images of an enrolled station that differs from the device."),
               as_json: bool = JsonOption) -> None:
        """Record the station as it should be: its devices by serial, one reference image per camera role, the
        calibration file, and a snapshot. A simulated station always enrolls with its nominal wiring."""
        from rplat.data.index import Index
        from rplat.station import snapshot as snap

        c = _Ctx(target, config, workspace)
        with c.live(nominal=True) as live, Index(c.platform.home / "index").locked():  # as a run's first-use enrol
            try:
                done = snap.enroll(c.platform.meta, c.platform.blob, c.station, live.found(), live.sensors, c.files,
                                   c.device, c.wiring.control_hz, replace=replace,
                                   safety_profile=live.safety_profile())
            except (snap.EnrollRefused, snap.BundleError) as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(1) from None
        saved = done.snapshot
        bundle = snap.latest_bundle(c.platform.blob, c.station.id)
        data = {"station": target, "station_id": c.station.id, "snapshot_id": saved.id, "version": saved.version,
                "digest": saved.digest, "camera_bundle_version": bundle.version, "cameras": [x.role for x in bundle.cameras], "replaced": done.replaced}
        emit(data, wants_json(ctx, as_json), "\n".join([f"enrolled {target}: snapshot v{saved.version} {saved.digest}"]
                                                        + [f"  replaced: {r}" for r in done.replaced]))

    @grp.command("snapshot")
    def snapshot(ctx: typer.Context, target: str = Target, config: Path = Config, workspace: str = Workspace,
                 save: bool = typer.Option(False, "--save", help="Store it as the station's current snapshot "
                                           "when it differs."), as_json: bool = JsonOption) -> None:
        """Print the hash of the station as it is now (devices, calibration, camera bundle)."""
        from rplat.station import snapshot as snap

        c = _Ctx(target, config, workspace)
        cur = snap.current_snapshot(c.platform.meta, c.station)
        try:
            with c.live() as live:
                s = _live_snapshot(c, live, 1 if cur is None else cur.version)
                changed = cur is not None and cur.digest != s.digest
                if changed:
                    s = _live_snapshot(c, live, cur.version + 1)
        except snap.BundleError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        out = {"station": target, "digest": s.digest, "version": s.version, "enrolled_digest": cur.digest if cur else None,
               "changed": cur is None or changed, "changes": snap.diff_snapshots(cur, s) if changed else [],
               "dependents": snap.dependents(c.platform.meta, cur.id) if changed else []}
        if save:
            saved = snap.save_snapshot(c.platform.meta, c.station, s)
            out["saved"] = saved.id
        text = s.digest
        if changed:
            text += "\nchanged since enrollment: " + "; ".join(out["changes"])
            text += "\ndependents of the enrolled snapshot: " + (", ".join(out["dependents"]) or "none")
        emit(out, wants_json(ctx, as_json), text)

    @grp.command("check")
    def check(ctx: typer.Context, target: str = Target, config: Path = Config, workspace: str = Workspace,
              skip: list[str] = typer.Option([], "--skip", help="A check to skip: identity, reference_image, "
                                              "stream_health or calibration, optionally :role. Needs --reason and --by."),
              reason: str = typer.Option(None, "--reason", help="Why the check is skipped."),
              by: str = typer.Option(None, "--by", help="Member id of whoever skips it (mem_...)."),
              as_json: bool = JsonOption) -> None:
        """Pass, or a named block (exit 1). Every check runs; a skip is recorded as an exception."""
        from rplat.station import health, snapshot as snap

        from rplat.schema import is_id

        if skip and not ((reason or "").strip() and by):
            raise typer.BadParameter("a skip needs --reason and --by", param_hint="--skip")
        if skip and not is_id(by, "mem"):
            raise typer.BadParameter(f"{by!r} is not a member id (mem_...)", param_hint="--by")
        skips = []
        for spec in skip:
            name, _, role = spec.partition(":")
            if name not in health.CHECKS:
                raise typer.BadParameter(f"unknown check {name!r}; checks: {', '.join(health.CHECKS)}", param_hint="--skip")
            skips.append(health.Skip(name, reason, by, role or None))
        c = _Ctx(target, config, workspace)
        expected = snap.current_snapshot(c.platform.meta, c.station)
        with c.live() as live:
            report = health.run_check(
                station=target, expected=expected, found=live.found(), sensors=live.sensors, blob=c.platform.blob,
                files=c.files, device=c.device, skips=skips,
                live_snapshot=None if expected is None else (lambda: _live_snapshot(c, live, expected.version)))
        if skips:
            health.record_skips(c.platform.meta, report, c.workspace, c.station.id)
        emit(report.to_dict(), wants_json(ctx, as_json), report.text())
        if not report.passed:
            raise typer.Exit(1)

    @grp.command("restore")
    def restore(ctx: typer.Context, target: str = Target,
                role: str = typer.Option(..., "--role", "-r", help="The arm role to restore, such as follower."),
                config: Path = Config, workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """One step: write the calibration file's values to the device and read them back."""
        from rplat.station import calibration as cal

        c = _Ctx(target, config, workspace)
        try:
            with c.live() as live:
                serial = next((f.serial for f in live.found() if f.role == role and f.kind == "arm"), None)
            if serial is None:
                raise RuntimeError(f"{role} is not an arm on this station")
            after = cal.restore(role, c.device, c.files, serial)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        emit({"station": target, "role": role, "ok": after.ok, "digest": cal.values_digest(after.device)},
             wants_json(ctx, as_json), f"restored {role}: device now matches the file")

    app.add_typer(grp, name="station")
