"""`rplat twin`: the simulated copy of a station, its fidelity level and what it may decide.

  rplat twin build sim6                       write scene.yaml (every value with a source) and record an L1 twin
  rplat twin status sim6                      level, gates passed, what the twin may and may not decide
  rplat twin gate sim6 geometry -e ev.json    run an evidence gate (geometry, contact, image, in that order)
  rplat twin measure sim6 file.json           write measured values (source: measured) into the scene
  rplat twin standin sim6 --out DIR           write the stand-in real station's public measurements (for the live proof)
  rplat twin calibrate sim6                   fit the twin's mass and friction to a stand-in real sim, report the residual
  rplat twin decide sim6 contact_outcome      exit 1 when the twin's level is too low for that decision
  rplat twin reproduce EPISODE                replay a failed episode's initial condition (needs L2)
  rplat twin generate --demos DS              sim episodes for co-training, checked against real demos (needs L3)
  rplat twin capture sim6 --out DIR           the capture guide, and a capture bundle that follows it (rendered for sim6)
  rplat twin splat sim6 --capture DIR --on T  pose solve, train as a compute job, align, gate every view, promote
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json

TARGETS = ("sim6",)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_PALETTE = 3


def _evidence(path: Path) -> dict:
    """The evidence file as a JSON object. ``NaN`` and ``Infinity`` (which Python's json reads) are refused."""
    from rplat.twin.gates import GateError

    def no_constant(name: str):
        raise GateError(f"{path}: {name} is not evidence; give finite numbers")

    ev = json.loads(path.read_text(encoding="utf-8"), parse_constant=no_constant)
    if not isinstance(ev, dict):
        raise GateError(f"{path}: evidence must be a JSON object")
    return ev


def _load_png(path: str):
    """A PNG as an array at the file's own bit depth: 8-bit as uint8, 16-bit as uint16. Pillow reads a 16-bit colour
    PNG as 8-bit without saying so, and an 8-bit conversion clips 16-bit grey, so the depth in the file's header is
    checked against what was read and a mismatch is refused. A palette PNG is expanded to its colours (comparing
    palette indices would compare nothing). Other formats are refused: their depth cannot be checked here."""
    import numpy as np
    from PIL import Image

    from rplat.twin.gates import GateError

    if not isinstance(path, str) or not path:
        raise GateError(f"image evidence: a path is a string, got {path!r}")
    with open(path, "rb") as f:
        head = f.read(33)
    if len(head) < 33 or head[:8] != _PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise GateError(f"{path}: image evidence must be a PNG")
    depth, colour = head[24], head[25]
    try:
        with Image.open(path) as im:
            im.load()
            if colour == _PNG_PALETTE:
                a = np.asarray(im.convert("RGBA" if "transparency" in im.info else "RGB"))
                depth = 8  # palette entries are 8-bit colours
            else:
                a = np.asarray(im)
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise GateError(f"{path}: cannot read the image ({e})") from None
    if a.dtype.itemsize * 8 != depth or a.dtype.kind != "u":
        raise GateError(f"{path}: the file is {depth}-bit but reads as {a.dtype}; use 8-bit, 16-bit grey or a palette "
                        "PNG so no pixel is clipped or rounded")
    return a.astype(a.dtype.newbyteorder("="))


class _Twin:
    def __init__(self, target: str, workspace: str | None):
        from rplat.config import Config, ConfigError
        from rplat.platform import Platform
        from rplat.data.index import Index
        from rplat.station.snapshot import LOCAL_WORKSPACE_ID, ensure_station

        if target not in TARGETS:
            raise typer.BadParameter(f"unknown station {target!r}; known: {', '.join(TARGETS)}", param_hint="STATION")
        try:
            self.platform = Platform(Config.load())
        except ConfigError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        self.name = target
        self.workspace = workspace or LOCAL_WORKSPACE_ID
        self.dir = self.platform.workdir("twins", self.workspace, target)  # a workspace never sees another's twin
        self.scene_path = self.dir / "scene.yaml"
        self.state_path = self.dir / "gates.json"
        self.station = ensure_station(self.platform.meta, target, self.workspace,
                                      Index(self.platform.home / "index").locked())

    def twin_record(self):
        from rplat.schema import Twin

        found = [t for t in self.platform.meta.find(Twin, station_id=self.station.id) if t.workspace_id == self.workspace]
        return found[0] if found else None

    def load(self):
        from rplat.twin.gates import GateError, TwinState
        from rplat.twin.scene import Scene, SceneError

        if not self.scene_path.is_file():
            typer.echo(f"no twin for {self.name}: run `rplat twin build {self.name}`", err=True)
            raise typer.Exit(1)
        try:
            scene, state = Scene.load(self.scene_path), TwinState.load(self.state_path)
        except (SceneError, GateError, OSError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        if scene.twin_of != self.name:
            typer.echo(f"{self.scene_path} is a twin of {scene.twin_of!r}, not {self.name!r}", err=True)
            raise typer.Exit(1)
        return scene, state

    def sync(self, assessment):
        """Keep the Twin record in step with the computed level. A scene that reaches no level (base values missing)
        gets no record written: the schema has no "none" level and we do not make one up."""
        from rplat.schema import Twin

        rec = self.twin_record()
        level = assessment.level
        if level is None:
            return rec
        if rec is None:
            return self.platform.meta.put(Twin(workspace_id=self.workspace, station_id=self.station.id, fidelity_level=level,
                                               scene_digest=assessment.scene_digest))
        if rec.fidelity_level != level or rec.scene_digest != assessment.scene_digest:
            return self.platform.meta.update(Twin, rec.id, fidelity_level=level, scene_digest=assessment.scene_digest)
        return rec


BASE_SCENE = "sysid_base_scene.yaml"  # the scene a saved fit was made on, kept so its applied scene can be recomputed


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` whole or not at all: a temp file next to it, then one rename."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _check_sysid_evidence(t: _Twin, scene, ev: dict):
    """The contact gate's result for this evidence, carrying where the evidence came from (``GateResult.source``), or
    GateError. Evidence with neither ``scene_digest`` nor ``run_id`` is the caller's own (hand-written predictions and
    observations): judged as given, as B08 decided, and its result says ``hand-written`` so status never shows it as
    calibration. Evidence with exactly one of the two is refused.

    Evidence naming both is checked against what calibrate saved next to the scene, never against its own claims: the
    saved fit must be the one it names and usable (its run id hashes its own numbers, so a hand-edited sysid.json is
    refused on load); the simulator, run again on every trial at the fitted values, must give the fit's stored
    predictions (``SysIdResult.verify``); the current scene must be what that fit made of the saved base scene (the
    fitted values, their ``identified`` source naming the run, and nothing else changed: recomputed, so a relabelled
    digest in the evidence buys nothing); the simulator, asked again on the current scene, must run the physics the
    fit's trials ran; and the numbers and tolerance must be the fit's. The result is ``sysid.contact_check``'s, made
    from the saved fit, so its source is ``sysid:<run id>`` of the fit it was checked with and of no other."""
    from rplat.adapters.robot import _sim6_trials as real
    from rplat.twin import gates, sysid
    from rplat.twin.gates import GateError
    from rplat.twin.scene import Scene, SceneError

    if "scene_digest" not in ev and "run_id" not in ev:
        return gates.contact_gate(scene, ev["predicted"], ev["observed"], ev["tolerance"])
    if not isinstance(ev.get("scene_digest"), str) or not isinstance(ev.get("run_id"), str):
        raise GateError("calibration evidence must name both scene_digest and run_id")
    if ev["scene_digest"] != scene.digest():
        raise GateError(f"stale contact evidence: computed on scene {ev['scene_digest'][:12]}, the scene is now "
                        f"{scene.digest()[:12]}; run `rplat twin calibrate {t.name}` again")
    try:
        saved = sysid.SysIdResult.from_json((t.dir / "sysid.json").read_text(encoding="utf-8"))
        base = Scene.load(t.dir / BASE_SCENE)
    except (OSError, sysid.SysIdError, SceneError) as e:
        raise GateError(f"no usable saved fit next to the scene ({e}); run `rplat twin calibrate {t.name}`") from None
    if saved.run_id != ev["run_id"]:
        raise GateError(f"contact evidence is from fit {ev['run_id']}, not the saved fit {saved.run_id}")
    if not saved.usable:
        raise GateError(f"the saved fit {saved.run_id} is not usable: " + "; ".join(saved.blockers))
    if (list(saved.heldout_predicted), list(saved.heldout_observed), saved.tolerance) != \
            (ev.get("predicted"), ev.get("observed"), ev.get("tolerance")):
        raise GateError("contact evidence does not hold the saved fit's held-out numbers and tolerance")
    try:
        sysid.check_calibrated(saved, base, scene, real.effective_config)
    except sysid.SysIdRefused as e:
        raise GateError(f"contact evidence from fit {saved.run_id} does not hold on this scene: {e}") from None
    try:
        saved.verify(base, real.simulate)
    except (sysid.SysIdError, ValueError, RuntimeError, ArithmeticError) as e:
        raise GateError(f"the saved fit {saved.run_id} does not hold when its trials are run again: {e}") from None
    try:
        return sysid.contact_check(saved, base, scene, real.effective_config)
    except sysid.SysIdRefused as e:
        raise GateError(f"contact evidence from fit {saved.run_id} does not hold on this scene: {e}") from None


def _step_advice(t: _Twin, scene, workspace: str | None) -> str | None:
    """Why calibrate cannot run this scene's time step and how to set one it can, or None when the step is fine (or
    not a number: then the trials refuse it by name). sim6's own 2 ms step, which a fresh `twin build` has, is outside
    the push protocol's range, so an unmeasured twin cannot be calibrated until its step is measured."""
    from rplat.adapters.robot import _sim6_trials as real
    from rplat.twin._num import finite

    sv = scene.values.get("physics.timestep_s")
    dt = finite(sv.value) if sv is not None else None
    if dt is None or real.MIN_TIMESTEP_S <= dt <= real.MAX_TIMESTEP_S:
        return None
    ws = f" --workspace {workspace}" if workspace else ""
    return (f"cannot calibrate: the twin's time step physics.timestep_s is {dt:g} s ({sv.source.tag}, {sv.source.ref}), "
            f"and the push trials run between {real.MIN_TIMESTEP_S:g} and {real.MAX_TIMESTEP_S:g} s (the stand-in real "
            f"station runs at {real.REAL_TIMESTEP_S:g} s). Measure the station's step into the twin, then calibrate "
            f"again:\n  rplat twin standin {t.name} --out DIR\n  rplat twin measure {t.name} DIR/measurement.json{ws}\n"
            f'or measure the step alone: write {{"ref": "<where you read it>", "values": {{"physics.timestep_s": '
            f'{real.REAL_TIMESTEP_S:g}}}}} to FILE and run `rplat twin measure {t.name} FILE{ws}`.')


def _status(t: _Twin) -> dict:
    from rplat.twin import fidelity as fid

    scene, state = t.load()
    a = fid.assess(scene, state)
    rec = t.sync(a)
    may = fid.may_decide(a.level)
    return {"station": t.name, "twin_id": rec.id if rec else None, "record_level": rec.fidelity_level if rec else None, "level": a.level, "scene_digest": a.scene_digest,
            "gates_passed": list(a.gates_passed), "stale_gates": list(a.stale_gates),
            "gate_sources": {g: state.source(g) or "not recorded" for g in a.gates_passed},
            "may_decide": sorted(d for d, ok in may.items() if ok),
            "may_not_decide": {d: ("real trials" if d in fid.NEEDS_REAL_TRIALS else fid.DECISIONS[d])
                               for d, ok in may.items() if not ok},
            "to_reach_next": a.blockers}


def _text(s: dict) -> str:
    lines = [f"twin of {s['station']} ({s['twin_id'] or 'no record'}): level {s['level'] or 'none'}",
             f"scene {s['scene_digest'][:12]}",
             "gates passed: " + (", ".join(f"{g} ({s['gate_sources'][g]})" for g in s["gates_passed"]) or "none")]
    if s["stale_gates"]:
        lines.append("stale gates (scene changed since): " + ", ".join(s["stale_gates"]))
    lines.append("may decide: " + (", ".join(s["may_decide"]) or "nothing"))
    lines.append("may not decide: " + ", ".join(f"{d} (needs {n})" for d, n in sorted(s["may_not_decide"].items())))
    for lv, lacks in s["to_reach_next"].items():
        lines.append(f"{lv} needs: " + "; ".join(lacks))
    return "\n".join(lines)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Twins: scene, fidelity level, evidence gates.", no_args_is_help=True)
    Target = typer.Argument(..., help=f"Which station: {', '.join(TARGETS)}.")
    Workspace = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")

    @grp.command("build")
    def build(ctx: typer.Context, target: str = Target, workspace: str = Workspace,
              force: bool = typer.Option(False, "--force", help="Replace an existing scene (its gates go stale)."),
              as_json: bool = JsonOption) -> None:
        """Write the station's scene with a source on every value and record the twin (L1 until gates say more)."""
        from rplat.twin.scene import ABSENT, ANY, SceneError, replace_scene, scene_from_sim6

        t = _Twin(target, workspace)
        if t.scene_path.is_file() and not force:
            typer.echo(f"{t.scene_path} exists; --force replaces it", err=True)
            raise typer.Exit(1)
        try:
            scene = scene_from_sim6()
            replace_scene(t.scene_path, ANY if force else ABSENT, scene)
        except SceneError as e:
            msg = f"{e}; --force replaces it" if not force and t.scene_path.exists() else str(e)
            typer.echo(msg, err=True)
            raise typer.Exit(1) from None
        s = _status(t)
        emit({**s, "scene_path": str(t.scene_path), "values": len(scene.values)}, wants_json(ctx, as_json),
             f"built {t.scene_path} ({len(scene.values)} values)\n" + _text(s))

    @grp.command("status")
    def status(ctx: typer.Context, target: str = Target, workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Print the twin's level, the gates it passed and what it may decide."""
        s = _status(_Twin(target, workspace))
        emit(s, wants_json(ctx, as_json), _text(s))

    @grp.command("gate")
    def gate(ctx: typer.Context, target: str = Target, name: str = typer.Argument(..., help="geometry, contact or image."),
             evidence: Path = typer.Option(..., "--evidence", "-e", help="JSON file with the evidence for this gate."),
             workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Run one gate. Gates run in order; a gate whose predecessors have not passed is refused (exit 1).

        geometry evidence: {"reference": {"geometry.ball.radius_m": 0.02, ...}, "tolerance": 0.002}
        contact evidence:  {"predicted": [...], "observed": [...], "tolerance": 0.01}
        image evidence:    {"views": {"overhead": {"sim": "a.png", "real": "b.png"}}, "tolerance": 0.05, "required": [...]}

        Images are PNGs read at their own bit depth. "required" adds views to the scene's cameras, never removes one.
        """
        from rplat.twin import gates
        from rplat.twin.scene import scene_lock

        t = _Twin(target, workspace)
        # under the scene lock from reading the scene and the saved fit to writing gates.json: calibrate, measure and
        # promote cannot change what the result was checked against in between, and two gate runs cannot lose a write
        with scene_lock(t.scene_path):
            scene, state = t.load()
            try:
                state.can_run(name, scene.digest())
                ev = _evidence(evidence)
                if name == "geometry":
                    res = gates.geometry_gate(scene, ev["reference"], ev["tolerance"])
                elif name == "contact":
                    res = _check_sysid_evidence(t, scene, ev)
                else:
                    if not isinstance(ev["views"], dict) or not all(isinstance(p, dict) for p in ev["views"].values()):
                        raise gates.GateError('image evidence: "views" maps a view name to {"sim": path, "real": path}')
                    pairs = {v: (_load_png(p["sim"]), _load_png(p["real"])) for v, p in ev["views"].items()}
                    res = gates.image_gate(scene, pairs, ev["tolerance"], ev.get("required"))
                state.record(res, scene.digest())
                state.save(t.state_path)
            except (gates.GateOrderError, gates.GateError, OSError, KeyError, json.JSONDecodeError,
                    UnicodeDecodeError) as e:
                typer.echo(f"{type(e).__name__}: {e}" if not isinstance(e, gates.GateOrderError) else str(e), err=True)
                raise typer.Exit(1) from None
        s = _status(t)
        emit({"gate": res.gate, "passed": res.passed, "metric": res.metric, "value": res.value, "tolerance": res.tolerance,
              "n": res.n, "source": state.source(res.gate), "status": s}, wants_json(ctx, as_json),
             res.text() + f" [evidence: {state.source(res.gate)}]\n" + _text(s))
        if not res.passed:
            raise typer.Exit(1)

    @grp.command("calibrate")
    def calibrate(ctx: typer.Context, target: str = Target, workspace: str = Workspace,
                  trials: int = typer.Option(24, "--trials", help="Pushes to run on the real sim (a quarter are held out)."),
                  seed: int = typer.Option(1, "--seed", help="Seed for the trials, the noise and the split."),
                  tolerance: float = typer.Option(0.01, "--tolerance", help="Held-out rms residual allowed, meters."),
                  noise: float = typer.Option(0.0005, "--noise", help="Reading noise on the real outcomes, meters."),
                  restarts: int = typer.Option(3, "--restarts", help="Extra fits from random starts (the best cost wins). "
                                               "Below 1 the run is exploration only: a fit needs 2 finished starts."),
                  max_seconds: float = typer.Option(300.0, "--max-seconds", help="Stop and fail above this (at most 300)."),
                  as_json: bool = JsonOption) -> None:
        """Fit the twin's ball mass and rolling friction to a real sim whose values the twin is not told, and print how
        far off it still is. Writes the fitted values (source: identified, sysid:<run>) and the result next to the
        scene only when the fit is usable and the held-out residual is within the tolerance; the gates then go stale and
        the contact evidence is written for `rplat twin gate`. Exit 1 otherwise, with the residual printed anyway.

        The twin's time step must be one the push trials run (0.1 to 0.5 ms); a fresh build has sim6's own 2 ms, and
        calibrate says how to measure the step in. The stand-in real station always runs at -9.81 m/s^2 and 0.5 ms,
        whatever the twin's scene says, so a twin with a wrong gravity measurement still passes: gravity moves a push
        about 0.4 mm, inside the residual."""
        from rplat.adapters.robot import _sim6_trials as real
        from rplat.twin import sysid
        from rplat.twin.scene import SceneError

        t = _Twin(target, workspace)
        scene, _state = t.load()
        step = _step_advice(t, scene, workspace)
        if step:
            typer.echo(step, err=True)
            raise typer.Exit(1)
        specs = [sysid.ParamSpec("physics.ball.mass_kg", 0.005, 0.1),
                 sysid.ParamSpec("physics.ball.friction", 0.001, 0.05, index=2)]
        try:
            tr = real.trials(trials, seed)
            res = sysid.identify(scene, real.simulate, specs, tr, real.observe(tr, seed, noise_m=noise), seed=seed,
                                 tolerance=tolerance, noise_floor=max(noise, 1e-6), max_seconds=max_seconds,
                                 restarts=restarts, sim_config=real.effective_config)
        except (sysid.SysIdError, ValueError) as e:
            typer.echo(f"{type(e).__name__}: {e}", err=True)
            raise typer.Exit(1) from None
        phys = (res.sim_config or {}).get("physics", {})
        ran = {k: phys.get(k) for k in ("physics.timestep_s", "physics.gravity_mps2")}
        report = {"run_id": res.run_id, "usable": res.usable, "within_tolerance": res.within_tolerance,
                  "fit_rms": res.fit_rms, "heldout_rms": res.heldout_rms, "tolerance": res.tolerance,
                  "fitted": res.values(), "statuses": res.statuses, "blockers": list(res.blockers),
                  "starts_ok": res.starts_ok, "scatter_n": res.scatter_n, "trials_ran_with": ran,
                  "elapsed_s": res.elapsed_s, "written": False}
        if res.usable and res.within_tolerance:
            try:
                fitted = sysid.apply(scene, res)
                gate = sysid.contact_check(res, scene, fitted, real.effective_config)
            except (sysid.SysIdRefused, SceneError) as e:
                typer.echo(str(e), err=True)
                raise typer.Exit(1) from None
            # the scene last: until it is written, the evidence names a scene that does not exist and is refused.
            # All under the scene lock, and only while the scene is still the one the fit started from.
            from rplat.twin.scene import check_scene, scene_lock

            with scene_lock(t.scene_path):
                try:
                    check_scene(t.scene_path, scene.digest())
                except SceneError as e:
                    typer.echo(str(e), err=True)
                    raise typer.Exit(1) from None
                _write_atomic(t.dir / BASE_SCENE, scene.to_yaml())
                _write_atomic(t.dir / "sysid.json", res.to_json())
                _write_atomic(t.dir / "contact_evidence.json", json.dumps(
                    {"predicted": list(res.heldout_predicted), "observed": list(res.heldout_observed),
                     "tolerance": res.tolerance, "scene_digest": fitted.digest(), "run_id": res.run_id}, indent=2,
                    allow_nan=False))
                _write_atomic(t.scene_path, fitted.to_yaml())
            report.update(written=True, contact=gate.text())
        text = (res.text() + f"\ntrials ran with: time step {ran['physics.timestep_s']} s, gravity "
                f"{ran['physics.gravity_mps2']} m/s^2 (every physics value they used is under sim_config in the result)"
                f"\nelapsed {res.elapsed_s:.1f} s")
        if report["written"]:
            st = _status(t)
            missing = [g for g in ("geometry", "contact") if g not in st["gates_passed"]]
            text += (f"\nwrote {t.scene_path} (identified values), sysid.json and contact_evidence.json in {t.dir}\n"
                     f"{report['contact']}\n" + _text(st) + "\ngates still to run for L2, in order: " + ", ".join(missing)
                     + f"; the contact evidence is {t.dir / 'contact_evidence.json'}")
            report["status"] = st
        emit(report, wants_json(ctx, as_json), text)
        if not report["written"]:
            raise typer.Exit(1)

    @grp.command("measure")
    def measure_cmd(ctx: typer.Context, target: str = Target,
                    file: Path = typer.Argument(..., help="JSON: {\"ref\": \"where it came from\", \"values\": {key: number}}."),
                    workspace: str = Workspace,
                    tag: str = typer.Option("measured", "--tag", help="measured, scan or calibration."),
                    as_json: bool = JsonOption) -> None:
        """Write measured values into the scene, each with a source tag and a ref. A key is a scene key or key[i] for one
        element of a list. A value that system ID fitted is refused; the file is applied whole or not at all. The scene's
        digest changes, so gates recorded before are stale."""
        from rplat.twin.gates import GateError
        from rplat.twin.measure import MeasureError, measure
        from rplat.twin.scene import SceneError, replace_scene

        t = _Twin(target, workspace)
        scene, _state = t.load()
        try:
            ev = _evidence(file)
            if set(ev) != {"ref", "values"}:
                raise MeasureError('the measurement file holds exactly "ref" and "values"')
            new = measure(scene, ev["values"], ev["ref"], tag)
        except (MeasureError, SceneError, GateError, OSError, json.JSONDecodeError, UnicodeDecodeError, KeyError) as e:
            typer.echo(f"{type(e).__name__}: {e}", err=True)
            raise typer.Exit(1) from None
        try:
            replace_scene(t.scene_path, scene.digest(), new)
        except (SceneError, OSError) as e:
            typer.echo(f"{type(e).__name__}: {e}", err=True)
            raise typer.Exit(1) from None
        s = _status(t)
        emit({**s, "measured": len(ev["values"])}, wants_json(ctx, as_json), f"measured {len(ev['values'])} values ({tag}, {ev['ref']})\n" + _text(s))

    @grp.command("standin")
    def standin(target: str = Target, out: Path = typer.Option(..., "--out", help="Directory for the files."),
                as_json: bool = JsonOption) -> None:
        """Write what a person measuring the stand-in real sim6 could read off it: measurement.json (for `twin measure`)
        and geometry.json (evidence for the geometry gate). The ball's mass and rolling friction are not in them."""
        from rplat.adapters.robot import _sim6_trials as real

        if target not in TARGETS:
            raise typer.BadParameter(f"unknown station {target!r}; known: {', '.join(TARGETS)}", param_hint="STATION")
        vals = real.public_measurements()
        out.mkdir(parents=True, exist_ok=True)
        (out / "measurement.json").write_text(json.dumps({"ref": "standin-measurements-1", "values": vals}, indent=1, allow_nan=False),
                                              encoding="utf-8")
        geo = {k: v for k, v in vals.items() if k.startswith("geometry.")}
        (out / "geometry.json").write_text(json.dumps({"reference": geo, "tolerance": 0.002}, indent=1, allow_nan=False), encoding="utf-8")
        typer.echo(f"wrote {out / 'measurement.json'} ({len(vals)} values) and {out / 'geometry.json'} ({len(geo)} values)")

    @grp.command("decide")
    def decide(ctx: typer.Context, target: str = Target, decision: str = typer.Argument(..., help="What the twin is asked."),
               workspace: str = Workspace,
               task: str = typer.Option(None, "--task", help="With --successes and --n: check a result too."),
               successes: int = typer.Option(None, "--successes", help="Successes in the sim result."),
               n: int = typer.Option(None, "--n", help="Trials in the sim result."),
               hard: bool = typer.Option(False, "--hard", help="The task is hard."),
               reference_rate: float = typer.Option(None, "--reference-rate", help="Real or scripted baseline success rate."),
               as_json: bool = JsonOption) -> None:
        """Say whether this twin may take a decision. Exit 1 when its level is too low, no twin may take it, or a
        result given with --task --successes --n looks too good to be true."""
        from rplat.twin import fidelity as fid

        t = _Twin(target, workspace)
        scene, state = t.load()
        a = fid.assess(scene, state)
        scope = None
        try:
            need = fid.required_level(decision)
            given = successes is not None
            if (n is not None) != given or bool(task) != given or ((hard or reference_rate is not None) and not given):
                raise typer.BadParameter("--successes, --n and --task go together, and --hard and --reference-rate "
                                         "need them", param_hint="--successes")
            if successes is not None:
                v = fid.issue_verdict(scene, state, decision, task=task, successes=successes, n=n, hard=True if hard else None,
                                      reference_rate=reference_rate)
                scope = v.scope
            else:
                lacking = a.level is None or fid.LEVELS.index(a.level) < fid.LEVELS.index(need)
                if lacking:
                    raise fid.VerdictRefused(f"needs {need}; twin is at {a.level_name}. "
                                             + "; ".join(a.blockers.get(need, a.blockers.get("L1", ["a lower level first"]))))
            ok, why = True, ""
        except fid.VerdictRefused as e:
            need = fid.DECISIONS.get(decision)
            ok, why = False, str(e)
        emit({"station": target, "decision": decision, "allowed": ok, "needs": need, "level": a.level, "why": why,
              "scope": scope}, wants_json(ctx, as_json),
             f"{decision}: {'allowed' if ok else 'BLOCKED'} at {a.level_name}" + (f" ({why})" if why else "")
             + (f"\n{scope}" if scope else ""))
        if not ok:
            raise typer.Exit(1)

    @grp.command("reproduce")
    def reproduce_cmd(ctx: typer.Context, episode: str = typer.Argument(..., help="Episode id of a recorded failure."),
                      target: str = typer.Option("sim6", "--station", help="Twin to replay in."),
                      workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Replay the episode's initial condition and commanded actions in the twin. Needs failure_reproduction
        (L2). Exit 1 when the twin is too low, the episode is not a failure, the replay does not fail again, or its
        joints drift from the recorded ones past the tracking limit (the tracking error is printed either way).
        Actions replay at their recorded times; a sim6 run stepped a fixed 1/control_hz per tick, so its replay
        drifts a little from what it recorded, and that shows in the tracking error."""
        import os

        from rplat.data.index import Index
        from rplat.data.revision import Datasets
        from rplat.twin.fidelity import VerdictRefused
        from rplat.twin.reproduce import ReproduceRefused, actions_of, asset_pins_of, reproduce

        t = _Twin(target, workspace)
        scene, state = t.load()
        ds = Datasets.from_platform(t.platform, index=Index(t.platform.home / "index"))
        try:
            ep = ds.index.episode(episode)
        except KeyError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(2) from None
        if ep.workspace_id != t.workspace:
            typer.echo(f"episode {episode} is in workspace {ep.workspace_id}, not {t.workspace}", err=True)
            raise typer.Exit(1)
        try:
            path = ds.session_path(ep.session_id)
            sha = ds.expected_sha256(ep.session_id) or ""
            recorded = actions_of(ep, path, sha)
            rec = t.sync(require_level_assessment(scene, state))
            pins = asset_pins_of(ds.meta, ds.session(ep.session_id))
            result = reproduce(scene, state, ep, recorded.actions, twin_id=rec.id, hz=recorded.hz,
                               times_ns=recorded.times_ns, station_id=t.station.id, asset_pins=pins,
                               states=recorded.states)
        except (ReproduceRefused, VerdictRefused, FileNotFoundError, OSError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        load = tuple(round(x, 2) for x in os.getloadavg())
        body = {**result.to_dict(), "loadavg": list(load)}
        emit(body, wants_json(ctx, as_json), result.text() + f"\nloadavg {load[0]} {load[1]} {load[2]}")
        if not result.reproduced:
            raise typer.Exit(1)

    @grp.command("generate")
    def generate_cmd(ctx: typer.Context,
                     target: str = typer.Option("sim6", "--station", help="Twin the episodes are generated in."),
                     demos: str = typer.Option(..., "--demos", help="Dataset revision id of the real demos."),
                     count: int = typer.Option(50, "--count", help="How many episodes to generate."),
                     seed: int = typer.Option(1, "--seed", help="First episode seed. Later episodes add 1."),
                     steps: int = typer.Option(None, "--steps", help="Control steps per episode (default: a full "
                                               "episode, 14 s at the station's control rate)."),
                     shift_joint: str = typer.Option(None, "--shift-joint", help="Joint to add --shift-rad to."),
                     shift_rad: float = typer.Option(0.0, "--shift-rad", help="Radians added to --shift-joint."),
                     out: Path = typer.Option(None, "--out", help="Directory for the session file: the raw session folder a rebuild reads (<home>/sessions). Any other folder is refused."),
                     workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Generate sim episodes and ingest them when their action distribution matches the real demos.

        Needs cotraining_data. Frames are stamped at the station snapshot's control rate, the rate the session
        states. Exit 1 when the twin is too low, there are no real demos, or a joint's mean or standard deviation
        is past the limit. Nothing is written in that case.
        """
        import os

        from rplat.data.index import Index
        from rplat.data.revision import Datasets
        from rplat.schema import DatasetRevision
        from rplat.station.snapshot import current_snapshot
        from rplat.twin.fidelity import VerdictRefused
        from rplat.twin.generate import GenerateRefused, GeneratorSettings, generate

        t = _Twin(target, workspace)
        scene, state = t.load()
        ds = Datasets.from_platform(t.platform, index=Index(t.platform.home / "index"))
        try:
            rev = ds.meta.get(DatasetRevision, demos)
        except KeyError:
            typer.echo(f"no dataset revision {demos}", err=True)
            raise typer.Exit(2) from None
        if rev.workspace_id != t.workspace:
            typer.echo(f"revision {demos} is in workspace {rev.workspace_id}, not {t.workspace}", err=True)
            raise typer.Exit(1)
        snap = current_snapshot(t.platform.meta, t.station)
        if snap is None or not snap.digest:
            typer.echo(f"station {target} has no snapshot: enroll it before generating data", err=True)
            raise typer.Exit(1)
        try:
            rec = t.sync(require_level_assessment(scene, state))
            settings = GeneratorSettings(seed=seed, count=count, steps=steps, hz=snap.control_hz,
                                         shift_joint=shift_joint, shift_rad=shift_rad)
            out_dir = out or (t.platform.home / "sessions")
            result = generate(ds, rev, scene, state, settings, twin_id=rec.id, out_dir=out_dir,
                              station_id=t.station.id, snapshot_id=snap.id, snapshot_digest=snap.digest)
        except (GenerateRefused, VerdictRefused, ValueError, OSError) as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        load = tuple(round(x, 2) for x in os.getloadavg())
        rate = result.episodes_per_min
        body = {**result.to_dict(), "loadavg": list(load)}
        emit(body, wants_json(ctx, as_json),
             f"generated {len(result.episode_ids)} episodes in {result.elapsed_s:.2f} s "
             f"({rate:.1f} episodes/min) loadavg {load[0]} {load[1]} {load[2]}\n"
             f"{result.steps} steps each at {result.hz:g} Hz, {result.succeeded} of {len(result.episode_ids)} "
             f"succeeded\nsession {result.session_id}\nprovenance {result.provenance}")

    @grp.command("capture")
    def capture_cmd(ctx: typer.Context, target: str = Target,
                    out: Path = typer.Option(None, "--out", help="New directory for the capture bundle."),
                    guide_only: bool = typer.Option(False, "--guide", help="Print the capture guide and stop."),
                    width: int = typer.Option(160, "--width", help="Frame width in pixels."),
                    height: int = typer.Option(120, "--height", help="Frame height in pixels."),
                    as_json: bool = JsonOption) -> None:
        """The capture guide for a station, and a capture bundle that follows it.

        sim6 is simulated, so its capture is rendered (the truth is known). Exit 1 when the guide or the capture is
        refused; nothing is left behind.
        """
        from rplat.twin.capture import CaptureError, capture_sim, default_guide, load_capture

        if target not in TARGETS:
            raise typer.BadParameter(f"unknown station {target!r}; known: {', '.join(TARGETS)}", param_hint="STATION")
        try:
            guide = default_guide(target, width, height)
            bad = guide.problems()
            if bad:
                raise CaptureError("; ".join(bad))
            if guide_only:
                emit({"guide": guide.to_dict(), "text": guide.text()}, wants_json(ctx, as_json), guide.text())
                return
            if out is None:
                raise typer.BadParameter("give --out (a new directory), or --guide to print the guide only",
                                         param_hint="--out")
            cap = load_capture(capture_sim(out, guide))
        except CaptureError as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        body = {"capture": str(cap.path), "digest": cap.digest, "source": cap.source, "frames": len(cap.frames),
                "guide_frames": len(cap.of_role("guide")), "anchors": sorted(cap.anchors), "guide": guide.to_dict()}
        emit(body, wants_json(ctx, as_json), guide.text() + f"\nwrote {cap.path}: {len(cap.frames)} frames "
             f"({body['guide_frames']} guide, anchors {', '.join(body['anchors'])}), digest {cap.digest[:12]}")

    @grp.command("splat")
    def splat_cmd(ctx: typer.Context, target: str = Target,
                  capture: Path = typer.Option(..., "--capture", help="Capture bundle (rplat twin capture)."),
                  on: str = typer.Option(..., "--on", help="Compute target for the training job (compute.yaml)."),
                  member: str = typer.Option(..., "--member", help="Member id of who asks for the job."),
                  solver: str = typer.Option("fake", "--solver", help="Pose solver: fake (sim captures) or "
                                             "colmap_text (a COLMAP text model, --colmap-model)."),
                  colmap_model: Path = typer.Option(None, "--colmap-model", help="COLMAP text model directory."),
                  solver_seed: int = typer.Option(0, "--solver-seed", help="fake solver: seed of its frame."),
                  solver_noise_mm: float = typer.Option(0.0, "--solver-noise-mm", help="fake solver: centre noise."),
                  solver_noise_deg: float = typer.Option(0.0, "--solver-noise-deg", help="fake solver: turn noise."),
                  trainer: str = typer.Option("fake", "--trainer", help="Splat trainer inside the job."),
                  tolerance: float = typer.Option(0.05, "--tolerance", help="Image gate: mean abs difference per view."),
                  align_mm: float = typer.Option(5.0, "--align-tolerance-mm", help="Anchor centre error allowed."),
                  align_deg: float = typer.Option(1.0, "--align-tolerance-deg", help="Anchor turn error allowed."),
                  max_seconds: float = typer.Option(600.0, "--max-seconds", help="Cap on the training job."),
                  request: str = typer.Option(None, "--request", help="The approved spend request (ev_...)."),
                  compute_settings: Path = typer.Option(None, "--compute-settings", help="Compute targets (YAML)."),
                  settings: Path = typer.Option(None, "--settings", help="Improve settings with the spend cap."),
                  workspace: str = Workspace, as_json: bool = JsonOption) -> None:
        """Pose solve, train the splat as a job, align it to the calibrated cameras, gate every view, promote it.

        Exit 0 promoted (the scene names the splat), 1 rejected or the job failed (the twin is unchanged), 2 refused
        before anything started, 3 waiting for a person's yes on the job's cost.
        """
        from rplat.improve.jobs import JobsRefused
        from rplat.improve.ledger import ApprovalNeeded, SpendPolicy
        from rplat.twin.splat import SplatRefused, run_pipeline

        t = _Twin(target, workspace)
        scene, _ = t.load()
        if solver == "fake":
            if colmap_model is not None:
                raise typer.BadParameter("--colmap-model is for --solver colmap_text", param_hint="--colmap-model")
            opts = {"seed": solver_seed, "noise_m": solver_noise_mm / 1000.0, "noise_deg": solver_noise_deg}
        else:
            if solver_noise_mm or solver_noise_deg or solver_seed:
                raise typer.BadParameter("--solver-seed and --solver-noise-* are for --solver fake")
            opts = {"model_dir": str(colmap_model)} if colmap_model is not None else {}
        try:
            run = run_pipeline(t.platform, scene=scene, twin_dir=t.dir, scene_path=t.scene_path, capture_dir=capture,
                               target=on, workspace_id=t.workspace, member_id=member, solver=solver,
                               solver_options=opts, trainer=trainer, image_tolerance=tolerance,
                               align_tolerance_m=align_mm / 1000.0, align_tolerance_deg=align_deg,
                               max_seconds=max_seconds, policy=SpendPolicy.load(t.platform.home, settings),
                               request_id=request, settings=compute_settings)
        except ApprovalNeeded as e:
            emit({"status": "waiting_approval", "request_id": e.request_id, "reasons": list(e.reasons)},
                 wants_json(ctx, as_json), f"waiting for a person's yes: {e}\n  rplat ledger approve {e.request_id}"
                 f"  (signed in), then run again with --request {e.request_id}")
            raise typer.Exit(3) from None
        except (SplatRefused, JobsRefused) as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        body = run.to_dict()
        lines = [f"{run.state}: {run.reason}"]
        st = run.stages
        if "job" in st:
            lines.append(f"job {st['job']['run_id']} {st['job']['state']} (cost {st['job']['cost_usd']:.6f} USD)")
        if "alignment_vs_truth" in st:
            v = st["alignment_vs_truth"]
            lines.append(f"alignment against sim truth: worst cell point {v['max_point_error_m'] * 1000:.3f} mm, "
                         f"scale {v['scale_error']:.2e}, turn {v['rotation_error_deg']:.4f} deg")
        if "gate" in st:
            lines.append("image gate per view: " + ", ".join(f"{c} {e:.4f}" for c, e in sorted(st["gate"]["per_view"].items()))
                         + f" (tolerance {st['gate']['tolerance']})")
        if run.state == "promoted":
            s = _status(t)
            body["status"] = s
            lines.append(f"splat in {run.splat_dir}; record the image gate after geometry and contact pass on this "
                         f"scene: rplat twin gate {target} image -e {run.splat_dir}/evidence/image_evidence.json")
            lines.append(_text(s))
        emit(body, wants_json(ctx, as_json), "\n".join(lines))
        if run.state != "promoted":
            raise typer.Exit(1)

    app.add_typer(grp, name="twin")


def require_level_assessment(scene, state):
    """The twin's assessment, which must reach a level: a scene that reaches none (base values missing) is refused
    by name here, before any record is looked up, so a stale record of an earlier level is never used."""
    from rplat.twin import fidelity as fid

    a = fid.assess(scene, state)
    if a.level is None:
        raise fid.VerdictRefused("the twin's scene reaches no fidelity level: "
                                 + "; ".join(a.blockers.get("L1", ["base values are missing"])))
    return a
