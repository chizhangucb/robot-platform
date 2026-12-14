"""B09 live: calibrate an L2-bound twin of sim6 against a MuJoCo sim whose mass and friction it is not told."""
import json
import time

import pytest
from typer.testing import CliRunner

from rplat.adapters.robot import _sim6_trials as real
from rplat.cli import build_app
from rplat.twin import sysid
from rplat.twin.scene import Scene

MASS, FRIC = "physics.ball.mass_kg", "physics.ball.friction"
runner = CliRunner()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def run(*args):
    return runner.invoke(build_app(), list(args))


def specs():
    return [sysid.ParamSpec(MASS, 0.005, 0.1), sysid.ParamSpec(FRIC, 0.001, 0.05, index=2)]


def test_the_hidden_sim_is_not_the_twins_scene(sim6_scene):
    assert real.HIDDEN[MASS] != sim6_scene.get(MASS) and real.HIDDEN[FRIC][2] != sim6_scene.get(FRIC)[2]


def test_sim_is_deterministic_and_leaves_the_model_alone(sim6_scene):
    t = real.trials(3, 0)[1]
    a = real.simulate(real.HIDDEN, t)
    assert real.simulate(real.HIDDEN, t) == a
    assert real.simulate({}, t) == real.simulate({}, t)  # untouched defaults after an override run
    assert real.simulate({}, t) != a


def test_a_diverged_sim_is_an_error_not_a_number():
    with pytest.raises(real.TrialUnstable):
        real.simulate({MASS: 0.08, FRIC: (1.0, 0.005, 0.01)}, {"force_n": 0.5, "duration_s": 0.08})


def test_it_recovers_the_hidden_mass_and_friction_from_mujoco(sim6_scene):
    tr = real.trials(24, 3)
    r = sysid.identify(sim6_scene, real.simulate, specs(), tr, real.observe(tr, 3, noise_m=0.0005), seed=1, tolerance=0.01,
                       noise_floor=0.0005)
    v = r.values()
    assert v[MASS] == pytest.approx(real.HIDDEN[MASS], rel=0.05)
    assert v[f"{FRIC}[2]"] == pytest.approx(real.HIDDEN[FRIC][2], rel=0.05)
    assert r.usable and r.within_tolerance and r.heldout_rms < 0.01
    assert r.elapsed_s < sysid.MAX_SECONDS  # perf: a system ID run fails above 5 minutes
    r.verify(sim6_scene, real.simulate)  # the stored predictions are what the sim gives
    g = sysid.contact_check(r, sysid.apply(sim6_scene, r))
    assert g.passed


def test_the_cli_calibrates_and_prints_the_residual_under_the_tolerance():
    assert run("twin", "build", "sim6").exit_code == 0
    t0 = time.monotonic()
    r = run("twin", "calibrate", "sim6")
    assert r.exit_code == 0, r.output
    assert time.monotonic() - t0 < sysid.MAX_SECONDS
    assert "held-out residual (rms" in r.output and "(tolerance 0.01)" in r.output and "contact: pass" in r.output
    s = run("--json", "twin", "status", "sim6")
    assert json.loads(s.output)["level"] == "L1"  # the gates went stale with the new values


def test_the_cli_writes_identified_values_and_the_evidence(tmp_path):
    run("twin", "build", "sim6")
    r = run("--json", "twin", "calibrate", "sim6")
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["written"] and out["usable"] and out["within_tolerance"] and out["heldout_rms"] < out["tolerance"]
    scenes = list((tmp_path / "home").rglob("scene.yaml"))
    assert len(scenes) == 1
    scene = Scene.load(scenes[0])
    assert scene.values[MASS].source.ref == f"sysid:{out['run_id']}" and scene.values[MASS].source.tag == "identified"
    ev = json.loads((scenes[0].parent / "contact_evidence.json").read_text())
    assert len(ev["predicted"]) == len(ev["observed"]) >= 5
    saved = sysid.SysIdResult.from_json((scenes[0].parent / "sysid.json").read_text())
    assert saved.run_id == out["run_id"] and saved.usable
    # the evidence is what `twin gate contact` reads: order says geometry first
    g = run("twin", "gate", "sim6", "contact", "-e", str(scenes[0].parent / "contact_evidence.json"))
    assert g.exit_code == 1 and "geometry" in g.output


def test_the_cli_leaves_the_scene_alone_when_the_residual_is_over_the_tolerance(tmp_path):
    run("twin", "build", "sim6")
    scene_file = next((tmp_path / "home").rglob("scene.yaml"))
    before = scene_file.read_text()
    r = run("twin", "calibrate", "sim6", "--tolerance", "0.00001")
    assert r.exit_code == 1 and "held-out residual" in r.output and "OVER tolerance" in r.output
    assert scene_file.read_text() == before and not (scene_file.parent / "sysid.json").exists()


def test_the_cli_refuses_without_a_twin_and_with_bad_numbers():
    assert run("twin", "calibrate", "sim6").exit_code == 1
    run("twin", "build", "sim6")
    assert run("twin", "calibrate", "sim6", "--trials", "6").exit_code == 1
    assert run("twin", "calibrate", "sim6", "--tolerance", "nan").exit_code == 1
    assert run("twin", "calibrate", "sim6", "--max-seconds", "301").exit_code == 1
    assert run("twin", "calibrate", "sim9").exit_code == 2
