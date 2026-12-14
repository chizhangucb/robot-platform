"""B09 live: calibrate an L2-bound twin of sim6 against a MuJoCo sim whose mass and friction it is not told."""
import json
import os
import shutil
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


def fit_seed(scene, seed, n=14, restarts=1):
    tr = real.trials(n, seed)
    return sysid.identify(scene, real.simulate, specs(), tr, real.observe(tr, seed, noise_m=0.0005), seed=1, tolerance=0.01,
                          noise_floor=0.0005, restarts=restarts)


def test_it_recovers_the_hidden_mass_and_friction_on_every_trial_seed_or_says_it_cannot(sim6_scene):
    """12 different sets of trials. A fit is either within 10 percent on both values or reported not usable: "ok"
    never stands on a wrong answer (before the fix, 6 of 12 seeds were usable and some were 10 to 16 percent off)."""
    usable = 0
    for seed in range(12):
        r = fit_seed(sim6_scene, seed)
        v = r.values()
        near = (abs(v[MASS] / real.HIDDEN[MASS] - 1) <= 0.10 and abs(v[f"{FRIC}[2]"] / real.HIDDEN[FRIC][2] - 1) <= 0.10)
        if r.usable:
            usable += 1
            assert near, f"seed {seed}: usable but {v}"
            assert r.within_tolerance and r.elapsed_s < sysid.MAX_SECONDS
            # the error bars are honest: the truth is inside a few of them
            assert abs(v[MASS] - real.HIDDEN[MASS]) <= 4 * r.std_err[0] + 1e-9
            assert abs(v[f"{FRIC}[2]"] - real.HIDDEN[FRIC][2]) <= 4 * r.std_err[1] + 1e-9
        else:
            assert r.blockers
            with pytest.raises(sysid.SysIdRefused):
                sysid.apply(sim6_scene, r)
    assert usable >= 6, "the fit must be usable on most seeds, or it proves nothing by refusing"


def test_the_fit_beats_the_hidden_truth_on_its_own_cost(sim6_scene):
    """The failure the review found: the cost was lower at the hidden truth than at a fit called converged and ok."""
    for seed in (7, 9):
        tr = real.trials(12, seed)
        obs = real.observe(tr, seed, noise_m=0.0005)
        r = sysid.identify(sim6_scene, real.simulate, specs(), tr, obs, seed=1, tolerance=0.01, noise_floor=0.0005, restarts=1)
        fit_idx = [i for i in range(12) if i not in set(r.heldout_index)]

        def cost(vals):
            return sum((real.simulate(vals, tr[i]) - obs[i]) ** 2 for i in fit_idx)

        if r.usable:
            r.verify(sim6_scene, real.simulate)  # the stored predictions are what the sim gives
            assert sysid.contact_check(r, sim6_scene, sysid.apply(sim6_scene, r)).passed
        at_fit = cost({MASS: r.fitted[0], FRIC: (1.2, 0.005, r.fitted[1])})
        at_truth = cost(real.HIDDEN)
        assert not r.usable or at_fit <= at_truth * 1.05 + 1e-9, f"seed {seed}: usable at cost {at_fit} but truth costs {at_truth}"


def _workdir(tmp_path):
    return next((tmp_path / "home").rglob("scene.yaml")).parent


def test_the_public_measurements_do_not_hold_the_hidden_values():
    pub = real.public_measurements()
    assert MASS not in pub and FRIC not in pub and f"{FRIC}[2]" not in pub
    assert f"{FRIC}[0]" in pub and f"{FRIC}[1]" in pub
    assert not [k for k in pub if k.startswith("physics.ball.") and k not in (f"{FRIC}[0]", f"{FRIC}[1]")]


def test_live_proof_build_measure_calibrate_gates_reach_l2_and_allow_an_l2_decision(tmp_path):
    """Build, measure, calibrate, geometry gate, contact gate: the status says L2 and an L2-only decision is allowed."""
    assert run("twin", "build", "sim6").exit_code == 0
    stand = tmp_path / "stand"
    assert run("twin", "standin", "sim6", "--out", str(stand)).exit_code == 0
    assert run("twin", "decide", "sim6", "contact_outcome").exit_code == 1  # L1 blocks it
    m = run("twin", "measure", "sim6", str(stand / "measurement.json"))
    assert m.exit_code == 0, m.output
    t0 = time.monotonic()
    c = run("--json", "twin", "calibrate", "sim6", "--restarts", "0")
    assert c.exit_code == 0, c.output
    assert time.monotonic() - t0 < sysid.MAX_SECONDS
    out = json.loads(c.output)
    assert out["usable"] and out["within_tolerance"] and out["status"]["level"] == "L1"
    assert "stale" not in "".join(out["status"]["to_reach_next"].get("L2", [])) and out["status"]["stale_gates"] == []
    assert out["status"]["to_reach_next"]["L2"] == ["geometry gate not passed", "contact gate not passed"]
    wd = _workdir(tmp_path)
    assert run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json")).exit_code == 1  # order
    g = run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
    assert g.exit_code == 0, g.output
    k = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
    assert k.exit_code == 0, k.output
    s = json.loads(run("--json", "twin", "status", "sim6").output)
    assert s["level"] == "L2" and s["gates_passed"] == ["geometry", "contact"]
    d = run("twin", "decide", "sim6", "contact_outcome")
    assert d.exit_code == 0 and "allowed at L2" in d.output
    scene = Scene.load(wd / "scene.yaml")
    assert scene.values[MASS].source.tag == "identified" and scene.values[FRIC].source.tag == "measured"
    assert scene.values[FRIC].element_source(2).tag == "identified"


def test_calibrate_without_measurements_writes_the_evidence_and_prints_the_real_missing_steps(tmp_path):
    run("twin", "build", "sim6")
    r = run("--json", "twin", "calibrate", "sim6", "--restarts", "0")
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["written"] and out["usable"] and out["within_tolerance"] and out["heldout_rms"] < out["tolerance"]
    assert out["status"]["stale_gates"] == [] and out["status"]["level"] == "L1"
    needs = " ".join(out["status"]["to_reach_next"]["L2"])
    assert "weak:" in needs and "geometry gate not passed" in needs
    assert "stale" not in run("twin", "status", "sim6").output
    wd = _workdir(tmp_path)
    scene = Scene.load(wd / "scene.yaml")
    assert scene.values[MASS].source.ref == f"sysid:{out['run_id']}" and scene.values[MASS].source.tag == "identified"
    ev = json.loads((wd / "contact_evidence.json").read_text())
    assert len(ev["predicted"]) == len(ev["observed"]) >= 5
    saved = sysid.SysIdResult.from_json((wd / "sysid.json").read_text())
    assert saved.run_id == out["run_id"] and saved.usable


def test_the_cli_leaves_the_scene_alone_when_the_residual_is_over_the_tolerance(tmp_path):
    run("twin", "build", "sim6")
    scene_file = next((tmp_path / "home").rglob("scene.yaml"))
    before = scene_file.read_text()
    r = run("twin", "calibrate", "sim6", "--tolerance", "0.00001", "--restarts", "0")
    assert r.exit_code == 1 and "held-out residual" in r.output and "OVER tolerance" in r.output
    assert scene_file.read_text() == before and not (scene_file.parent / "sysid.json").exists()


def test_the_cli_refuses_without_a_twin_and_with_bad_numbers():
    assert run("twin", "calibrate", "sim6").exit_code == 1
    run("twin", "build", "sim6")
    assert run("twin", "calibrate", "sim6", "--trials", "6").exit_code == 1
    assert run("twin", "calibrate", "sim6", "--tolerance", "nan").exit_code == 1
    assert run("twin", "calibrate", "sim6", "--max-seconds", "301").exit_code == 1
    assert run("twin", "calibrate", "sim9").exit_code == 2


def test_measure_cli_refuses_bad_files_and_leaves_the_scene_alone(tmp_path):
    run("twin", "build", "sim6")
    f = _workdir(tmp_path) / "scene.yaml"
    before = f.read_text()
    for body in ('{"ref": "r", "values": {"geometry.ball.radius_m": NaN}}', '{"ref": "r", "values": {"geometry.nope": 1}}',
                 '{"ref": "", "values": {"geometry.ball.radius_m": 0.02}}', '{"values": {"geometry.ball.radius_m": 0.02}}',
                 '{"ref": "r", "values": {"geometry.ball.radius_m": true}}', '{"ref": "r", "values": {"geometry.ball.radius_m": "0.02"}}',
                 '{"ref": "r", "values": {"geometry.table.pos_m": 0.1}}', "[]", "not json"):
        p = tmp_path / "m.json"
        p.write_text(body)
        assert run("twin", "measure", "sim6", str(p)).exit_code == 1, body
        assert f.read_text() == before
    assert run("twin", "measure", "sim6", str(tmp_path / "missing.json")).exit_code == 1


# ---------------------------------------------------------------------------------- round 2: stale contact evidence


@pytest.fixture(scope="module")
def l2_template(tmp_path_factory):
    """build, standin, measure, calibrate, geometry gate, contact gate: an L2 twin, made once and copied per test."""
    root = tmp_path_factory.mktemp("l2")
    old = os.environ.get("RPLAT_HOME")
    os.environ["RPLAT_HOME"] = str(root / "home")
    try:
        assert run("twin", "build", "sim6").exit_code == 0
        stand = root / "stand"
        assert run("twin", "standin", "sim6", "--out", str(stand)).exit_code == 0
        assert run("twin", "measure", "sim6", str(stand / "measurement.json")).exit_code == 0
        c = run("twin", "calibrate", "sim6", "--restarts", "0")
        assert c.exit_code == 0, c.output
        wd = next((root / "home").rglob("scene.yaml")).parent
        assert run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json")).exit_code == 0
        assert run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json")).exit_code == 0
        assert json.loads(run("--json", "twin", "status", "sim6").output)["level"] == "L2"
    finally:
        if old is None:
            os.environ.pop("RPLAT_HOME")
        else:
            os.environ["RPLAT_HOME"] = old
    return root


def _l2(tmp_path, l2_template):
    """A private copy of the L2 twin: (the standin directory, the twin's work directory)."""
    shutil.copytree(l2_template, tmp_path / "copy")
    os.environ["RPLAT_HOME"] = str(tmp_path / "copy" / "home")
    return tmp_path / "copy" / "stand", next((tmp_path / "copy" / "home").rglob("scene.yaml")).parent


def test_the_contact_evidence_names_its_scene_and_its_fit(tmp_path, l2_template):
    _stand, wd = _l2(tmp_path, l2_template)
    ev = json.loads((wd / "contact_evidence.json").read_text())
    scene = Scene.load(wd / "scene.yaml")
    saved = sysid.SysIdResult.from_json((wd / "sysid.json").read_text())
    assert ev["scene_digest"] == scene.digest() and ev["run_id"] == saved.run_id


def test_stale_contact_evidence_cannot_bring_l2_back(tmp_path, l2_template):
    """The review's repro: change a measured friction, rerun geometry, replay the old contact evidence."""
    stand, wd = _l2(tmp_path, l2_template)
    old = (wd / "contact_evidence.json").read_text()
    other = tmp_path / "friction.json"
    other.write_text(json.dumps({"ref": "bench-2", "values": {f"{FRIC}[0]": 1.9}}))
    assert run("twin", "measure", "sim6", str(other)).exit_code == 0
    s = json.loads(run("--json", "twin", "status", "sim6").output)
    assert s["level"] == "L1" and s["stale_gates"] == ["geometry", "contact"]  # any scene change makes both stale
    assert run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json")).exit_code == 0
    r = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
    assert r.exit_code == 1 and "stale contact evidence" in r.output and "calibrate" in r.output
    assert (wd / "contact_evidence.json").read_text() == old
    assert json.loads(run("--json", "twin", "status", "sim6").output)["level"] == "L1"
    assert run("twin", "decide", "sim6", "contact_outcome").exit_code == 1


def test_contact_evidence_forged_to_the_current_scene_is_still_checked_against_the_saved_fit(tmp_path, l2_template):
    stand, wd = _l2(tmp_path, l2_template)
    other = tmp_path / "friction.json"
    other.write_text(json.dumps({"ref": "bench-2", "values": {f"{FRIC}[0]": 1.9}}))
    run("twin", "measure", "sim6", str(other))
    run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
    ev = json.loads((wd / "contact_evidence.json").read_text())
    ev["scene_digest"] = Scene.load(wd / "scene.yaml").digest()  # claims the current scene
    cases = []
    cases.append({**ev, "run_id": "sysid-000000000000"})
    cases.append({**ev, "predicted": [x + 0.001 for x in ev["predicted"]]})
    cases.append({k: v for k, v in ev.items() if k != "run_id"})
    cases.append({k: v for k, v in ev.items() if k != "scene_digest"})
    cases.append({**ev, "scene_digest": 5})
    for i, c in enumerate(cases):
        p = tmp_path / f"ev{i}.json"
        p.write_text(json.dumps(c))
        assert run("twin", "gate", "sim6", "contact", "-e", str(p)).exit_code == 1, i
    (wd / "sysid.json").unlink()
    p = tmp_path / "ev.json"
    p.write_text(json.dumps(ev))
    assert run("twin", "gate", "sim6", "contact", "-e", str(p)).exit_code == 1  # no saved fit to check against


def test_hand_written_contact_evidence_is_still_judged_as_given(tmp_path):
    """Evidence with neither key is the caller's own (B08's path); only calibration evidence is bound to a scene."""
    stand = tmp_path / "stand"
    run("twin", "build", "sim6")
    run("twin", "standin", "sim6", "--out", str(stand))
    run("twin", "measure", "sim6", str(stand / "measurement.json"))
    run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
    p = tmp_path / "hand.json"
    p.write_text(json.dumps({"predicted": [0.1] * 6, "observed": [0.1001] * 6, "tolerance": 0.01}))
    assert run("twin", "gate", "sim6", "contact", "-e", str(p)).exit_code == 0


def test_geometry_evidence_is_measurements_compared_with_the_current_scene_so_it_cannot_go_stale(tmp_path, l2_template):
    """Replaying old geometry evidence after a geometry change gets the real, new error, never the old pass."""
    stand, _wd = _l2(tmp_path, l2_template)
    ch = tmp_path / "geo.json"
    ch.write_text(json.dumps({"ref": "bench-3", "values": {"geometry.ball.radius_m": 0.03}}))
    assert run("twin", "measure", "sim6", str(ch)).exit_code == 0
    g = run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
    assert g.exit_code == 1 and "FAIL" in g.output
