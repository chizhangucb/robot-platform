"""B09 live: calibrate an L2-bound twin of sim6 against a MuJoCo sim whose mass and friction it is not told."""

import json
import os
import shutil
import time

import numpy as np
import pytest
from sysid_helpers import resigned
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


def test_sim_is_deterministic_and_leaves_the_model_alone(trial_scene):
    t = real.trials(3, 0)[1]
    pristine = real._pristine()
    before = (
        pristine.body_mass.copy(),
        pristine.geom_friction.copy(),
        float(pristine.opt.timestep),
        pristine.opt.gravity.copy(),
    )
    a = real.simulate(real.real_values(), t)
    assert real.simulate(real.real_values(), t) == a
    twin = {k: v.value for k, v in trial_scene.values.items()}
    assert real.simulate(twin, t) == real.simulate(twin, t)  # untouched defaults after an override run
    assert real.simulate(twin, t) != a
    after = (pristine.body_mass, pristine.geom_friction, float(pristine.opt.timestep), pristine.opt.gravity)
    assert all(np.array_equal(x, y) for x, y in zip(before, after))


@pytest.mark.parametrize("force", [1e8, 1e9, 1e12])
def test_a_diverged_sim_is_an_error_not_a_number(force):
    """Round 3: the mass 0.08 case that used to diverge was the stale solver weight (fixed with mj_setConst); a
    huge push still blows the state up, and that is an error, never an outcome. MuJoCo resets itself and steps on
    when that happens, inside a block of steps too (1e8 N blows up early in the push and leaves time to recover)."""
    with pytest.raises(real.TrialUnstable):
        real.simulate(real.real_values(), {"force_n": force, "duration_s": 0.1})


def fit_seed(scene, seed, n=24, restarts=2):
    tr = real.trials(n, seed)
    return sysid.identify(
        scene,
        real.simulate,
        specs(),
        tr,
        real.observe(tr, seed, noise_m=0.0005),
        seed=1,
        tolerance=0.01,
        noise_floor=0.0005,
        restarts=restarts,
        sim_config=real.effective_config,
    )


def test_it_recovers_the_hidden_mass_and_friction_on_every_trial_seed_or_says_it_cannot(trial_scene):
    """Seed 0's trials here, and seed 1's through the CLI in the live proof below. A fit is either within 10 percent on both values or reported not usable: "ok"
    never stands on a wrong answer (before the fix, 6 of 12 seeds were usable and some were 10 to 16 percent off).
    A usable fit also beats the hidden truth on its own cost (review round 1: the cost was lower at the truth than at a
    fit called converged and ok), and its stored predictions are what the sim gives.
    Round 3: a usable fit needs 2 starts reaching its cost, so this runs 3 starts (2 seldom both reach it), and with
    the solver's weights right (mj_setConst) it runs the CLI's 24 pushes: at 14, 5 of 12 seeds were usable; at 24,
    12 of 12, none more than 4.6 percent off. One seed here keeps CI under its 10 minutes (a fit is about 15 s here
    and two to three times that on CI); the PR's seed sweep runs the CLI's own call on seeds 0 to 7."""
    for seed in (0,):
        r = fit_seed(trial_scene, seed)
        v = r.values()
        near = abs(v[MASS] / real.HIDDEN[MASS] - 1) <= 0.10 and abs(v[f"{FRIC}[2]"] / real.HIDDEN[FRIC][2] - 1) <= 0.10
        if r.usable:
            assert near, f"seed {seed}: usable but {v}"
            assert r.within_tolerance and r.elapsed_s < sysid.MAX_SECONDS
            # the error bars are honest: the truth is inside a few of them
            assert abs(v[MASS] - real.HIDDEN[MASS]) <= 4 * r.std_err[0] + 1e-9
            assert abs(v[f"{FRIC}[2]"] - real.HIDDEN[FRIC][2]) <= 4 * r.std_err[1] + 1e-9
            r.verify(trial_scene, real.simulate)  # the stored predictions are what the sim gives
            assert sysid.contact_check(r, trial_scene, sysid.apply(trial_scene, r), real.effective_config).passed
            tr, obs = real.trials(24, seed), real.observe(real.trials(24, seed), seed, noise_m=0.0005)
            fit_idx = [i for i in range(24) if i not in set(r.heldout_index)]

            def cost(vals):
                return sum((real.simulate(vals, tr[i]) - obs[i]) ** 2 for i in fit_idx)

            at_fit = cost({**real.real_values(), MASS: r.fitted[0], FRIC: (1.2, 0.005, r.fitted[1])})
            assert at_fit <= cost(real.real_values()) * 1.05 + 1e-9, f"seed {seed}: usable but the truth costs less"
        else:
            assert r.blockers
            with pytest.raises(sysid.SysIdRefused):
                sysid.apply(trial_scene, r)


def _workdir(tmp_path):
    return next((tmp_path / "home").rglob("scene.yaml")).parent


def test_the_public_measurements_do_not_hold_the_hidden_values():
    pub = real.public_measurements()
    assert MASS not in pub and FRIC not in pub and f"{FRIC}[2]" not in pub
    assert f"{FRIC}[0]" in pub and f"{FRIC}[1]" in pub
    assert not [k for k in pub if k.startswith("physics.ball.") and k not in (f"{FRIC}[0]", f"{FRIC}[1]")]


def test_calibrate_on_an_unmeasured_scene_is_refused_by_name_and_writes_nothing(tmp_path):
    """Round 3: the L1 scene says the cell's 2 ms step, which the push trials cannot run; before, they ran 0.5 ms and
    said nothing. Refused before any fit, the scene left alone."""
    run("twin", "build", "sim6")
    wd = _workdir(tmp_path)
    before = (wd / "scene.yaml").read_text()
    r = run("twin", "calibrate", "sim6")
    assert r.exit_code == 1 and "physics.timestep_s is 0.002 s (default" in r.output, r.output
    assert (wd / "scene.yaml").read_text() == before and not (wd / "sysid.json").exists()


def test_calibrate_says_how_to_set_a_time_step_it_can_run_and_the_way_works(tmp_path):
    """CHI-996: a fresh build has sim6's 2 ms step, which the push protocol cannot run. Calibrate names the range and
    the commands that measure the step in; following them, the step is the stand-in's 0.5 ms and calibrate runs."""
    run("twin", "build", "sim6")
    r = run("twin", "calibrate", "sim6")
    assert r.exit_code == 1 and "between 0.0001 and 0.0005 s" in r.output, r.output
    assert (
        "rplat twin standin sim6 --out DIR" in r.output and "rplat twin measure sim6 DIR/measurement.json" in r.output
    )
    assert '"physics.timestep_s": 0.0005' in r.output
    step = tmp_path / "step.json"
    step.write_text(json.dumps({"ref": "stand-in step", "values": {"physics.timestep_s": 0.0005}}))
    assert run("twin", "measure", "sim6", str(step)).exit_code == 0
    r = run("twin", "calibrate", "sim6", "--trials", "12", "--restarts", "0")
    assert "physics.timestep_s" not in r.output.split("trials ran with")[0], r.output  # not refused for its step
    assert "trials ran with: time step 0.0005 s" in r.output


def _measured(tmp_path):
    run("twin", "build", "sim6")
    stand = tmp_path / "stand"
    run("twin", "standin", "sim6", "--out", str(stand))
    assert run("twin", "measure", "sim6", str(stand / "measurement.json")).exit_code == 0
    return stand, _workdir(tmp_path)


def test_the_cli_leaves_the_scene_alone_when_the_residual_is_over_the_tolerance(tmp_path):
    _stand, wd = _measured(tmp_path)
    before = (wd / "scene.yaml").read_text()
    r = run("twin", "calibrate", "sim6", "--tolerance", "0.00001", "--restarts", "0", "--trials", "12")
    assert r.exit_code == 1 and "held-out residual" in r.output and "OVER tolerance" in r.output
    assert (wd / "scene.yaml").read_text() == before and not (wd / "sysid.json").exists()


def test_restarts_0_runs_as_exploration_and_is_refused_for_gating(tmp_path):
    """l3_cli_restarts: `--seed 2 --restarts 0` reported +/-0.00032 ok, wrote the scene and reached L2."""
    _stand, wd = _measured(tmp_path)
    before = (wd / "scene.yaml").read_text()
    r = run("--json", "twin", "calibrate", "sim6", "--seed", "2", "--restarts", "0", "--trials", "12")
    assert r.exit_code == 1
    out = json.loads(r.output)
    assert not out["usable"] and not out["written"] and out["starts_ok"] == 1
    assert any("needs at least 2 finished starts" in b for b in out["blockers"])
    assert (wd / "scene.yaml").read_text() == before and not (wd / "sysid.json").exists()


def test_the_trials_run_the_scenes_own_gravity_and_time_step(tmp_path):
    """check_scene through the CLI: a twin measured with another gravity and step runs its trials with them."""
    _stand, _wd = _measured(tmp_path)
    p = tmp_path / "phys.json"
    p.write_text(
        json.dumps(
            {"ref": "bench-g", "values": {"physics.gravity_mps2": [0.0, 0.0, -9.7], "physics.timestep_s": 0.0004}}
        )
    )
    assert run("twin", "measure", "sim6", str(p)).exit_code == 0
    r = run("--json", "twin", "calibrate", "sim6", "--trials", "12", "--restarts", "0")
    out = json.loads(r.output)
    assert out["trials_ran_with"] == {"physics.timestep_s": 0.0004, "physics.gravity_mps2": [0.0, 0.0, -9.7]}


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
    for body in (
        '{"ref": "r", "values": {"geometry.ball.radius_m": NaN}}',
        '{"ref": "r", "values": {"geometry.nope": 1}}',
        '{"ref": "", "values": {"geometry.ball.radius_m": 0.02}}',
        '{"values": {"geometry.ball.radius_m": 0.02}}',
        '{"ref": "r", "values": {"geometry.ball.radius_m": true}}',
        '{"ref": "r", "values": {"geometry.ball.radius_m": "0.02"}}',
        '{"ref": "r", "values": {"geometry.table.pos_m": 0.1}}',
        "[]",
        "not json",
    ):
        p = tmp_path / "m.json"
        p.write_text(body)
        assert run("twin", "measure", "sim6", str(p)).exit_code == 1, body
        assert f.read_text() == before
    assert run("twin", "measure", "sim6", str(tmp_path / "missing.json")).exit_code == 1


# ---------------------------------------------------------------------------------- round 2: stale contact evidence


@pytest.fixture(scope="module")
def l2_template(tmp_path_factory):
    """The live proof, run once and copied per test: build, standin, decide at L1, measure, calibrate (default
    settings), contact before geometry, geometry gate, contact gate, status, decide. Returns the root and each step's
    result for the tests to check."""
    root = tmp_path_factory.mktemp("l2")
    old = os.environ.get("RPLAT_HOME")
    os.environ["RPLAT_HOME"] = str(root / "home")
    steps = {}
    try:
        steps["build"] = run("twin", "build", "sim6")
        stand = root / "stand"
        steps["standin"] = run("twin", "standin", "sim6", "--out", str(stand))
        steps["decide_l1"] = run("twin", "decide", "sim6", "contact_outcome")
        steps["measure"] = run("twin", "measure", "sim6", str(stand / "measurement.json"))
        solves, plain = [], sysid.least_squares

        def counted(
            fun, x0, *a, **k
        ):  # evaluations per optimizer run: residual calls plus one per parameter per Jacobian
            r = plain(fun, x0, *a, **k)
            solves.append(int(r.nfev) + int(r.njev) * len(x0))
            return r

        sysid.least_squares = counted
        t0 = time.monotonic()
        try:
            steps["calibrate"] = run("--json", "twin", "calibrate", "sim6")
        finally:
            sysid.least_squares = plain
        steps["calibrate_s"] = time.monotonic() - t0
        steps["solves"] = solves
        wd = next((root / "home").rglob("scene.yaml")).parent
        steps["contact_first"] = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
        steps["geometry"] = run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
        steps["contact"] = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
        steps["status"] = run("--json", "twin", "status", "sim6")
        steps["decide_l2"] = run("twin", "decide", "sim6", "contact_outcome")
    finally:
        if old is None:
            os.environ.pop("RPLAT_HOME")
        else:
            os.environ["RPLAT_HOME"] = old
    return root, steps


def test_live_proof_build_measure_calibrate_gates_reach_l2_and_allow_an_l2_decision(l2_template):
    """Build, measure, calibrate, geometry gate, contact gate: the status says L2, the contact evidence is shown as
    the fit's, and an L2-only decision is allowed."""
    root, st = l2_template
    for k in ("build", "standin", "measure", "calibrate", "geometry", "contact", "status", "decide_l2"):
        assert st[k].exit_code == 0, (k, st[k].output)
    assert st["decide_l1"].exit_code == 1  # L1 blocks it
    assert st["calibrate_s"] < sysid.MAX_SECONDS
    out = json.loads(st["calibrate"].output)
    assert out["usable"] and out["within_tolerance"] and out["status"]["level"] == "L1" and out["scatter_n"] >= 2
    # the seed test's checks on this fit (seed 1): near the hidden values, the truth inside 4 error bars
    res = sysid.SysIdResult.from_json(next((l2_template[0] / "home").rglob("sysid.json")).read_text())
    for x, se, truth in zip(res.fitted, res.std_err, (real.HIDDEN[MASS], real.HIDDEN[FRIC][2])):
        assert abs(x / truth - 1) <= 0.10 and abs(x - truth) <= 4 * se
    assert out["trials_ran_with"] == {
        "physics.timestep_s": real.REAL_TIMESTEP_S,
        "physics.gravity_mps2": [0.0, 0.0, -9.81],
    }
    assert "stale" not in "".join(out["status"]["to_reach_next"].get("L2", [])) and out["status"]["stale_gates"] == []
    assert out["status"]["to_reach_next"]["L2"] == ["geometry gate not passed", "contact gate not passed"]
    assert st["contact_first"].exit_code == 1  # order
    s = json.loads(st["status"].output)
    assert s["level"] == "L2" and s["gates_passed"] == ["geometry", "contact"]
    assert s["gate_sources"] == {"geometry": "hand-written", "contact": f"sysid:{out['run_id']}"}
    assert "allowed at L2" in st["decide_l2"].output
    scene = Scene.load(next((root / "home").rglob("scene.yaml")))
    assert scene.values[MASS].source.tag == "identified" and scene.values[FRIC].source.tag == "measured"
    assert scene.values[FRIC].element_source(2).tag == "identified"


#: the CLI's default fit (seed 1, 24 pushes, 3 restarts) before CHI-996 loosened the stopping setting: about 65
#: evaluations per start (54, 67, 49, 82 at load 3.8), these values and error bars
BEFORE_FTOL = {
    "fitted": (0.034139719344916594, 0.01975258554214612),
    "std_err": (0.0004991353234541972, 0.0009549825041833127),
}


def test_calibrate_needs_well_under_65_evaluations_per_start_for_the_same_fit(l2_template):
    """CHI-996: SciPy's default stopping (ftol 1e-8) crawled along the mass-friction valley for about 65 evaluations a
    start. With ``sysid.FTOL`` a start takes about 40, and the fit is the same within a quarter of an error bar."""
    _root, st = l2_template
    starts = st["solves"][: sysid.RESTARTS + 1]  # one optimizer run per start; any polish runs come after
    assert len(starts) == sysid.RESTARTS + 1 and sum(starts) / len(starts) <= 48, st["solves"]
    res = sysid.SysIdResult.from_json(next((l2_template[0] / "home").rglob("sysid.json")).read_text())
    for x, old, se in zip(res.fitted, BEFORE_FTOL["fitted"], BEFORE_FTOL["std_err"]):
        assert abs(x - old) <= 0.25 * se, (res.fitted, BEFORE_FTOL)


def _l2(tmp_path, l2_template):
    """A private copy of the L2 twin: (the standin directory, the twin's work directory)."""
    shutil.copytree(l2_template[0], tmp_path / "copy")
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
    g = run("twin", "gate", "sim6", "contact", "-e", str(p))
    assert g.exit_code == 0 and "[evidence: hand-written]" in g.output
    s = run("twin", "status", "sim6")
    assert "contact (hand-written)" in s.output  # never mistaken for calibration evidence
    assert json.loads(run("--json", "twin", "status", "sim6").output)["gate_sources"]["contact"] == "hand-written"


@pytest.mark.parametrize(
    "edit,match",
    [
        (
            lambda sc: sc.with_value(MASS, 0.09, "measured", "different-mass"),
            "physics.ball.mass_kg is 0.09 in this scene",
        ),
        (lambda sc: sc.with_value(MASS, sc.get(MASS), "measured", "different-source"), "comes from measured"),
    ],
)
def test_relabelled_contact_evidence_is_refused_through_the_cli(tmp_path, l2_template, edit, match):
    """check_replay through the CLI: edit the scene, rerun geometry, put the new digest in the old evidence."""
    stand, wd = _l2(tmp_path, l2_template)
    edit(Scene.load(wd / "scene.yaml")).save(wd / "scene.yaml")
    assert run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json")).exit_code == 0
    ev = json.loads((wd / "contact_evidence.json").read_text())
    ev["scene_digest"] = Scene.load(wd / "scene.yaml").digest()
    p = tmp_path / "relabelled.json"
    p.write_text(json.dumps(ev))
    r = run("twin", "gate", "sim6", "contact", "-e", str(p))
    assert r.exit_code == 1 and match in r.output, r.output
    assert json.loads(run("--json", "twin", "status", "sim6").output)["level"] == "L1"


def test_a_hand_edited_sysid_json_gets_no_contact_pass_through_the_cli(tmp_path, l2_template):
    """CHI-1000: halving the error bars in sysid.json used to load and back a contact pass labelled sysid:...; the run
    id now hashes them, so the file is refused and the gate fails."""
    _stand, wd = _l2(tmp_path, l2_template)
    d = json.loads((wd / "sysid.json").read_text())
    d["std_err"] = [x / 2 for x in d["std_err"]]
    (wd / "sysid.json").write_text(json.dumps(d))
    r = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
    assert r.exit_code == 1 and "no usable saved fit" in r.output and "run id" in r.output, r.output


def test_a_saved_fit_whose_predictions_the_station_does_not_give_is_refused_through_the_cli(tmp_path, l2_template):
    """CHI-1000: the gate calls SysIdResult.verify. A sysid.json and evidence edited together, with the run id made
    again, hold numbers the stand-in station's simulator does not give at the fitted values: refused, never a pass."""
    stand, wd = _l2(tmp_path, l2_template)
    d = json.loads((wd / "sysid.json").read_text())
    old_id = d["run_id"]
    d["heldout_predicted"] = [x + 0.0003 for x in d["heldout_predicted"]]  # numbers the simulator does not give
    forged = resigned(d)
    (wd / "sysid.json").write_text(forged.to_json())
    scene = wd / "scene.yaml"
    scene.write_text(scene.read_text().replace(old_id, forged.run_id))  # the scene's refs name the forged run too
    assert run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json")).exit_code == 0
    ev = json.loads((wd / "contact_evidence.json").read_text())
    ev.update(predicted=list(forged.heldout_predicted), run_id=forged.run_id, scene_digest=Scene.load(scene).digest())
    (wd / "contact_evidence.json").write_text(json.dumps(ev))
    r = run("twin", "gate", "sim6", "contact", "-e", str(wd / "contact_evidence.json"))
    assert r.exit_code == 1 and "does not hold when its trials are run again" in r.output, r.output
    assert json.loads(run("--json", "twin", "status", "sim6").output)["level"] == "L1"


def test_geometry_evidence_is_measurements_compared_with_the_current_scene_so_it_cannot_go_stale(tmp_path, l2_template):
    """Replaying old geometry evidence after a geometry change gets the real, new error, never the old pass."""
    stand, _wd = _l2(tmp_path, l2_template)
    ch = tmp_path / "geo.json"
    ch.write_text(json.dumps({"ref": "bench-3", "values": {"geometry.ball.radius_m": 0.03}}))
    assert run("twin", "measure", "sim6", str(ch)).exit_code == 0
    g = run("twin", "gate", "sim6", "geometry", "-e", str(stand / "geometry.json"))
    assert g.exit_code == 1 and "FAIL" in g.output
