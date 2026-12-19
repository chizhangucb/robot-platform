"""B09 review round 3: evidence bound to what the fit really used, a simulator that honours the scene or refuses it,
uncertainty that is never 0, a restart floor no flag switches off, and a precision rule that works at 0.

Each test names the probe it comes from (Codex round 3: check_replay, check_scene, check_zero; live lane 3:
l3_probes, l3_cli_restarts)."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from b08_helpers import good_geom
from sysid_helpers import MASS, ROLL, make_trials, real, resigned, specs, toy

from rplat.adapters.robot import _sim6_trials as live
from rplat.cli.twin import BASE_SCENE, _check_sysid_evidence
from rplat.twin import sysid
from rplat.twin.gates import HAND_WRITTEN, GateError, TwinState, contact_gate, geometry_gate
from rplat.twin.scene import base_keys
from rplat.twin.sysid import ParamSpec, SysIdError, SysIdRefused, SysIdResult, identify

TOL = 0.01


def fit(scene, sim=toy, n=24, **kw):
    trials = make_trials(n)
    kw.setdefault("seed", 1)
    kw.setdefault("tolerance", TOL)
    return identify(scene, sim, kw.pop("params", None) or specs(), trials, real(trials), **kw)


@pytest.fixture(scope="module")
def calibrated(trial_scene):
    """A usable fit that recorded what the simulator runs (the toy outcome, the real runner's account of the physics),
    its base scene and the scene it made."""
    r = fit(trial_scene, sim_config=live.effective_config)
    assert r.usable and r.sim_config is not None, r.blockers
    return r, trial_scene, sysid.apply(trial_scene, r)


@pytest.fixture
def toy_station(monkeypatch):
    """The fits here are made with the toy; the contact gate runs the saved fit again on the station's simulator
    (T3, ``SysIdResult.verify``), so the toy stands in for it."""
    monkeypatch.setattr(live, "simulate", toy)


def _twin_dir(tmp_path, r, base):
    t = SimpleNamespace(dir=Path(tmp_path), name="sim6")
    (t.dir / "sysid.json").write_text(r.to_json())
    (t.dir / BASE_SCENE).write_text(base.to_yaml())
    return t


def _evidence(r, scene):
    return {
        "scene_digest": scene.digest(),
        "run_id": r.run_id,
        "predicted": list(r.heldout_predicted),
        "observed": list(r.heldout_observed),
        "tolerance": r.tolerance,
    }


# ---------------------------------------------------------------------------------- 1. P1 relabelled evidence


def test_relabelled_evidence_for_a_changed_mass_is_refused(tmp_path, calibrated):
    """check_replay: change the mass, put the new digest in the evidence; the old predictions were accepted."""
    r, base, fitted = calibrated
    changed = fitted.with_value(MASS, 0.09, "measured", "different-mass")
    t = _twin_dir(tmp_path, r, base)
    with pytest.raises(GateError, match=r"physics.ball.mass_kg is 0.09 in this scene"):
        _check_sysid_evidence(t, changed, _evidence(r, changed))


def test_relabelled_evidence_on_an_equal_looking_scene_with_other_provenance_is_refused(tmp_path, calibrated):
    """check_replay: the same value, a different source; the digest differs, the probe replayed it under the new one."""
    r, base, fitted = calibrated
    same = fitted.with_value(MASS, fitted.get(MASS), "measured", "different-source")
    assert same.digest() != fitted.digest()
    t = _twin_dir(tmp_path, r, base)
    with pytest.raises(GateError, match=r"comes from measured \(different-source\)"):
        _check_sysid_evidence(t, same, _evidence(r, same))


def test_relabelled_evidence_after_a_change_to_an_unfitted_value_is_refused(tmp_path, calibrated):
    r, base, fitted = calibrated
    other = fitted.with_value("physics.tray.friction", (0.9, 0.005, 0.0001), "measured", "bench-2")
    t = _twin_dir(tmp_path, r, base)
    with pytest.raises(GateError, match="changed since apply"):
        _check_sysid_evidence(t, other, _evidence(r, other))


@pytest.mark.usefixtures("toy_station")
def test_calibration_evidence_on_the_scene_the_fit_made_is_accepted_as_sysid(tmp_path, calibrated):
    r, base, fitted = calibrated
    t = _twin_dir(tmp_path, r, base)
    assert _check_sysid_evidence(t, fitted, _evidence(r, fitted)).source == f"sysid:{r.run_id}"


def test_calibration_evidence_needs_the_saved_base_scene(tmp_path, calibrated):
    r, base, fitted = calibrated
    t = _twin_dir(tmp_path, r, base)
    (t.dir / BASE_SCENE).unlink()
    with pytest.raises(GateError, match="no usable saved fit"):
        _check_sysid_evidence(t, fitted, _evidence(r, fitted))
    other_base = base.with_value("physics.jaw.friction", (1.4, 0.01, 0.001), "measured", "x")
    (t.dir / BASE_SCENE).write_text(other_base.to_yaml())
    with pytest.raises(GateError, match="not the one run"):
        _check_sysid_evidence(t, fitted, _evidence(r, fitted))


def test_calibration_evidence_with_a_widened_tolerance_is_refused(tmp_path, calibrated):
    r, base, fitted = calibrated
    t = _twin_dir(tmp_path, r, base)
    with pytest.raises(GateError, match="tolerance"):
        _check_sysid_evidence(t, fitted, {**_evidence(r, fitted), "tolerance": 0.05})


@pytest.mark.parametrize("drop", ["scene_digest", "run_id"])
def test_evidence_with_one_of_the_two_keys_is_refused_with_the_right_words(tmp_path, calibrated, drop):
    r, base, fitted = calibrated
    t = _twin_dir(tmp_path, r, base)
    ev = {k: v for k, v in _evidence(r, fitted).items() if k != drop}
    with pytest.raises(GateError, match="must name both scene_digest and run_id"):
        _check_sysid_evidence(t, fitted, ev)


def test_hand_written_evidence_is_judged_as_given_and_says_so(tmp_path, calibrated):
    r, base, fitted = calibrated
    t = _twin_dir(tmp_path, r, base)
    assert (
        _check_sysid_evidence(t, fitted, {"predicted": [0.1] * 6, "observed": [0.1] * 6, "tolerance": 0.01}).source
        == HAND_WRITTEN
    )


def test_check_calibrated_recomputes_everything_from_the_scenes(calibrated):
    r, base, fitted = calibrated
    sysid.check_calibrated(r, base, fitted, live.effective_config)
    with pytest.raises(SysIdRefused, match="mass_kg is 0.09"):
        sysid.check_calibrated(r, base, fitted.with_value(MASS, 0.09, "measured", "m"), live.effective_config)
    with pytest.raises(SysIdRefused, match="base scene"):
        sysid.check_calibrated(r, fitted, fitted, live.effective_config)


def test_a_gate_record_keeps_its_evidence_source(trial_scene):
    st = TwinState()
    st.record(geometry_gate(trial_scene, good_geom(trial_scene, off=0), 0.001), trial_scene.digest())
    res = replace(contact_gate(trial_scene, [0.1] * 6, [0.1] * 6, 0.01), source="sysid:sysid-0123456789ab")
    st.record(res, trial_scene.digest())  # T3: the source comes with the result, never beside it
    back = TwinState.from_json(st.to_json())
    assert back.source("geometry") == HAND_WRITTEN and back.source("contact") == "sysid:sysid-0123456789ab"
    for bad in ("sysid:other", "", None, "calibrated"):
        with pytest.raises(GateError, match="evidence source"):
            replace(res, source=bad)
    d = json.loads(st.to_json())
    d["results"]["geometry"]["source"] = "sysid:sysid-0123456789ab"  # only contact evidence can come from a fit
    with pytest.raises(GateError, match="evidence source"):
        TwinState.from_json(json.dumps(d))
    d = json.loads(st.to_json())
    del d["results"]["contact"]["source"]  # a record from before sources were kept: still read, source unknown
    assert TwinState.from_json(json.dumps(d)).source("contact") is None


# ---------------------------------------------------------------------------------- 2. P1 the simulator honours the scene


def test_the_trials_use_the_scenes_gravity():
    """check_scene: zero gravity in the values gave the same outcome as the scene's gravity (0.103 both)."""
    t = {"force_n": 0.3, "duration_s": 0.07}
    vals = live.real_values()
    a = live.simulate(vals, t)
    b = live.simulate({**vals, "physics.gravity_mps2": (0.0, 0.0, 0.0)}, t)
    assert a != b and b > 4 * a  # with no gravity there is no rolling friction to stop the ball
    assert live.effective_config({**vals, "physics.gravity_mps2": (0.0, 0.0, 0.0)})["physics"][
        "physics.gravity_mps2"
    ] == [0.0, 0.0, 0.0]


def test_the_trials_use_the_scenes_time_step_or_refuse_it(sim6_scene):
    """check_scene: the scene said 0.002, the trials ran 0.0005 without saying so."""
    t = {"force_n": 0.3, "duration_s": 0.07}
    vals = {k: v.value for k, v in sim6_scene.values.items()}
    with pytest.raises(live.SceneNotHonoured, match=r"physics.timestep_s = 0.002"):
        live.simulate(vals, t)
    with pytest.raises(live.SceneNotHonoured, match="not given"):
        live.simulate({k: v for k, v in vals.items() if k != "physics.timestep_s"}, t)
    for dt in (0.0005, 0.00025):
        assert live.effective_config({**vals, "physics.timestep_s": dt})["physics"]["physics.timestep_s"] == dt
    assert live.simulate({**vals, "physics.timestep_s": 0.0005}, t) != live.simulate(
        {**vals, "physics.timestep_s": 0.0001}, t
    )


def test_every_physics_value_of_the_scene_is_written_into_the_model(sim6_scene):
    assert set(live.physics_keys()) == {k for k in base_keys("sim6") if k.startswith("physics.")}
    vals = {
        **live.real_values(),
        "physics.joint.wrist_roll.damping": 0.77,
        "physics.actuator.gripper.kp": 9.5,
        "physics.joint.elbow_flex.armature": 0.03,
        "physics.joint.gripper.frictionloss": 0.2,
        "physics.jaw.friction": (1.1, 0.02, 0.002),
        "physics.tray.friction": (0.7, 0.004, 0.0002),
    }
    m, cfg = live._build(vals)
    for k, v in vals.items():
        got = cfg["physics"][k]
        assert np.allclose(got, v), k
    a = m.actuator("gripper").id
    assert m.actuator_biasprm[a, 1] == -9.5  # a position servo's bias moves with its gain


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("physics.ball.restitution", 0.5, "no place for this physics value"),
        ("physics.gravity_mps2", (0.0, -9.81), "3 numbers"),
        ("physics.ball.mass_kg", True, "not a finite number"),
        ("physics.ball.mass_kg", float("nan"), "not a finite number"),
        ("physics.timestep_s", 0.00001, "too slow"),
        ("geometry.ball.radius_m", 0.03, "pinned cell's geometry"),
        ("geometry.nope.x", 1.0, "pinned cell's geometry"),
    ],
)
def test_what_the_trials_cannot_honour_is_refused_by_name(key, value, match):
    with pytest.raises(live.SceneNotHonoured, match=match):
        live.simulate({**live.real_values(), key: value}, {"force_n": 0.3, "duration_s": 0.07})


def test_cameras_do_not_touch_a_push_and_are_not_read(trial_scene):
    vals = {k: v.value for k, v in trial_scene.values.items()}
    assert live.effective_config(vals) == live.effective_config({**vals, "cameras.front.fovy_deg": 10.0})


def test_identify_refuses_a_scene_the_simulator_cannot_honour_before_any_trial(sim6_scene):
    calls = []

    def sim(v, t):
        calls.append(t)
        return toy(v, t)

    with pytest.raises(SysIdError, match="cannot run the scene as given.*timestep_s = 0.002"):
        fit(sim6_scene, sim=sim, sim_config=live.effective_config)
    assert calls == []


def test_the_fit_records_the_physics_its_trials_ran_and_it_is_part_of_the_run_id(calibrated):
    r, _base, _fitted = calibrated
    assert r.sim_config["physics"]["physics.timestep_s"] == live.REAL_TIMESTEP_S
    assert r.sim_config["physics"][MASS] == r.fitted[0]
    assert SysIdResult.from_json(r.to_json()).sim_config == r.sim_config
    d = json.loads(r.to_json())
    d["sim_config"]["physics"]["physics.timestep_s"] = 0.0001
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))


def test_evidence_is_refused_when_the_simulator_now_runs_other_physics(calibrated):
    r, base, fitted = calibrated

    def other(values):
        cfg = live.effective_config(values)
        cfg["physics"]["physics.timestep_s"] = 0.0001
        return cfg

    with pytest.raises(SysIdRefused, match="other physics.*timestep_s: 0.0005 -> 0.0001"):
        sysid.check_calibrated(r, base, fitted, other)
    with pytest.raises(SysIdRefused, match="both are needed"):
        sysid.check_calibrated(r, base, fitted, None)
    plain = fit(base)  # no account of its physics
    with pytest.raises(SysIdRefused, match="both are needed"):
        sysid.check_calibrated(plain, base, sysid.apply(base, plain), live.effective_config)


def test_the_stand_in_publishes_the_step_it_runs_at():
    assert live.public_measurements()["physics.timestep_s"] == live.REAL_TIMESTEP_S


# ---------------------------------------------------------------------------------- 3. P2 uncertainty never 0


def _zero_sim(v, t):
    return v["physics.gravity_mps2"][0] * t["a"]


def _zero_fit(scene, floor):
    tr = [{"a": float(i + 1)} for i in range(24)]
    return identify(
        scene,
        _zero_sim,
        [ParamSpec("physics.gravity_mps2", -1, 1, index=0)],
        tr,
        [0.0] * 24,
        seed=1,
        tolerance=TOL,
        noise_floor=floor,
    )


@pytest.mark.parametrize("floor", [1e-200, 5e-324, 1e-155, 0.0, -1e-4, float("nan"), float("inf")])
def test_a_noise_floor_that_underflows_or_is_not_a_number_is_refused(sim6_scene, floor):
    """check_zero: a floor of 1e-200 squared to 0, the error bar was 0 and a fitted 0 passed apply and contact."""
    with pytest.raises(SysIdError, match="noise_floor|max_seconds"):
        _zero_fit(sim6_scene, floor)


def test_the_smallest_noise_floor_still_gives_a_real_error_bar(sim6_scene):
    r = _zero_fit(sim6_scene, sysid.MIN_NOISE_FLOOR)
    assert all(0 < s < float("inf") for s in r.std_err)


def test_error_bars_are_worked_out_in_standard_deviations():
    """sigma ** 2 underflowed to 0 for a floor of 1e-160; sqrt(d) * sigma does not."""
    jac = np.array([[1.0], [2.0], [3.0]])
    se, _ = sysid._std_err(jac, np.zeros(3), 1e-160)
    assert se[0] > 0 and np.isfinite(se[0])


def test_a_saved_result_with_a_zero_error_bar_or_a_tiny_floor_is_refused(sim6_scene):
    r = fit(sim6_scene)
    for edit in (lambda d: d["std_err"].__setitem__(0, 0.0), lambda d: d.update(noise_floor=1e-200)):
        d = json.loads(r.to_json())
        edit(d)
        with pytest.raises(SysIdError, match="std_err|noise_floor"):
            SysIdResult.from_json(json.dumps(d))


# ---------------------------------------------------------------------------------- 4. P3 restart floor


def test_restarts_0_is_exploration_only_and_never_usable(sim6_scene):
    """l3_cli_restarts: with --restarts 0 one start passed "at least half" and the error bar was the Jacobian's alone."""
    r = fit(sim6_scene, restarts=0)
    assert r.starts_ok == 1 and not r.usable
    assert any("needs at least 2 finished starts" in b for b in r.blockers)
    with pytest.raises(SysIdRefused, match="needs at least 2 finished starts"):
        sysid.apply(sim6_scene, r)
    with pytest.raises(SysIdRefused, match="needs at least 2 finished starts"):
        sysid.contact_check(r, sim6_scene)


def test_one_finished_start_of_two_is_not_usable(sim6_scene):
    """l3_probes_b: 1 of 2 starts finished passed "at least half". The random start is put where the sim fails."""
    seed = next(
        s for s in range(50) if 0.005 + np.random.default_rng([s, 11]).uniform(0.1, 0.9, size=2)[0] * 0.095 > 0.07
    )

    def fragile(v, t):
        if v[MASS] > 0.06:
            raise RuntimeError("the simulation went unstable")
        return toy(v, t)

    r = fit(sim6_scene, sim=fragile, restarts=1, seed=seed)
    assert r.starts_ok == 1 and 2 * r.starts_ok >= r.restarts + 1  # "at least half" holds, and must not be enough
    assert not r.usable and any(
        "needs at least 2 finished starts" in b and "(1 of 2 finished)" in b for b in r.blockers
    )


def test_two_starts_that_finish_but_do_not_agree_give_no_scatter_and_no_usable_fit(sim6_scene):
    r = fit(sim6_scene, restarts=3)
    assert r.usable and r.scatter_n >= 2
    d = json.loads(r.to_json())
    d["scatter_n"] = 1
    lone = resigned(d)
    assert not lone.usable and any("starts reaching the best fit" in b for b in lone.blockers)


@pytest.mark.parametrize("bad", [0, 99, True, 1.5, None])
def test_scatter_n_is_checked_on_load(sim6_scene, bad):
    d = json.loads(fit(sim6_scene).to_json())
    d["scatter_n"] = bad
    with pytest.raises(SysIdError):
        SysIdResult.from_json(json.dumps(d))


# ---------------------------------------------------------------------------------- 5. P3 zero-valued parameters


@pytest.mark.parametrize("truth", [0.0, 1e-3, 0.1])
def test_a_tightly_pinned_value_at_zero_near_zero_or_normal_is_ok(sim6_scene, truth):
    """l3_probes A1: true 0 was "unidentifiable" with an error bar of 1e-5 of its range, forever."""
    rng = np.random.default_rng(0)
    tr = [{"a": float(a), "b": float(b)} for a, b in zip(np.linspace(0.5, 2.0, 24), rng.uniform(-1, 1, 24))]
    noise = np.random.default_rng(5)
    obs = [0.5 * truth * t["a"] ** 2 + 0.1 * t["b"] + float(noise.normal(0, 1e-4)) for t in tr]
    g = ParamSpec("physics.gravity_mps2", -1.0, 1.0, index=0)
    r = identify(
        sim6_scene,
        lambda v, t: 0.5 * v["physics.gravity_mps2"][0] * t["a"] ** 2 + 0.1 * t["b"],
        [g],
        tr,
        obs,
        seed=1,
        tolerance=TOL,
        noise_floor=1e-4,
    )
    assert r.statuses[g.name] == "ok", r.blockers
    assert r.fitted[0] == pytest.approx(truth, abs=1e-3)


def test_the_scale_defaults_to_a_share_of_the_bounds_and_can_be_given():
    assert ParamSpec(MASS, 0.005, 0.1).scale == pytest.approx(sysid.SCALE_SHARE * 0.095)
    assert ParamSpec(MASS, 0.005, 0.1, scale=0.03).scale == 0.03
    for bad in (0, -1.0, float("nan"), float("inf"), True, "1"):
        with pytest.raises(SysIdError, match="scale"):
            ParamSpec(MASS, 0.005, 0.1, scale=bad)


def test_the_scale_is_part_of_the_run_id(sim6_scene):
    a = fit(sim6_scene)
    b = fit(sim6_scene, params=[ParamSpec(MASS, 0.005, 0.1, scale=0.02), ParamSpec(ROLL, 0.001, 0.05, index=2)])
    assert a.run_id != b.run_id


def _with_se(r, i, se):
    d = json.loads(r.to_json())
    d["std_err"][i] = se
    return resigned(d)


def test_max_rel_value_err_at_its_edge_and_named_in_the_refusal(sim6_scene):
    r = fit(sim6_scene)
    p, x = r.params[0], r.fitted[0]
    limit = sysid.MAX_REL_VALUE_ERR * max(abs(x), p.scale)
    assert limit < sysid.MAX_REL_STD_ERR * p.span  # so this edge is the value rule's, not the range rule's
    assert _with_se(r, 0, limit * 0.99).status(0) == "ok"
    over = _with_se(r, 0, limit * 1.01)
    assert over.status(0) == "imprecise" and not over.usable
    (why,) = [b for b in over.blockers if b.startswith(p.name)]
    assert (
        "MAX_REL_VALUE_ERR" in why and f"{limit * 1.01:.3g}" in why and f"{abs(x):.4g}" in why and f"{limit:.3g}" in why
    )


def test_the_range_rule_and_an_infinite_error_bar_are_still_unidentifiable_and_say_why(sim6_scene):
    r = fit(sim6_scene)
    p = r.params[0]
    wide = _with_se(r, 0, sysid.MAX_REL_STD_ERR * p.span * 1.5)
    assert wide.status(0) == "unidentifiable" and any("MAX_REL_STD_ERR" in b for b in wide.blockers)
    blind = _with_se(r, 0, None)  # None in the file is inf
    assert blind.status(0) == "unidentifiable" and any("do not move it" in b for b in blind.blockers)


# ---------------------------------------------------------------------------------- Grok self-check (round 3)


def test_a_mass_written_by_the_runner_reaches_the_contact_solver(monkeypatch):
    """Grok: writing body_mass without mj_setConst left the solver's inverse weight at the asset's 0.02 kg, so the
    trial ran the old mass's contact while sim_config reported the new one (0.0207 m vs 0.0128 m at 0.034 kg)."""
    import mujoco

    from rplat import assets
    from rplat.adapters.robot.sim6 import ASSET

    xml = assets.asset_path(ASSET).read_text()
    xml = xml.replace('timestep="0.002"', 'timestep="0.0005"').replace(
        'size="0.02" mass="0.02" material="ball" condim="6"\n            friction="1.2 0.005 0.01"',
        'size="0.02" mass="0.034" material="ball" condim="6"\n            friction="1.2 0.005 0.02"',
    )
    assert 'mass="0.034"' in xml and 'timestep="0.0005"' in xml
    compiled = mujoco.MjModel.from_xml_string(xml)  # the same ball, its mass compiled in
    t = {"force_n": 0.3, "duration_s": 0.07}
    written = live.simulate(live.real_values(), t)
    live._pristine()
    monkeypatch.setitem(live._CACHE, "model", compiled)
    assert written == pytest.approx(live.simulate({}, t), abs=1e-9)


@pytest.mark.parametrize(
    "trial",
    [
        {"force_n": 0.3, "duration_s": float("nan")},
        {"force_n": 0.3, "duration_s": 0.0},
        {"force_n": 0.3, "duration_s": -1.0},
        {"force_n": float("inf"), "duration_s": 0.07},
        {"force_n": True, "duration_s": 0.07},
        {"force_n": 0.3},
        {"force_n": 0.3, "duration_s": 0.07, "spin": 1.0},
        {"force_n": 0.3, "duration_s": 0.6},
    ],
)
def test_a_push_the_protocol_cannot_run_is_refused_not_read_as_zero(trial):
    """Grok: a NaN, 0 or negative duration applied no force and returned a clean 0.0 m."""
    with pytest.raises(live.TrialRefused):
        live.simulate(live.real_values(), trial)
