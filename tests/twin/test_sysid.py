"""B09: system ID recovers hidden values, reports the held-out residual, fails closed."""

import json
import math

import numpy as np
import pytest
from sysid_helpers import (
    HIDDEN_MASS,
    HIDDEN_ROLL,
    MASS,
    ROLL,
    make_trials,
    real,
    resigned,
    specs,
    toy,
    toy_blind_to_roll,
    toy_extra,
)

from rplat.twin import gates, sysid
from rplat.twin.scene import Scene, SceneError
from rplat.twin.sysid import ParamSpec, SysIdError, SysIdRefused, SysIdResult, identify

TOL = 0.01


def fit(scene, sim=toy, real_sim=toy, n=24, seed=1, noise=0.0, params=None, **kw):
    trials = make_trials(n)
    obs = real(trials, real_sim, noise=noise)
    return (
        identify(scene, sim, params or specs(), trials, obs, seed=seed, tolerance=kw.pop("tolerance", TOL), **kw),
        trials,
        obs,
    )


# ------------------------------------------------------------------------------- recovery and the held-out residual


def test_it_recovers_hidden_friction_and_mass_within_tolerance(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0002)
    v = r.values()
    assert v[MASS] == pytest.approx(HIDDEN_MASS, rel=0.03)
    assert v[f"{ROLL}[2]"] == pytest.approx(HIDDEN_ROLL, rel=0.03)
    assert r.usable and r.within_tolerance and set(r.statuses.values()) == {"ok"}


def test_the_held_out_residual_is_reported_and_is_what_the_numbers_say(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0005)
    resid = np.array(r.heldout_predicted) - np.array(r.heldout_observed)
    assert r.heldout_rms == pytest.approx(float(np.sqrt(np.mean(resid**2))))
    assert len(r.heldout_trials) >= gates.MIN_CONTACT_SAMPLES
    assert f"held-out residual (rms, {len(r.heldout_trials)} trials): {r.heldout_rms:.4g}" in r.text()
    assert r.heldout_rms > 0  # with noise the twin is still some way off, and it says so


def test_the_fit_starts_from_the_scene_and_moves_off_it(sim6_scene):
    r, *_ = fit(sim6_scene)
    assert r.initial == (sim6_scene.get(MASS), sim6_scene.get(ROLL)[2])
    assert r.fitted != r.initial


# ------------------------------------------------------------------------------------------------ truly held out


def test_held_out_trials_are_never_simulated_while_fitting(sim6_scene):
    trials = make_trials(24)
    obs = real(trials)
    calls = []

    def spy(values, trial):
        calls.append((dict(trial), values[MASS]))
        return toy(values, trial)

    r = identify(sim6_scene, spy, specs(), trials, obs, seed=1, tolerance=TOL)
    held = [dict(t) for t in r.heldout_trials]
    fitted_mass = r.fitted[0]
    held_calls = [c for c in calls if c[0] in held]
    assert held_calls, "the held-out trials are scored"
    assert all(m == fitted_mass for _, m in held_calls), "only with the final fitted values"
    assert len(held_calls) == len(held)  # once each
    assert all(calls.index(c) >= len(calls) - len(held) for c in held_calls)  # and last


def test_corrupting_the_held_out_observations_changes_no_fitted_value(sim6_scene):
    trials = make_trials(24)
    obs = real(trials, noise=0.0003)
    base = identify(sim6_scene, toy, specs(), trials, obs, seed=1, tolerance=TOL)
    bad = list(obs)
    for i in base.heldout_index:
        bad[i] += 5.0
    r = identify(sim6_scene, toy, specs(), trials, bad, seed=1, tolerance=TOL)
    assert r.fitted == base.fitted and r.fit_rms == base.fit_rms
    assert r.heldout_rms > 4.0 and not r.within_tolerance  # the held-out check sees the damage; the fit did not


def test_the_fit_trials_never_score_the_fit(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0005)
    fit_set = {json.dumps(t, sort_keys=True) for t in r.fit_trials}
    held_set = {json.dumps(t, sort_keys=True) for t in r.heldout_trials}
    assert not fit_set & held_set
    assert len(r.fit_trials) + len(r.heldout_trials) == 24
    assert r.heldout_rms == sysid._rms(r.heldout_residuals) != r.fit_rms


def test_a_trial_listed_twice_is_refused_so_a_copy_cannot_leak(sim6_scene):
    trials = make_trials(24)
    trials[5] = dict(trials[0])
    with pytest.raises(SysIdError, match="identical"):
        identify(sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL)


def test_a_result_with_a_trial_in_both_sets_is_refused(sim6_scene):
    r, *_ = fit(sim6_scene)
    d = json.loads(r.to_json())
    d["heldout_trials"][0] = d["fit_trials"][0]
    with pytest.raises(SysIdError, match="both"):
        SysIdResult.from_json(json.dumps(d))


def test_the_split_follows_the_seed(sim6_scene):
    a, *_ = fit(sim6_scene, seed=1)
    b, *_ = fit(sim6_scene, seed=1)
    c, *_ = fit(sim6_scene, seed=2)
    assert a.heldout_index == b.heldout_index and a.run_id == b.run_id
    assert a.heldout_index != c.heldout_index and a.run_id != c.run_id


def test_a_held_out_set_under_the_contact_minimum_is_refused(sim6_scene):
    trials = make_trials(24)
    with pytest.raises(SysIdError, match="held-out"):
        identify(
            sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL, holdout=gates.MIN_CONTACT_SAMPLES - 1
        )
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials[:6], real(trials[:6]), seed=1, tolerance=TOL)


# ----------------------------------------------------------------------------------- honest about a poor fit


def test_a_bad_fit_fails_the_contact_gate(sim6_scene):
    r, *_ = fit(sim6_scene, real_sim=toy_extra, tolerance=0.001)  # the model cannot explain the real thing
    assert r.usable and not r.within_tolerance
    with pytest.raises(SysIdRefused, match="over the tolerance"):
        sysid.apply(sim6_scene, r)  # a poor fit is never written into the scene
    g = sysid.contact_check(r, sim6_scene)  # but the gate says so, with numbers
    assert g.gate == "contact" and not g.passed and g.value == pytest.approx(r.heldout_rms)


def test_a_good_fit_passes_the_contact_gate_on_its_held_out_trials(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0002)
    new = sysid.apply(sim6_scene, r)
    g = sysid.contact_check(r, sim6_scene, new)
    assert g.passed and g.n == len(r.heldout_trials) and g.value == pytest.approx(r.heldout_rms)
    assert g.scene_digest == new.digest() == sysid.contact_check(r, sim6_scene).scene_digest


def test_an_unidentifiable_parameter_is_reported_and_blocks_the_gate(sim6_scene):
    r, *_ = fit(
        sim6_scene, sim=toy_blind_to_roll, real_sim=toy_blind_to_roll
    )  # nothing in the trials moves rolling friction
    assert r.statuses[f"{ROLL}[2]"] == "unidentifiable" and r.statuses[MASS] == "ok"
    assert not r.usable and any("unidentifiable" in b for b in r.blockers)
    with pytest.raises(SysIdRefused):
        sysid.apply(sim6_scene, r)
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene)


def test_a_fit_that_hits_a_bound_is_reported_and_blocks_the_gate(sim6_scene):
    r, *_ = fit(sim6_scene, params=specs(mass_bounds=(0.005, 0.03)))  # the hidden mass 0.034 is out of reach
    assert r.statuses[MASS] == "at_bound" and r.fitted[0] == pytest.approx(0.03)
    assert not r.usable
    with pytest.raises(SysIdRefused, match="at_bound"):
        sysid.apply(sim6_scene, r)


def test_a_fit_that_did_not_converge_is_reported_and_blocks_the_gate(sim6_scene):
    r, *_ = fit(sim6_scene, max_evals=1)
    assert not r.converged and not r.usable
    assert any("did not converge" in b for b in r.blockers)
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene)


# --------------------------------------------------------------------------------------- writing the scene


def test_apply_writes_identified_values_with_a_source_naming_the_run(sim6_scene):
    r, *_ = fit(sim6_scene)
    new = sysid.apply(sim6_scene, r)
    assert new.values[MASS].source.tag == "identified" and new.values[MASS].source.ref == f"sysid:{r.run_id}"
    assert new.get(MASS) == pytest.approx(r.fitted[0])
    # the fitted element has its own source; the vector is only as strong as its weakest element (the unfitted two)
    assert (
        new.values[ROLL].element_source(2).tag == "identified"
        and new.values[ROLL].element_source(2).ref == f"sysid:{r.run_id}"
    )
    assert new.values[ROLL].element_source(0) == sim6_scene.values[ROLL].source
    assert new.values[ROLL].source == sim6_scene.values[ROLL].source and new.values[ROLL].source.rank == 1
    friction = new.get(ROLL)
    assert friction[0] == sim6_scene.get(ROLL)[0] and friction[1] == sim6_scene.get(ROLL)[1]  # other elements stay
    assert friction[2] == pytest.approx(r.fitted[1])
    untouched = set(sim6_scene.values) - {MASS, ROLL}
    assert all(new.values[k] == sim6_scene.values[k] for k in untouched)
    assert new.min_rank("physics") == 1  # only what was fitted rose; the rest of physics is still a default


def test_apply_refuses_another_scene(sim6_scene):
    r, *_ = fit(sim6_scene)
    other = sim6_scene.with_value("physics.ball.mass_kg", 0.05, "measured", "scale-1")
    with pytest.raises(SysIdRefused, match="another scene"):
        sysid.apply(other, r)


def test_contact_check_refuses_a_scene_that_is_not_what_the_fit_makes(sim6_scene):
    r, *_ = fit(sim6_scene)
    new = sysid.apply(sim6_scene, r)
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene, sim6_scene)  # the uncalibrated scene
    wrong = new.with_value(MASS, 0.05, "identified", f"sysid:{r.run_id}")
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene, wrong)
    forged = new.with_value(MASS, r.fitted[0], "measured", "ruler")
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene, forged)
    with pytest.raises(SysIdRefused, match="another scene"):
        sysid.contact_check(r, new)  # the base must be the scene the fit started from


def test_a_scene_changed_after_apply_cannot_ride_the_old_predictions(sim6_scene):
    r, *_ = fit(sim6_scene)
    new = sysid.apply(sim6_scene, r)
    moved = new.with_value(
        "physics.gravity_mps2", (0.0, 0.0, -1.0), "default", "edited"
    )  # the real rms would be far off
    with pytest.raises(SysIdRefused, match="not the one"):
        sysid.contact_check(r, sim6_scene, moved)


# ----------------------------------------------------------------------------------- saved results are re-checked


def test_a_result_round_trips_and_stores_no_pass_flag(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0002)
    back = SysIdResult.from_json(r.to_json())
    assert back == r and back.heldout_rms == r.heldout_rms and back.usable == r.usable
    stored = json.loads(r.to_json())
    assert not {"usable", "passed", "heldout_rms", "fit_rms", "converged", "statuses", "blockers"} & set(stored)


def test_a_result_with_a_changed_trial_or_run_id_is_refused(sim6_scene):
    r, *_ = fit(sim6_scene)
    d = json.loads(r.to_json())
    d["fit_trials"][0]["a"] += 0.001
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))
    d = json.loads(r.to_json())
    d["run_id"] = "sysid-000000000000"
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d.update(fitted=[0.5, d["fitted"][1]]),  # outside its bounds
        lambda d: d.update(heldout_predicted=d["heldout_predicted"][:-1]),
        lambda d: d.update(extra=1),
        lambda d: d.update(tolerance=1.0),
        lambda d: d.update(optimizer_status="1"),
        lambda d: d.update(seed=True),
        lambda d: d.update(heldout_observed=[None] * len(d["heldout_observed"])),
        lambda d: d.update(std_err=[-1.0, 0.0]),
        lambda d: d.pop("scene_digest"),
    ],
)
def test_a_tampered_result_file_is_refused(sim6_scene, edit):
    r, *_ = fit(sim6_scene)
    d = json.loads(r.to_json())
    edit(d)
    with pytest.raises(SysIdError):
        SysIdResult.from_json(json.dumps(d))


def test_a_nan_in_a_result_file_is_refused(sim6_scene):
    r, *_ = fit(sim6_scene)
    text = r.to_json().replace(str(r.heldout_observed[0]), "NaN", 1)
    with pytest.raises(SysIdError, match="NaN"):
        SysIdResult.from_json(text)


def test_verify_catches_stored_predictions_the_simulator_does_not_give(sim6_scene):
    r, *_ = fit(sim6_scene)
    r.verify(sim6_scene, toy)
    d = json.loads(r.to_json())
    d["heldout_predicted"][0] += 0.001
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))  # a plain edit no longer matches its run id (T3)
    forged = resigned(d)  # run id made again: self-consistent, so only the simulator can tell
    with pytest.raises(SysIdError, match="not what the simulator gives"):
        forged.verify(sim6_scene, toy)


# --------------------------------------------------------------------------------------------- bad inputs


def test_numpy_numbers_are_numbers(sim6_scene):
    trials = [{k: np.float64(v) for k, v in t.items()} for t in make_trials(24)]
    obs = np.array(real(make_trials(24)))
    r = identify(sim6_scene, toy, specs(), trials, list(obs), seed=np.int64(1), tolerance=np.float64(TOL))
    assert r.usable


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), True, np.bool_(True), "0.1", None, 2**60])
def test_a_bad_observed_outcome_is_refused(sim6_scene, bad):
    trials = make_trials(24)
    obs = real(trials)
    obs[3] = bad
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, obs, seed=1, tolerance=TOL)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1"])
def test_a_bad_trial_number_is_refused(sim6_scene, bad):
    trials = make_trials(24)
    trials[2]["a"] = bad
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, real(make_trials(24)), seed=1, tolerance=TOL)


@pytest.mark.parametrize(
    "kw",
    [
        {"tolerance": float("nan")},
        {"tolerance": True},
        {"tolerance": "0.01"},
        {"tolerance": 0.0},
        {"tolerance": 0.06},
        {"seed": True},
        {"seed": -1},
        {"seed": 1.5},
        {"max_seconds": 301},
        {"max_seconds": float("nan")},
        {"noise_floor": 0.0},
        {"max_evals": 0},
        {"holdout": 2.5},
    ],
)
def test_bad_settings_are_refused(sim6_scene, kw):
    trials = make_trials(24)
    args = {"seed": 1, "tolerance": TOL, **kw}
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, real(trials), **args)


def test_observed_and_trials_must_match_and_not_be_empty(sim6_scene):
    trials = make_trials(24)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, real(trials)[:-1], seed=1, tolerance=TOL)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), [], [], seed=1, tolerance=TOL)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, [], trials, real(trials), seed=1, tolerance=TOL)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs() + specs(), trials, real(trials), seed=1, tolerance=TOL)


def test_a_simulator_that_returns_nothing_usable_fails_the_run(sim6_scene):
    trials = make_trials(24)
    for bad in (float("nan"), float("inf"), True, "1", None):
        with pytest.raises(SysIdError, match="finite"):
            identify(sim6_scene, lambda v, t, b=bad: b, specs(), trials, real(trials), seed=1, tolerance=TOL)


@pytest.mark.parametrize("exc", [ValueError, RuntimeError, ZeroDivisionError])
def test_a_simulator_that_fails_fails_the_run(sim6_scene, exc):
    def boom(values, trial):
        raise exc("diverged")

    trials = make_trials(24)
    with pytest.raises(SysIdError, match="simulator failed"):
        identify(sim6_scene, boom, specs(), trials, real(trials), seed=1, tolerance=TOL)


def test_param_specs_are_checked():
    for kw in (
        {"key": "geometry.ball.radius_m"},
        {"key": MASS, "lower": 0.1, "upper": 0.1},
        {"key": MASS, "lower": 0.0, "upper": 0.1},
        {"key": MASS, "lower": float("nan"), "upper": 1},
        {"key": MASS, "lower": True, "upper": 1},
        {"key": MASS, "lower": "0", "upper": 1},
        {"key": MASS, "lower": -1, "upper": 1},
        {"key": ROLL, "lower": 0.0, "upper": 1, "index": -1},
        {"key": ROLL, "lower": 0.0, "upper": 1, "index": True},
    ):
        with pytest.raises(SysIdError):
            ParamSpec(**{"lower": 0.001, "upper": 0.1, **kw})


def test_the_start_value_must_be_strictly_inside_its_bounds(sim6_scene):
    trials = make_trials(24)
    with pytest.raises(SysIdError, match="strictly inside"):
        identify(
            sim6_scene, toy, specs(mass_bounds=(0.02, 0.1)), trials, real(trials), seed=1, tolerance=TOL
        )  # starts at 0.02
    with pytest.raises(SysIdError, match="list"):
        identify(sim6_scene, toy, [ParamSpec(ROLL, 0.001, 0.05)], trials, real(trials), seed=1, tolerance=TOL)
    with pytest.raises(SysIdError, match="no element"):
        identify(sim6_scene, toy, [ParamSpec(ROLL, 0.001, 0.05, index=7)], trials, real(trials), seed=1, tolerance=TOL)
    with pytest.raises(SceneError):
        identify(
            sim6_scene,
            toy,
            [ParamSpec("physics.nope.mass_kg", 0.001, 0.05)],
            trials,
            real(trials),
            seed=1,
            tolerance=TOL,
        )


def test_a_run_over_its_time_cap_fails(sim6_scene):
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]

    trials = make_trials(24)
    with pytest.raises(sysid.SysIdTimeout):
        identify(sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL, max_seconds=30, clock=clock)


def test_the_elapsed_time_is_recorded_and_inside_the_cap(sim6_scene):
    r, *_ = fit(sim6_scene)
    assert 0 <= r.elapsed_s < sysid.MAX_SECONDS and math.isfinite(r.elapsed_s)


def test_noisy_fit_has_a_standard_error_that_is_not_zero(sim6_scene):
    r, *_ = fit(sim6_scene, noise=0.0005)
    assert all(0 < s < math.inf for s in r.std_err)


def test_scene_is_not_mutated(sim6_scene):
    before = sim6_scene.digest()
    r, *_ = fit(sim6_scene)
    sysid.apply(sim6_scene, r)
    assert sim6_scene.digest() == before and isinstance(sim6_scene, Scene)
