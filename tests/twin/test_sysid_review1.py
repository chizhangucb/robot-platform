"""B09 review round 1: the fit is honest, and the P2 and P3 holes are closed."""

import json

import numpy as np
import pytest
from sysid_helpers import MASS, ROLL, make_trials, real, resigned, specs, toy

from rplat.twin import sysid
from rplat.twin.sysid import SysIdError, SysIdRefused, SysIdResult, identify

TOL = 0.01


def fit(scene, sim=toy, real_sim=toy, n=24, **kw):
    trials = make_trials(n)
    kw.setdefault("seed", 1)
    kw.setdefault("tolerance", TOL)
    return identify(scene, sim, kw.pop("params", None) or specs(), trials, real(trials, real_sim), **kw), trials


# ---------------------------------------------------------------------------------- P1: a rough outcome


def jittery(values, trial):
    """The outcome plus a deterministic ripple that is rough at small scales (like MuJoCo's contact) and flat at large."""
    m, r = values[MASS], values[ROLL][2]
    return toy(values, trial) + 2e-4 * np.sin(4000.0 * m + 9000.0 * r + 3.0 * trial["a"])


def test_a_rough_outcome_does_not_fool_the_fit(sim6_scene):
    """With a tiny finite-difference step this ripple swamps the Jacobian; at the step used the fit finds the truth, and
    anything it cannot pin down is reported, never called ok."""
    for seed in range(6):
        trials = make_trials(24, seed)
        r = identify(
            sim6_scene,
            jittery,
            specs(),
            trials,
            real(trials, jittery, noise=0.0002, seed=seed),
            seed=1,
            tolerance=TOL,
            noise_floor=0.0002,
        )
        v = r.values()
        near = abs(v[MASS] / 0.034 - 1) <= 0.05 and abs(v[f"{ROLL}[2]"] / 0.02 - 1) <= 0.05
        assert near or not r.usable, f"seed {seed}: usable but off: {v}"
        assert near or r.blockers


def test_error_bars_are_floored_by_the_scatter_across_restarts(sim6_scene):
    """Equal-cost fits that disagree widen the error bar: a landscape with a flat valley cannot report a tight bar."""

    def valley(values, trial):  # only the product of mass and rolling friction matters, so the trials fix one curve
        return trial["a"] * values[MASS] * values[ROLL][2] * 100.0

    trials = make_trials(24)
    r = identify(
        sim6_scene,
        valley,
        specs(),
        trials,
        [valley({MASS: 0.034, ROLL: (1, 1, 0.02)}, t) for t in trials],
        seed=1,
        tolerance=TOL,
    )
    assert not r.usable and any(s in ("collinear", "unidentifiable", "at_bound") for s in r.statuses.values())


def test_restarts_are_part_of_the_run_and_deterministic(sim6_scene):
    a, _ = fit(sim6_scene, restarts=2)
    b, _ = fit(sim6_scene, restarts=2)
    c, _ = fit(sim6_scene, restarts=0)
    assert (a.fitted, a.run_id, a.heldout_index) == (b.fitted, b.run_id, b.heldout_index)
    assert a.restarts == 2 and a.run_id != c.run_id


def test_a_fit_that_leaves_something_cheaper_nearby_is_not_converged(sim6_scene):
    """A start the optimizer stops short of (max_evals=1) with a cheaper point one small step away: status 0."""
    r, _ = fit(sim6_scene, max_evals=1, restarts=0)
    assert not r.converged and r.optimizer_status == 0


# ---------------------------------------------------------------------------------- P2.1: the cap after every call


def test_a_run_that_overruns_in_its_last_held_out_call_is_not_returned(sim6_scene):
    trials = make_trials(24)
    obs = real(trials)
    count = [0]
    identify(
        sim6_scene,
        lambda v, t: (count.__setitem__(0, count[0] + 1), toy(v, t))[1],
        specs(),
        trials,
        obs,
        seed=1,
        tolerance=TOL,
    )
    total = count[0]
    now, calls = [0.0], [0]

    def sim(values, trial):
        calls[0] += 1
        if calls[0] == total:
            now[0] += 1000.0  # the very last held-out call takes forever
        return toy(values, trial)

    with pytest.raises(sysid.SysIdTimeout):
        identify(sim6_scene, sim, specs(), trials, obs, seed=1, tolerance=TOL, max_seconds=300, clock=lambda: now[0])


def test_a_result_that_took_over_the_cap_is_not_usable(sim6_scene):
    r, _ = fit(sim6_scene)
    d = json.loads(r.to_json())
    d["elapsed_s"] = sysid.MAX_SECONDS + 1
    slow = SysIdResult.from_json(json.dumps(d))
    assert not slow.usable and any("cap" in b for b in slow.blockers)
    with pytest.raises(SysIdRefused):
        sysid.apply(sim6_scene, slow)


# ---------------------------------------------------------------------------------- P2.2: collinear parameters


def test_near_collinear_parameters_are_reported_and_blocked(sim6_scene):
    def nearly_one_curve(values, trial):  # mass and rolling friction enter almost only as a sum
        return trial["a"] * (values[MASS] * 10 + values[ROLL][2] * 10) + 2e-6 * trial["b"] * values[ROLL][2]

    trials = make_trials(24)
    obs = [nearly_one_curve({MASS: 0.034, ROLL: (1, 1, 0.02)}, t) for t in trials]
    r = identify(sim6_scene, nearly_one_curve, specs(), trials, obs, seed=1, tolerance=TOL, noise_floor=1e-9)
    assert max(r.max_corr) > sysid.MAX_CORRELATION
    assert set(r.statuses.values()) == {"collinear"} and not r.usable
    with pytest.raises(SysIdRefused, match="collinear"):
        sysid.apply(sim6_scene, r)
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene)


def test_well_separated_parameters_pass_the_correlation_threshold(sim6_scene):
    r, _ = fit(sim6_scene)
    assert max(r.max_corr) < sysid.MAX_CORRELATION and r.usable


# ---------------------------------------------------------------------------------- P2.3: -0.0


def test_negative_zero_is_the_same_trial_as_zero(sim6_scene):
    trials = make_trials(24)
    trials[0] = {"a": 0.3, "b": 0.0}
    trials[7] = {"a": 0.3, "b": -0.0}
    with pytest.raises(SysIdError, match="identical"):
        identify(sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL)


def test_a_result_with_zero_and_negative_zero_in_both_sets_is_refused(sim6_scene):
    r, _ = fit(sim6_scene)
    d = json.loads(r.to_json())
    d["heldout_trials"][0] = {k: 0.0 for k in d["fit_trials"][0]}
    d["fit_trials"][0] = {k: -0.0 for k in d["fit_trials"][0]}
    with pytest.raises(SysIdError):
        SysIdResult.from_json(json.dumps(d))


# ---------------------------------------------------------------------------------- P2.4: changed after apply (see test_sysid)


def test_contact_check_without_a_calibrated_scene_judges_the_fit_on_its_base(sim6_scene):
    r, _ = fit(sim6_scene)
    assert sysid.contact_check(r, sim6_scene).passed


# ---------------------------------------------------------------------------------- P2.5: element sources


def test_fitting_one_friction_element_does_not_promote_the_others(sim6_scene):
    r, _ = fit(sim6_scene)
    new = sysid.apply(sim6_scene, r)
    v = new.values[ROLL]
    assert v.element_source(0) == sim6_scene.values[ROLL].element_source(0) and v.element_source(1) == v.element_source(
        0
    )
    assert v.element_source(2).tag == "identified"
    assert v.source.rank == min(v.element_source(i).rank for i in range(3)) == 1
    assert new.min_rank("physics") == 1  # the whole physics section is no stronger than its weakest value


def test_element_sources_survive_yaml_and_the_digest_sees_them(sim6_scene, tmp_path):
    r, _ = fit(sim6_scene)
    new = sysid.apply(sim6_scene, r)
    new.save(tmp_path / "s.yaml")
    from rplat.twin.scene import Scene

    back = Scene.load(tmp_path / "s.yaml")
    assert back == new and back.digest() == new.digest()
    other = sim6_scene.with_value(ROLL, new.get(ROLL), "default", sim6_scene.values[ROLL].source.ref)
    assert other.digest() != new.digest()  # same numbers, different per-element sources


def test_a_scene_without_element_sources_keeps_its_digest(sim6_scene):
    assert "elements" not in sim6_scene.values[ROLL].dump()


# ---------------------------------------------------------------------------------- P3


def test_apply_refuses_a_fit_over_the_tolerance(sim6_scene):
    r, _ = fit(sim6_scene, tolerance=1e-9)
    assert r.usable and not r.within_tolerance
    with pytest.raises(SysIdRefused, match="over the tolerance"):
        sysid.apply(sim6_scene, r)


def test_the_run_id_names_the_settings(sim6_scene):
    base, _ = fit(sim6_scene)
    assert fit(sim6_scene, tolerance=0.02)[0].run_id != base.run_id
    assert fit(sim6_scene, noise_floor=2e-4)[0].run_id != base.run_id
    assert fit(sim6_scene, max_evals=150)[0].run_id != base.run_id
    d = json.loads(base.to_json())
    d["tolerance"] = 0.02
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))
    d = json.loads(base.to_json())
    d["noise_floor"] = 2e-4
    with pytest.raises(SysIdError, match="run id"):
        SysIdResult.from_json(json.dumps(d))


def test_a_hidden_value_beyond_its_bound_is_at_bound_not_unidentifiable(sim6_scene):
    r, _ = fit(sim6_scene, params=specs(mass_bounds=(0.005, 0.03)))
    assert r.statuses[MASS] == "at_bound"
    r2, _ = fit(sim6_scene, params=specs(roll_bounds=(0.001, 0.012)))
    assert r2.statuses[f"{ROLL}[2]"] == "at_bound"


@pytest.mark.parametrize("bad", [None, "abc", 5, {"a": 1}])
def test_trials_and_observed_must_be_lists(sim6_scene, bad):
    trials = make_trials(24)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), bad, real(trials), seed=1, tolerance=TOL)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, bad, seed=1, tolerance=TOL)


def test_params_none_is_refused(sim6_scene):
    trials = make_trials(24)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, None, trials, real(trials), seed=1, tolerance=TOL)


@pytest.mark.parametrize("kw", [{"restarts": -1}, {"restarts": 21}, {"restarts": True}, {"restarts": 1.5}])
def test_bad_restarts_are_refused(sim6_scene, kw):
    trials = make_trials(24)
    with pytest.raises(SysIdError):
        identify(sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL, **kw)


# ---------------------------------------------------------------------------------- round 2: unstable starts


def fragile(limit):
    """A simulator that cannot be run above ``limit`` kg: like MuJoCo blowing up at an extreme value."""

    def sim(values, trial):
        if values[MASS] > limit:
            raise RuntimeError("the simulation went unstable")
        return toy(values, trial)

    return sim


def test_one_unstable_restart_is_recorded_and_skipped_not_fatal(sim6_scene):
    r, _ = fit(sim6_scene, sim=fragile(0.07), restarts=6)
    assert r.usable, r.blockers
    assert 1 < r.starts_ok < 7 and len(r.failures) >= 7 - r.starts_ok
    assert all("unstable" in f for f in r.failures)
    assert f"starts finished: {r.starts_ok} of 7" in r.text()
    assert r.values()[MASS] == pytest.approx(0.034, rel=0.03)


def test_the_error_bars_come_from_the_starts_that_finished(sim6_scene):
    clean, _ = fit(sim6_scene, restarts=6)
    r, _ = fit(sim6_scene, sim=fragile(0.07), restarts=6)
    assert r.fitted[0] == pytest.approx(clean.fitted[0], rel=1e-2)
    assert all(np.isfinite(s) for s in r.std_err)


def test_fewer_than_half_the_starts_finishing_is_not_usable_with_a_reason(sim6_scene):
    r, _ = fit(sim6_scene, sim=fragile(0.036), restarts=6)
    assert r.starts_ok * 2 < 7
    assert not r.usable and any("starts finished" in b or "of 7 starts" in b for b in r.blockers)
    with pytest.raises(SysIdRefused, match="starts"):
        sysid.apply(sim6_scene, r)
    with pytest.raises(SysIdRefused):
        sysid.contact_check(r, sim6_scene)


def test_every_start_failing_is_an_error(sim6_scene):
    with pytest.raises(SysIdError, match="every start failed"):
        fit(sim6_scene, sim=fragile(0.0), restarts=2)


def test_a_timeout_in_a_restart_still_fails_the_run(sim6_scene):
    t = [0.0]

    def clock():
        t[0] += 1.0
        return t[0]

    trials = make_trials(24)
    with pytest.raises(sysid.SysIdTimeout):
        identify(sim6_scene, toy, specs(), trials, real(trials), seed=1, tolerance=TOL, max_seconds=40, clock=clock)


def test_start_counts_survive_the_file_and_are_checked(sim6_scene):
    r, _ = fit(sim6_scene, sim=fragile(0.07), restarts=6)
    assert SysIdResult.from_json(r.to_json()).starts_ok == r.starts_ok
    for edit in (
        lambda d: d.update(starts_ok=0),
        lambda d: d.update(starts_ok=99),
        lambda d: d.update(failures=[]),
        lambda d: d.update(failures="x"),
        lambda d: d.update(starts_ok=True),
        lambda d: d.update(failures=[1]),
    ):
        d = json.loads(r.to_json())
        edit(d)
        with pytest.raises(SysIdError):
            SysIdResult.from_json(json.dumps(d))
    d = json.loads(r.to_json())
    d["starts_ok"] = d["scatter_n"] = 1  # claims fewer finished: still a valid file, and now not usable
    d["failures"] = d["failures"] + ["x"] * 6
    assert not resigned(d).usable
