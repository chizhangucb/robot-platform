"""B11 unit: alignment recovers a known transform, and refuses what cannot fix one."""
import math

import numpy as np
import pytest
from b11_helpers import random_similarity, rz

from rplat.twin.align import (AlignError, Alignment, Similarity, align_to_cameras, rotation_angle_deg,
                              umeyama)


def _cams(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return {f"c{i}": (rng.uniform(-1, 1, 3), rz(rng.uniform(0, 360))) for i in range(n)}


@pytest.mark.parametrize("seed", range(5))
def test_umeyama_recovers_a_known_similarity(seed):
    truth = random_similarity(seed)
    src = np.random.default_rng(100 + seed).uniform(-1, 1, (6, 3))
    got = umeyama(src, truth.points(src))
    assert abs(got.scale - truth.scale) < 1e-9
    assert rotation_angle_deg(got.rotation, truth.rotation) < 1e-6
    assert np.allclose(got.translation, truth.translation, atol=1e-9)


def test_alignment_recovers_the_inverse_of_the_solver_frame():
    station = _cams()
    gauge = random_similarity(7)  # what a pose solver would choose
    solver = {k: (gauge.points(c), gauge.rotate(r)) for k, (c, r) in station.items()}
    a = align_to_cameras(solver, station)
    assert a.passed and a.max_position_error_m < 1e-9 and a.max_rotation_error_deg < 1e-6
    back = gauge.then(a.transform)
    assert abs(back.scale - 1) < 1e-9 and rotation_angle_deg(back.rotation, np.eye(3)) < 1e-6
    assert np.allclose(back.translation, 0, atol=1e-9)


def test_one_drifted_calibrated_camera_fails_the_alignment():
    station = _cams()
    gauge = random_similarity(3)
    solver = {k: (gauge.points(c), gauge.rotate(r)) for k, (c, r) in station.items()}
    drifted = dict(station)
    drifted["c1"] = (station["c1"][0] + [0.03, 0, 0], station["c1"][1])
    a = align_to_cameras(solver, drifted)
    assert not a.passed and a.max_position_error_m > 0.005


def test_a_turned_camera_fails_on_rotation_even_with_its_centre_right():
    station = _cams()
    gauge = random_similarity(4)
    solver = {k: (gauge.points(c), gauge.rotate(r)) for k, (c, r) in station.items()}
    station["c2"] = (station["c2"][0], station["c2"][1] @ rz(3.0))
    a = align_to_cameras(solver, station)
    assert not a.passed and a.max_rotation_error_deg > 1.0 and a.max_position_error_m < 1e-9


def test_too_few_or_collinear_anchors_are_refused():
    s = Similarity.identity()
    two = dict(list(_cams().items())[:2])
    with pytest.raises(AlignError, match="at least 3"):
        align_to_cameras({k: v for k, v in two.items()}, two)
    line = {f"c{i}": (np.array([i * 0.1, 0.0, 0.0]), np.eye(3)) for i in range(4)}
    with pytest.raises(AlignError, match="one line"):
        align_to_cameras({k: (s.points(c), r) for k, (c, r) in line.items()}, line)


def test_an_anchor_the_solver_did_not_pose_is_refused_by_name():
    station = _cams()
    solver = dict(station)
    del solver["c3"]
    with pytest.raises(AlignError, match="c3"):
        align_to_cameras(solver, station)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_poses_are_refused(bad):
    station = _cams()
    solver = dict(station)
    solver["c0"] = (np.array([bad, 0, 0]), np.eye(3))
    with pytest.raises(AlignError, match="finite"):
        align_to_cameras(solver, station)


def test_a_reflection_is_not_a_rotation():
    station = _cams()
    solver = dict(station)
    solver["c0"] = (station["c0"][0], np.diag([1.0, 1.0, -1.0]))
    with pytest.raises(AlignError, match="not a rotation"):
        align_to_cameras(solver, station)


@pytest.mark.parametrize("tol", [0, -1, float("nan"), 0.5, True, "0.001"])
def test_a_tolerance_cannot_be_widened_or_faked(tol):
    station = _cams()
    with pytest.raises(AlignError):
        align_to_cameras(station, station, tolerance_m=tol)


def test_the_record_cannot_claim_a_pass_its_numbers_contradict():
    station = _cams()
    a = align_to_cameras(station, station)
    d = a.to_dict()
    assert Alignment.from_dict(d).to_dict() == d
    d["position_errors_m"] = {**d["position_errors_m"], "c0": 0.5}
    with pytest.raises(AlignError, match="passed"):
        Alignment.from_dict(d)
    d = a.to_dict()
    d["max_position_error_m"] = 0.0 + 1.0
    with pytest.raises(AlignError, match="worst"):
        Alignment.from_dict(d)


def test_similarity_algebra():
    a, b = random_similarity(1), random_similarity(2)
    x = np.random.default_rng(0).uniform(-1, 1, (5, 3))
    assert np.allclose(a.then(b).points(x), b.points(a.points(x)))
    assert np.allclose(a.inverse().points(a.points(x)), x)
    with pytest.raises(AlignError):
        Similarity(0.0, np.eye(3), np.zeros(3))
    with pytest.raises(AlignError):
        Similarity(math.nan, np.eye(3), np.zeros(3))
