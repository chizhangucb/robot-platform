"""B08 PR 29 round 5: each reviewer repro is a test, then the rest of its class.

A rebuilt verdict re-runs the issuing checks; byte order is not bit depth; integers beyond 2**53 are refused.
"""
from dataclasses import asdict

import numpy as np
import pytest
from b08_helpers import good_geom, upgrade

from rplat.twin import _num
from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateError, TwinState
from rplat.twin.scene import SceneError

CAMS = ("front", "overhead", "wrist")


# ------------------------------------------------------------ 1. rebuilding a verdict


def test_repro1_a_rebuilt_perfect_result_is_still_too_good(sim6_scene):
    with pytest.raises(fid.TooGoodToBeTrue):
        fid.issue_verdict(sim6_scene, TwinState(), "pipeline_check", task="unknown hardness", successes=2, n=2)
    saved = asdict(fid.issue_verdict(sim6_scene, TwinState(), "pipeline_check", task="unknown hardness",
                                     successes=1, n=2))
    saved["successes"] = 2
    with pytest.raises(fid.TooGoodToBeTrue, match="perfect_hardness_unknown"):
        fid.SimVerdict(**saved)


@pytest.mark.parametrize("edit,error", [
    ({"successes": 2}, fid.TooGoodToBeTrue),                          # perfect, hardness unknown
    ({"successes": 2, "hard": True}, fid.TooGoodToBeTrue),
    ({"reference_rate": 0.1}, fid.TooGoodToBeTrue),                   # 1/2 far above 0.1
    ({"reference_rate": float("nan")}, fid.VerdictRefused),
    ({"hard": "no"}, fid.VerdictRefused),
    ({"flags": ("far_above_reference",)}, fid.VerdictRefused),       # flags the numbers do not give
    ({"scope": "valid for everything"}, fid.VerdictRefused),
    ({"successes": 0}, fid.VerdictRefused),                           # scope still says 1/2
])
def test_a_rebuild_re_runs_the_issuing_checks(sim6_scene, edit, error):
    saved = asdict(fid.issue_verdict(sim6_scene, TwinState(), "pipeline_check", task="t", successes=1, n=2,
                                     reference_rate=0.5))
    with pytest.raises(error):
        fid.SimVerdict(**{**saved, **edit})


def test_a_saved_verdict_round_trips_and_its_derived_fields_are_checked(sim6_scene):
    v = fid.issue_verdict(sim6_scene, TwinState(), "pipeline_check", task="t", successes=1, n=2, hard=True)
    d = v.to_dict()
    assert fid.SimVerdict.from_dict(d) == v and d["hard"] is True
    for k, bad in (("rate", 1.0), ("accepted", False)):
        with pytest.raises(fid.VerdictRefused, match="do not match"):
            fid.SimVerdict.from_dict({**d, k: bad})
    with pytest.raises(fid.VerdictRefused, match="not a saved verdict"):
        fid.SimVerdict.from_dict({**d, "override": True})


def test_issuing_and_building_give_the_same_verdict(sim6_scene):
    v = fid.issue_verdict(sim6_scene, TwinState(), "pipeline_check", task="t", successes=1, n=2, reference_rate=0.5)
    built = fid.SimVerdict(v.decision, v.required_level, None, "sim6", "L1", v.scene_digest, (), "t", 1, 2,
                           reference_rate=0.5)
    assert built == v and "1/2 trials" in v.scope


# ------------------------------------------------------------ 2. byte order


@pytest.mark.parametrize("dtype", [">u2", "<u2", ">f4", ">f8", "|u1"])
def test_repro2_byte_order_is_not_bit_depth(sim6_scene, dtype):
    a = np.arange(12).reshape(3, 4).astype(dtype)
    if a.dtype.kind == "f":
        a = (a / 11).astype(dtype)
    assert gates.image_gate(sim6_scene, {c: (a, a) for c in CAMS}, 0.05).passed


def test_big_and_little_endian_pairs_compare_by_value(sim6_scene):
    big, little = np.full((3, 4), 1000, ">u2"), np.full((3, 4), 1000, "<u2")
    assert gates.image_gate(sim6_scene, {c: (big, little) for c in CAMS}, 0.05).passed
    far = np.full((3, 4), 60000, ">u2")
    r = gates.image_gate(sim6_scene, {c: (far, little) for c in CAMS}, 0.05)
    assert not r.passed and r.value == pytest.approx(59000 / 65535)


@pytest.mark.parametrize("dtype", [">i2", ">u4", "?", "O"])
def test_other_kinds_are_still_refused_in_any_byte_order(sim6_scene, dtype):
    a = np.zeros((3, 4), dtype)
    with pytest.raises(GateError):
        gates.image_gate(sim6_scene, {c: (a, a) for c in CAMS}, 0.05)


# ------------------------------------------------------------ 3. integers beyond 2**53


def test_repro3_distinct_huge_integer_outcomes_are_refused(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    st = TwinState()
    st.record(gates.geometry_gate(l2, good_geom(l2, off=0), 0.001), l2.digest())
    predicted = np.full(5, 2 ** 53, dtype=np.int64)
    assert float(predicted[0]) == float(predicted[0] + 1)  # why: the residual of 1 vanishes as floats
    with pytest.raises(GateError, match="2\\*\\*53"):
        gates.contact_gate(l2, predicted, predicted + 1, 0.01)


@pytest.mark.parametrize("big", [2 ** 53 + 1, -(2 ** 53) - 1, np.int64(2 ** 53 + 1), np.uint64(2 ** 64 - 1)])
def test_the_shared_check_refuses_integers_beyond_2_53(big):
    assert not _num.is_number(big) and not _num.is_whole(big) and _num.finite(big) is None


@pytest.mark.parametrize("ok", [2 ** 53, -(2 ** 53), np.int64(2 ** 53), 0, np.uint8(255)])
def test_integers_up_to_2_53_are_numbers(ok):
    assert _num.is_number(ok) and _num.is_whole(ok) and _num.finite(ok) == float(int(ok))


def test_huge_integers_are_refused_wherever_numbers_enter(sim6_scene):
    big = 2 ** 53 + 1
    with pytest.raises(GateError):
        gates.contact_gate(sim6_scene, [big] * 5, [big - 2] * 5, 0.01)
    with pytest.raises(GateError):
        gates.contact_gate(sim6_scene, np.array([big] * 5, np.uint64), np.zeros(5), 0.01)
    with pytest.raises(SceneError):
        sim6_scene.with_value("geometry.table.pos_m", [big, 0, 0], "measured", "x")
    with pytest.raises(GateError):
        gates.geometry_gate(sim6_scene, {**good_geom(sim6_scene, off=0), "geometry.table.pos_m": [big, 0, 0]}, 0.001)
    with pytest.raises(fid.VerdictRefused):
        fid.too_good_flags(1, big)
    assert gates.contact_gate(sim6_scene, np.zeros(5, np.int64), np.zeros(5), 0.01).passed
