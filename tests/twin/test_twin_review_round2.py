"""B08 PR 29 round 2: bad numbers fail closed.

The four reviewer repros come first, then the rest of the class: every numeric input is checked where it enters, a
reduction over errors refuses a non-finite one, empty evidence is refused, images keep their bit depth, and a gate
result or verdict cannot hold a pass its own numbers contradict.
"""

import json
import struct
import zlib

import numpy as np
import pytest
from b08_helpers import good_geom, run_all, upgrade
from PIL import Image
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateError, GateResult, TwinState
from rplat.twin.scene import Scene, SceneError

NAN, INF = float("nan"), float("inf")
CAMS = ("overhead", "front", "wrist")
runner = CliRunner()


# ------------------------------------------------------------ the four repros


def test_repro1_a_nan_scene_value_is_refused_and_cannot_reach_l2(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    for bad in ("NaN", "nan", NAN, INF, "0.02"):
        with pytest.raises(SceneError):
            l2.with_value("geometry.ball.radius_m", bad, "measured", "ruler")


def test_repro1_the_worst_error_refuses_a_nan_that_is_not_first():
    assert max(0.0, NAN) == 0.0  # why Python's max is not used: it skips this NaN
    with pytest.raises(GateError, match="not finite for b"):
        gates._worst({"a": 0.0, "b": NAN}, "geometry gate")
    with pytest.raises(GateError, match="nothing was compared"):
        gates._worst({}, "image gate")


def _png(path, arr, colour, depth):
    """A PNG written byte by byte, so 16-bit colour (which Pillow cannot write) can be tested."""
    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[y].astype(">u2" if depth == 16 else "u1").tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, colour, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return str(path)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def cli(*args):
    return runner.invoke(build_app(), list(args))


def _through_contact(tmp_path, scene):
    assert cli("twin", "build", "sim6").exit_code == 0
    for name, ev in (
        ("geometry", {"reference": good_geom(scene, off=0), "tolerance": 0.001}),
        ("contact", {"predicted": [0] * 5, "observed": [0] * 5, "tolerance": 0.01}),
    ):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(ev))
        assert cli("twin", "gate", "sim6", name, "-e", str(p)).exit_code == 0


def _image_cli(tmp_path, sim, real, **extra):
    p = tmp_path / "image.json"
    p.write_text(json.dumps({"tolerance": 0.05, "views": {v: {"sim": sim, "real": real} for v in CAMS}, **extra}))
    return cli("--json", "twin", "gate", "sim6", "image", "-e", str(p))


def test_repro2_the_cli_keeps_16_bit_evidence(home, tmp_path, sim6_scene):
    _through_contact(tmp_path, sim6_scene)
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(np.full((4, 4), 1000, np.uint16)).save(a)
    Image.fromarray(np.full((4, 4), 60000, np.uint16)).save(b)
    r = _image_cli(tmp_path, str(a), str(b))
    assert r.exit_code == 1 and json.loads(r.output)["value"] == pytest.approx(59000 / 65535)
    same = _image_cli(tmp_path, str(a), str(a))
    assert same.exit_code == 0 and json.loads(same.output)["passed"]


def test_repro2_a_16_bit_colour_png_pillow_would_truncate_is_refused(home, tmp_path, sim6_scene):
    _through_contact(tmp_path, sim6_scene)
    a = _png(tmp_path / "a.png", np.full((2, 2, 3), 1000, np.uint16), colour=2, depth=16)
    b = _png(tmp_path / "b.png", np.full((2, 2, 3), 1100, np.uint16), colour=2, depth=16)
    r = _image_cli(tmp_path, a, b)
    assert r.exit_code == 1 and "16-bit but reads as uint8" in r.output


def test_a_palette_png_is_compared_by_colour_not_index(home, tmp_path, sim6_scene):
    _through_contact(tmp_path, sim6_scene)
    idx = np.zeros((4, 4), np.uint8)
    paths = []
    for name, colour in (("black", [0, 0, 0]), ("white", [255, 255, 255])):
        im = Image.fromarray(idx, mode="P")
        im.putpalette(colour * 256)
        im.save(tmp_path / f"{name}.png")
        paths.append(str(tmp_path / f"{name}.png"))
    r = _image_cli(tmp_path, *paths)  # same indices, opposite colours
    assert r.exit_code == 1 and json.loads(r.output)["value"] == pytest.approx(1.0)


def test_image_evidence_must_be_png_and_finite_json(home, tmp_path, sim6_scene):
    _through_contact(tmp_path, sim6_scene)
    jpg = tmp_path / "a.jpg"
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(jpg)
    assert "must be a PNG" in _image_cli(tmp_path, str(jpg), str(jpg)).output
    p = tmp_path / "geometry.json"
    p.write_text('{"reference": {"geometry.ball.radius_m": NaN}, "tolerance": 0.001}')
    r = cli("twin", "gate", "sim6", "geometry", "-e", str(p))
    assert r.exit_code == 1 and "NaN is not evidence" in r.output


@pytest.mark.parametrize("empty", [np.empty((0, 1), np.uint8), np.empty((4, 0, 3), np.uint8), np.empty((0, 0))])
def test_repro3_an_empty_image_is_refused_even_after_a_good_view(sim6_scene, empty):
    z = np.zeros((1, 1), np.uint8)
    with pytest.raises(GateError, match="non-empty"):
        gates.image_gate(sim6_scene, {"overhead": (z, z), "front": (empty, empty), "wrist": (empty, empty)}, 0.05)


@pytest.mark.parametrize("rate", [NAN, INF, -INF, 1.1, -0.1, True])
def test_repro4_a_reference_rate_out_of_0_to_1_is_refused(sim6_scene, rate):
    with pytest.raises(fid.VerdictRefused, match="reference rate"):
        fid.issue_verdict(sim6_scene, TwinState(), "reachability", task="t", successes=10, n=10, reference_rate=rate)
    with pytest.raises(fid.VerdictRefused, match="reference rate"):
        fid.too_good_flags(10, 10, reference_rate=rate)


def test_repro4_decide_refuses_a_nan_reference_rate(home):
    cli("twin", "build", "sim6")
    r = cli(
        "twin",
        "decide",
        "sim6",
        "reachability",
        "--task",
        "t",
        "--successes",
        "10",
        "--n",
        "10",
        "--reference-rate",
        "nan",
    )
    assert r.exit_code == 1 and "reference rate" in r.output
    assert cli("twin", "decide", "sim6", "reachability", "--reference-rate", "0.5").exit_code == 2  # no result to judge


# ------------------------------------------------------------ scene values


@pytest.mark.parametrize(
    "key,value,why",
    [
        ("geometry.ball.radius_m", -0.02, "above 0"),
        ("geometry.ball.radius_m", 0, "above 0"),
        ("physics.timestep_s", 0.0, "above 0"),
        ("physics.ball.mass_kg", -1.0, "above 0"),
        ("physics.ball.friction", [1.0, -0.1, 0.0], "0 or more"),
        ("cameras.front.fovy_deg", 200.0, "between 0 and 180"),
        ("geometry.joint.gripper.range_rad", [1.0, 0.5], "low below high"),
        ("geometry.joint.gripper.range_rad", [0.5], "low below high"),
        ("geometry.table.pos_m", [], "at least one number"),
        ("geometry.table.pos_m", [0.1, NAN, 0.0], "finite"),
        ("geometry.ball.radius_m", 10**400, "finite"),
        ("geometry.ball.radius_m", True, "int or a float"),
        ("physics.gravity_mps2", "down", "int or a float"),
    ],
)
def test_a_scene_value_out_of_range_or_not_a_number_is_refused(sim6_scene, key, value, why):
    with pytest.raises(SceneError, match=why):
        sim6_scene.with_value(key, value, "measured", "x")


def test_visual_values_may_be_text_and_keys_must_be_text():
    Scene.build("sim6", {"visual.splat.digest": {"value": "abc", "source": {"tag": "capture", "ref": "c"}}})
    with pytest.raises(SceneError, match="scene key"):
        Scene.build("sim6", {1: {"value": 1.0, "source": {"tag": "asset", "ref": "x"}}})


# ------------------------------------------------------------ gate evidence


def test_geometry_measurements_are_checked_like_scene_values(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    ref = good_geom(l2, off=0)
    for key, bad in (
        ("geometry.ball.radius_m", "NaN"),
        ("geometry.ball.radius_m", -0.02),
        ("geometry.table.pos_m", [0.1, 0.1]),
        ("geometry.ball.radius_m", None),
    ):
        with pytest.raises(GateError):
            gates.geometry_gate(l2, {**ref, key: bad}, 0.001)
    with pytest.raises(GateError, match="geometry values only"):
        gates.geometry_gate(l2, {**ref, "physics.ball.mass_kg": 0.02}, 0.001)
    with pytest.raises(GateError):
        gates.geometry_gate(l2, [("geometry.ball.radius_m", 0.02)], 0.001)
    as_arrays = {k: np.asarray(v) for k, v in ref.items()}
    assert gates.geometry_gate(l2, as_arrays, 0.001).passed


def test_the_contact_gate_cannot_be_given_a_lower_sample_floor(sim6_scene):
    for low in (1, 0, -3, 4.9, True):
        with pytest.raises(GateError, match="min_samples"):
            gates.contact_gate(sim6_scene, [0.1], [0.1], 0.01, min_samples=low)
    assert not gates.contact_gate(sim6_scene, [0.1] * 6, [0.1] * 6, 0.01, min_samples=10).passed


def test_contact_evidence_is_flat_finite_numbers(sim6_scene):
    for p, o in (
        (["NaN"] * 5, [0.0] * 5),
        ([True] * 5, [True] * 5),
        ([], []),
        ([[1, 2, 3], [4, 5, 6]], [[1, 4], [2, 5], [3, 6]]),
        ([1e200] * 5, [-1e200] * 5),
    ):
        with pytest.raises(GateError):
            gates.contact_gate(sim6_scene, p, o, 0.01)


def test_an_integer_type_wider_than_the_pixels_cannot_shrink_the_error(sim6_scene):
    """0 against 255 held in int64 was scaled by 2**63 and passed."""
    z, w = np.zeros((4, 4, 3), np.int64), np.full((4, 4, 3), 255, np.int64)
    with pytest.raises(GateError, match="uint8, uint16 or float"):
        gates.image_gate(sim6_scene, {c: (z, w) for c in CAMS}, 0.05)
    for dt in (np.int8, np.int16, np.int32, np.uint32, np.uint64, bool):
        a = np.zeros((4, 4), dt)
        with pytest.raises(GateError):
            gates.image_gate(sim6_scene, {c: (a, a) for c in CAMS}, 0.05)


def test_named_views_add_to_the_cameras_and_never_replace_them(sim6_scene):
    """Naming one made-up view used to stand in for all three cameras."""
    img = np.zeros((4, 4, 3), np.uint8)
    r = gates.image_gate(sim6_scene, {"v": (img, img)}, 0.05, ["v"])
    assert not r.passed and set(r.detail["missing"]) == set(CAMS)
    r = gates.image_gate(sim6_scene, {c: (img, img) for c in CAMS}, 0.05, ["side"])
    assert not r.passed and r.detail["missing"] == ["side"]
    with pytest.raises(GateError, match="list of view names"):
        gates.image_gate(sim6_scene, {c: (img, img) for c in CAMS}, 0.05, "overhead")
    with pytest.raises(GateError, match="pair"):
        gates.image_gate(sim6_scene, {c: (img,) for c in CAMS}, 0.05)


def test_the_image_gate_needs_a_required_view():
    # a station with no pinned manifest and a scene with no cameras: nothing says which views to require
    no_cams = Scene.build("bench0", {"geometry.ball.radius_m": {"value": 0.02, "source": {"tag": "asset", "ref": "x"}}})
    img = np.zeros((4, 4), np.uint8)
    with pytest.raises(GateError, match="required view"):
        gates.image_gate(no_cams, {"v": (img, img)}, 0.05, [])


# ------------------------------------------------------------ gate results and the gate record


def test_a_gate_result_cannot_claim_a_pass_its_numbers_contradict(sim6_scene):
    d = sim6_scene.digest()
    ok = dict(
        gate="geometry",
        scene_digest=d,
        passed=True,
        metric="max abs error",
        value=0.0,
        tolerance=0.001,
        n=1,
        detail={"errors": {"geometry.ball.radius_m": 0.0}, "missing": [], "uncovered": []},
    )
    GateResult(**ok)
    contact = dict(
        gate="contact", metric="rms residual", tolerance=0.01, n=3, detail={"min_samples": 5, "enough_samples": True}
    )
    for bad in (
        dict(value=NAN),
        dict(value=INF),
        dict(value=-1.0),
        dict(value=0.5),
        dict(tolerance=1.0),
        dict(tolerance=NAN),
        dict(n=0),
        dict(n=True),
        dict(passed="false"),
        dict(passed=1),
        dict(gate="vibes"),
        dict(scene_digest="abc"),
        dict(metric="m"),
        dict(detail={"errors": {}, "missing": ["geometry.x"], "uncovered": []}),
        contact,
    ):
        with pytest.raises(GateError):
            GateResult(**{**ok, **bad})
    with pytest.raises(GateError, match="only a GateResult"):
        TwinState().record({"gate": "geometry", "passed": True}, d)


def _l2_record(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    st = TwinState()
    run_all(l2, st, image=False)
    return l2, json.loads(st.to_json())


def test_a_gate_record_whose_numbers_do_not_support_its_pass_is_refused(sim6_scene):
    l2, rec = _l2_record(sim6_scene)
    assert fid.assess(l2, TwinState.from_json(json.dumps(rec))).level == "L2"
    edits = [
        ("passed", "false"),
        ("value", 0.5),
        ("tolerance", 5.0),
        ("n", 0),
        ("gate", "contact"),
        ("scene_digest", "0" * 64),
    ]
    for field, value in edits:
        bad = json.loads(json.dumps(rec))
        bad["results"]["geometry"]["result"][field] = value
        with pytest.raises(GateError):
            TwinState.from_json(json.dumps(bad))
    bad = json.loads(json.dumps(rec))
    bad["results"]["geometry"]["result"]["value"] = None
    with pytest.raises(GateError):
        TwinState.from_json(json.dumps(bad))
    text = json.dumps(rec).replace('"value": 0.001', '"value": NaN', 1)
    with pytest.raises(GateError):
        TwinState.from_json(text)
    for broken in ("[]", '{"results": []}', '{"results": {"geometry": {"scene": "x"}}}', "not json"):
        with pytest.raises(GateError):
            TwinState.from_json(broken)
    with pytest.raises(GateError):
        TwinState({"geometry": {"scene": l2.digest(), "result": {"passed": True}}})


def test_a_failed_gate_stored_as_text_does_not_lift_the_level(home, sim6_scene):
    """``"passed": "false"`` is truthy; the record used to read it as a pass."""
    cli("twin", "build", "sim6")
    from rplat.config import Config

    l2, rec = _l2_record(sim6_scene)
    rec["results"]["geometry"]["result"]["passed"] = "false"
    twin_dir = next((Config.load().home / "work" / "twins").rglob("scene.yaml")).parent
    (twin_dir / "scene.yaml").write_text(l2.to_yaml())
    (twin_dir / "gates.json").write_text(json.dumps(rec))
    r = cli("twin", "status", "sim6")
    assert r.exit_code == 1 and "passed must be true or false" in r.output


def test_the_cli_refuses_a_scene_of_another_station(home):
    cli("twin", "build", "sim6")
    from rplat.config import Config

    path = next((Config.load().home / "work" / "twins").rglob("scene.yaml"))
    path.write_text(path.read_text().replace("twin_of: sim6", "twin_of: sim9"))
    r = cli("twin", "status", "sim6")
    assert r.exit_code == 1 and "twin of 'sim9'" in r.output


# ------------------------------------------------------------ verdicts


def test_a_perfect_result_on_a_hard_task_is_flagged_however_few_trials(sim6_scene):
    for n in (1, 2):
        with pytest.raises(fid.TooGoodToBeTrue, match="perfect_on_hard_task"):
            fid.issue_verdict(sim6_scene, TwinState(), "scripted_baseline_smoke", task="t", successes=n, n=n, hard=True)
    assert fid.too_good_flags(1, 2, reference_rate=0.1) == ("far_above_reference",)


@pytest.mark.parametrize("successes,n", [(11, 10), (-1, 10), (0, 0), (1.0, 2), (True, 1), (3, 2.5)])
def test_counts_are_checked_where_they_enter(sim6_scene, successes, n):
    with pytest.raises(fid.VerdictRefused, match="whole numbers"):
        fid.too_good_flags(successes, n, hard=True)
    with pytest.raises(fid.VerdictRefused, match="whole numbers"):
        fid.issue_verdict(sim6_scene, TwinState(), "reachability", task="t", successes=successes, n=n, hard=True)


def test_a_verdict_names_its_task_and_hardness_is_a_bool(sim6_scene):
    for task in ("", "  ", None):
        with pytest.raises(fid.VerdictRefused, match="task"):
            fid.issue_verdict(sim6_scene, TwinState(), "reachability", task=task, successes=1, n=2)
    with pytest.raises(fid.VerdictRefused, match="hard"):
        fid.issue_verdict(sim6_scene, TwinState(), "reachability", task="t", successes=1, n=2, hard="no")


def test_a_sim_verdict_cannot_be_built_above_its_level_or_with_flags(sim6_scene):
    d = sim6_scene.digest()
    base = dict(
        decision="contact_outcome",
        required_level="L2",
        twin_id=None,
        twin_of="sim6",
        twin_level="L2",
        scene_digest=d,
        gates_passed=("geometry", "contact"),
        task="t",
        successes=5,
        n=10,
    )
    assert fid.SimVerdict(**base).accepted
    for bad in (
        dict(twin_level="L1"),
        dict(required_level="L1"),
        dict(twin_level="L9"),
        dict(decision="promotion"),
        dict(successes=11),
        dict(n=0),
        dict(task=""),
    ):
        with pytest.raises(fid.VerdictRefused):
            fid.SimVerdict(**{**base, **bad})
    with pytest.raises(fid.VerdictRefused, match="do not match"):  # 5/10 raises no flag: stored ones are refused
        fid.SimVerdict(**base, flags=("perfect_on_hard_task",))
    with pytest.raises(fid.TooGoodToBeTrue):
        fid.SimVerdict(**{**base, "successes": 10}, hard=True)
