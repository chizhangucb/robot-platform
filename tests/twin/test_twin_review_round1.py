"""B08 PR 29 round 1: each reviewer repro is a test."""

import json

import numpy as np
import pytest
from b08_helpers import good_geom, run_all, upgrade
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.twin import fidelity as fid
from rplat.twin import gates
from rplat.twin.gates import GateError, TwinState
from rplat.twin.scene import Scene, base_keys, scene_from_sim6

runner = CliRunner()


def test_base_key_manifest_matches_the_station_scene(sim6_scene):
    assert base_keys("sim6") == frozenset(sim6_scene.values)


def test_level_by_deletion_is_refused(sim6_scene):
    """A scene cut down to three well-tagged values must not reach L2 or allow contact_outcome."""
    tiny = Scene.build(
        "sim6",
        {
            "geometry.ball.radius_m": {"value": 0.02, "source": {"tag": "measured", "ref": "ruler"}},
            "physics.ball.mass_kg": {"value": 0.02, "source": {"tag": "measured", "ref": "scale"}},
            "cameras.front.fovy_deg": {"value": 55.0, "source": {"tag": "calibration", "ref": "cal"}},
        },
    )
    st, d = TwinState(), tiny.digest()
    geo = gates.geometry_gate(tiny, {"geometry.ball.radius_m": 0.02}, 0.001)
    assert not geo.passed and "geometry.table.pos_m" in geo.detail["uncovered"]  # the manifest's geometry is required
    st.record(geo, d)
    a = fid.assess(tiny, st)
    assert a.level is None and "missing" in a.blockers["L1"][0]
    with pytest.raises(fid.VerdictRefused, match="missing"):
        fid.issue_verdict(tiny, st, "contact_outcome", task="t", successes=3, n=5)
    with pytest.raises(fid.VerdictRefused):
        fid.issue_verdict(tiny, st, "pipeline_check", task="t", successes=3, n=5)


def test_deleting_one_value_from_an_l2_scene_drops_it(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    st = TwinState()
    run_all(l2, st, image=False)
    assert fid.assess(l2, st).level == "L2"
    raw = {k: v.model_dump(mode="json") for k, v in l2.values.items() if k != "physics.gravity_mps2"}
    assert fid.assess(Scene.build("sim6", raw), st).level is None  # also stale gates: new digest


def test_geometry_gate_must_cover_every_measured_value(sim6_scene):
    l2 = upgrade(sim6_scene, "L2")
    one = gates.geometry_gate(l2, {"geometry.ball.radius_m": 0.02}, 0.001)
    assert not one.passed and len(one.detail["uncovered"]) == len(l2.section("geometry")) - 1
    assert gates.geometry_gate(l2, good_geom(l2), 0.002).passed
    cut = good_geom(l2)
    cut.pop("geometry.table.pos_m")
    assert not gates.geometry_gate(l2, cut, 0.002).passed


def test_tolerances_have_a_ceiling(sim6_scene):
    with pytest.raises(GateError, match="up to"):
        gates.contact_gate(sim6_scene, [0] * 5, [1000] * 5, 1e9)
    with pytest.raises(GateError, match="up to"):
        gates.geometry_gate(sim6_scene, {"geometry.ball.radius_m": 0.02}, 1.0)
    with pytest.raises(GateError, match="up to"):
        gates.image_gate(sim6_scene, {"overhead": (np.zeros((2, 2), np.uint8),) * 2}, 1.0)


def test_image_gate_refuses_non_finite_pixels_and_scales_by_dtype(sim6_scene):
    good = np.full((4, 4, 3), 0.5)
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(GateError, match="finite"):
        gates.image_gate(sim6_scene, {"overhead": (good, bad)}, 0.05, ["overhead"])
    with pytest.raises(GateError, match="0..1"):
        gates.image_gate(sim6_scene, {"overhead": (good, good * 300)}, 0.05, ["overhead"])
    z, o, t = (np.full((4, 4, 3), x, np.uint8) for x in (0, 1, 2))
    r01 = gates.image_gate(sim6_scene, {"v": (z, o)}, 0.05, ["v"])
    r12 = gates.image_gate(sim6_scene, {"v": (o, t)}, 0.05, ["v"])
    assert r01.value == pytest.approx(r12.value) == pytest.approx(1 / 255)  # not scaled by the pixels' own max
    with pytest.raises(GateError, match="dtype"):
        gates.image_gate(sim6_scene, {"v": (z, o.astype(float))}, 0.05, ["v"])


def test_image_gate_requires_the_scenes_cameras_when_views_are_not_named(sim6_scene):
    img = np.zeros((4, 4, 3), np.uint8)
    r = gates.image_gate(sim6_scene, {"overhead": (img, img)}, 0.05)
    assert not r.passed and set(r.detail["missing"]) == {"front", "wrist"}


def test_a_gate_result_cannot_be_recorded_against_another_scene(sim6_scene):
    other = sim6_scene.with_value("geometry.ball.radius_m", 0.5, "asset", "x")
    r = gates.geometry_gate(sim6_scene, good_geom(sim6_scene), 0.002)
    with pytest.raises(GateError, match="computed on scene"):
        TwinState().record(r, other.digest())


# ------------------------------------------------------------ cli


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def run(*args):
    return runner.invoke(build_app(), list(args))


def test_a_workspace_does_not_see_another_workspaces_twin(home):
    w1, w2 = "ws_000000000000000a", "ws_000000000000000b"
    assert run("twin", "build", "sim6", "--workspace", w1).exit_code == 0
    r = run("twin", "status", "sim6", "--workspace", w2)
    assert r.exit_code == 1 and "no twin" in r.output
    assert run("twin", "status", "sim6", "--workspace", w1).exit_code == 0
    assert run("twin", "build", "sim6", "--workspace", w2).exit_code == 0  # its own, no clash


def test_the_twin_record_stores_the_computed_level(home):
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.schema import Twin

    run("twin", "build", "sim6")
    meta = Platform(Config.load()).meta
    assert [t.fidelity_level for t in meta.find(Twin)] == ["L1"]


def test_an_incomplete_scene_gets_no_level_and_no_record(home):
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.schema import Twin

    # build in a workspace, then hand-cut its scene file
    run("twin", "build", "sim6")
    scene_file = next((Config.load().home / "work" / "twins").rglob("scene.yaml"))
    cut = scene_from_sim6()
    raw = {k: v.model_dump(mode="json") for k, v in cut.values.items() if not k.startswith("cameras.")}
    scene_file.write_text(Scene.build("sim6", raw).to_yaml())
    r = json.loads(run("--json", "twin", "status", "sim6").output)
    assert r["level"] is None and "missing" in r["to_reach_next"]["L1"][0]
    assert [t.fidelity_level for t in Platform(Config.load()).meta.find(Twin)] == [
        "L1"
    ]  # not overwritten with a made-up level
    assert r["record_level"] == "L1"  # the stale record is shown, not hidden


def test_decide_runs_the_too_good_check(home):
    run("twin", "build", "sim6")
    ok = run(
        "twin",
        "decide",
        "sim6",
        "scripted_baseline_smoke",
        "--task",
        "t",
        "--successes",
        "6",
        "--n",
        "10",
        "--reference-rate",
        "0.55",
    )
    assert ok.exit_code == 0 and "valid for scripted_baseline_smoke" in ok.output
    for extra in (["--hard"], ["--reference-rate", "0.5"], []):
        bad = run(
            "twin", "decide", "sim6", "scripted_baseline_smoke", "--task", "t", "--successes", "20", "--n", "20", *extra
        )
        assert bad.exit_code == 1 and "too good to be true" in bad.output, extra
    assert run("twin", "decide", "sim6", "scripted_baseline_smoke", "--successes", "6").exit_code == 2
