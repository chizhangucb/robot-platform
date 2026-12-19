"""B11 unit and live: with a fake trainer on fake compute the stages chain, the gate rejects a misaligned splat, and
promotion is all or nothing."""

import json
import threading

import numpy as np
import pytest
from b11_helpers import cloud, run, rz, twin
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.twin import splat as sp
from rplat.twin.align import Similarity
from rplat.twin.scene import Scene

STAGES = ["capture", "poses", "input", "job", "train", "alignment", "alignment_vs_truth", "gate", "splat", "promoted"]


@pytest.fixture
def setup(tmp_path):
    p, scene, d, path = twin(tmp_path)
    return p, scene, d, path, cloud(tmp_path, rate=0.5)


def test_the_stages_chain_and_the_scene_names_the_splat(setup, sim_capture):
    p, scene, d, path, fc = setup
    r = run(p, scene, d, path, sim_capture, fc, solver_options={"seed": 2, "noise_m": 0.0005, "noise_deg": 0.05})
    assert r.state == "promoted", r.reason
    assert list(r.stages) == STAGES
    assert r.stages["job"]["state"] == "succeeded" and r.stages["job"]["cost_usd"] > 0
    assert r.stages["alignment"]["passed"] and r.stages["alignment_vs_truth"]["max_point_error_m"] < 0.005
    assert r.stages["gate"]["passed"] and set(r.stages["gate"]["per_view"]) == {"front", "overhead", "wrist"}
    now = Scene.load(path)
    sha = now.values["visual.splat.sha256"].value
    assert (
        now.values["visual.splat.sha256"].source.tag == "capture"
        and r.stages["job"]["run_id"] in now.values["visual.splat.sha256"].source.ref
    )
    world = sp.read_ply(r.splat_dir / "splat.ply", sha)
    assert len(world) == r.stages["splat"]["gaussians"]
    assert sorted(x.name for x in (d / "splats").iterdir()) == [r.stages["job"]["run_id"]], "no staging left"
    ev = json.loads((r.splat_dir / "evidence" / "image_evidence.json").read_text())
    assert set(ev["views"]) == {"front", "overhead", "wrist"} and all(
        (r.splat_dir / "evidence" / f"sim_{c}.png").exists() for c in ev["views"]
    )


@pytest.mark.parametrize(
    "name,extra",
    [
        ("shifted 5 cm", Similarity(1.0, np.eye(3), np.array([0.05, 0.0, 0.0]))),
        (
            "turned 5 deg about the target",
            Similarity(1.0, rz(5.0), np.array([0.15, 0.05, 0.05]) - rz(5.0) @ [0.15, 0.05, 0.05]),
        ),
    ],
)
def test_the_gate_rejects_a_misaligned_splat_and_the_twin_is_unchanged(setup, sim_capture, name, extra):
    p, scene, d, path, fc = setup
    before = path.read_bytes()
    first = run(p, scene, d, path, sim_capture, fc)  # what the solver frame is, from the fitted alignment
    assert first.state == "promoted"
    path.write_bytes(before)
    fitted = Similarity.from_dict(first.stages["alignment"]["transform"])
    r = run(p, scene, d, path, sim_capture, fc, transform_override=fitted.then(extra))
    assert r.state == "rejected" and r.reason.startswith("image: FAIL"), r.reason
    assert not r.stages["gate"]["passed"] and r.stages["gate"]["value"] > 0.05
    assert path.read_bytes() == before, "the scene is as it was"
    assert sorted(x.name for x in (d / "splats").iterdir()) == [first.stages["job"]["run_id"]]


def _tampered(sim_capture, tmp_path, name, edit):
    import shutil

    cap = tmp_path / name
    shutil.copytree(sim_capture, cap)
    m = json.loads((cap / "capture.json").read_text())
    edit(m["anchors"])
    (cap / "capture.json").write_text(json.dumps(m))
    return cap


def _nothing_started(p, d, path, before):
    staged = p.workdir("splat_inputs", "ws_000000000000000a")
    assert not staged.exists() or not any(staged.iterdir()), "nothing staged, so no job was started"
    assert path.read_bytes() == before and not (d / "splats").exists()


def test_a_drifted_station_camera_is_refused_before_any_job(setup, sim_capture, tmp_path):
    p, scene, d, path, fc = setup

    def drift(a):
        a["overhead"]["center"][0] += 0.02  # the calibration says one place, the twin's camera is at another

    cap = _tampered(sim_capture, tmp_path, "drift", drift)
    before = path.read_bytes()
    with pytest.raises(sp.SplatRefused, match=r"not the twin's cameras.*overhead: 20\.00 mm"):
        run(p, scene, d, path, cap, fc)
    _nothing_started(p, d, path, before)


def _turn(a):
    for x in a.values():
        x["center"] = (rz(10.0) @ np.array(x["center"])).tolist()
        x["rotation"] = (rz(10.0) @ np.array(x["rotation"])).tolist()


def _swap(a):
    a["front"], a["overhead"] = a["overhead"], a["front"]


def _every(f):
    def edit(a):
        for x in a.values():
            x["center"] = f(np.array(x["center"])).tolist()

    return edit


@pytest.mark.parametrize(
    "name,edit",
    [
        ("shift 5 cm", _every(lambda c: c + [0.05, 0.0, 0.0])),
        ("scale 1.10x", _every(lambda c: c * 1.10)),
        ("scale 2x", _every(lambda c: c * 2.0)),
        ("turn 10 deg", _turn),
        ("front and overhead swapped", _swap),
    ],
)
def test_a_capture_calibration_that_is_not_the_twins_cameras_is_refused_before_any_job(
    setup, sim_capture, tmp_path, name, edit
):
    """Review R1: a consistent shift, scale or turn of every anchor in capture.json was promoted with an alignment
    error of 1e-16 while the splat was 50 to 1094 mm off, because alignment and the gate trusted the bundle's own
    calibration. The twin's scene is the only station frame: every anchor is checked against it first."""
    p, scene, d, path, fc = setup
    cap = _tampered(sim_capture, tmp_path, name.replace(" ", "_"), edit)
    before = path.read_bytes()
    with pytest.raises(sp.SplatRefused, match="not the twin's cameras") as e:
        run(p, scene, d, path, cap, fc)
    assert e.value.stage == "capture"
    _nothing_started(p, d, path, before)


def test_alignment_and_the_gate_use_the_twins_cameras_not_the_capture_calibration(
    setup, sim_capture, tmp_path, monkeypatch
):
    """Review R1: an anchor calibration inside the tolerance (every anchor 3 mm off, one way) is accepted, but the
    station frame still comes from the scene: the alignment target, the recorded errors and the gate's render poses
    are the twin's cameras, so the splat lands where the truth is."""
    from rplat import slots
    from rplat.twin.align import rotation_angle_deg

    p, scene, d, path, fc = setup
    cap = _tampered(sim_capture, tmp_path, "shift3mm", _every(lambda c: c + [0.003, 0.0, 0.0]))
    arm = slots.create("robot", "sim6")
    arm.connect()
    twin_cams = arm.camera_poses()  # the L1 scene's cameras (test_the_scenes_cameras_are_where_sim6_puts_them_at_home)
    seen = {}
    real_cams = sp._Cameras

    class Spy(real_cams):
        def camera_poses(self):
            seen.update(super().camera_poses())
            return super().camera_poses()

    monkeypatch.setattr(sp, "_Cameras", Spy)
    r = run(p, scene, d, path, cap, fc)
    assert r.state == "promoted", r.reason
    assert r.stages["alignment_vs_truth"]["max_point_error_m"] < 1e-6, "the 3 mm in capture.json did not move it"
    assert r.stages["capture"]["anchors_vs_twin"]["front"]["position_m"] == pytest.approx(0.003)
    a = r.stages["alignment"]
    t = Similarity.from_dict(a["transform"])
    for cam, (c, rot, fovy) in twin_cams.items():
        assert np.allclose(seen[cam][0], c) and np.allclose(seen[cam][1], rot) and seen[cam][2] == fovy
    # the recorded per-anchor error is against the twin's cameras: recompute it from the truth poses
    from rplat.twin.capture import load_capture
    from rplat.twin.poses import solve

    sol = solve(load_capture(cap), "fake", None)
    for cam, (c, rot, _) in twin_cams.items():
        sc, sr = sol.poses[f"anchor_{cam}"]
        assert a["position_errors_m"][cam] == pytest.approx(float(np.linalg.norm(t.points(sc) - c)), abs=1e-9)
        assert a["rotation_errors_deg"][cam] == pytest.approx(rotation_angle_deg(t.rotate(sr), rot), abs=1e-6)
    assert Scene.load(path).values["visual.splat.alignment_error_m"].value == pytest.approx(a["max_position_error_m"])


def test_a_twin_camera_that_moved_rejects_at_alignment_against_the_scene(setup, sim_capture, tmp_path):
    """The scene says the overhead camera is 2 cm off where the frames were taken, and the capture's calibration
    agrees with the scene: the check before the job passes, and alignment against the scene's cameras fails."""
    from rplat.twin.scene import camera_poses

    p, _, d, path, fc = setup
    base = Scene.load(path)
    pos = list(base.get("cameras.overhead.pos_m"))
    pos[0] += 0.02
    moved = base.with_value("cameras.overhead.pos_m", pos, "measured", "test")
    moved.save(path)
    cams = camera_poses(moved)

    def agree(a):
        for cam, x in a.items():
            x["center"], x["rotation"] = cams[cam][0].tolist(), cams[cam][1].tolist()

    cap = _tampered(sim_capture, tmp_path, "moved", agree)
    before = path.read_bytes()
    r = run(p, moved, d, path, cap, fc)
    assert r.state == "rejected" and "alignment: FAIL" in r.reason and "gate" not in r.stages, r.reason
    assert r.stages["alignment"]["max_position_error_m"] > 0.005
    assert path.read_bytes() == before and not (d / "splats").exists()


def test_a_capture_of_another_station_or_a_bad_tolerance_is_refused_before_any_job(setup, sim_capture, tmp_path):
    p, scene, d, path, fc = setup
    with pytest.raises(sp.SplatRefused, match="image tolerance"):
        run(p, scene, d, path, sim_capture, fc, image_tolerance=0.5)
    with pytest.raises(sp.SplatRefused, match="trainer"):
        run(p, scene, d, path, sim_capture, fc, trainer="gsplat")
    other = Scene.build("sim7", {k: v.model_dump(mode="json") for k, v in scene.values.items()})
    with pytest.raises(sp.SplatRefused, match="capture is of"):
        run(p, other, d, path, sim_capture, fc)
    staged = p.workdir("splat_inputs", "ws_000000000000000a")
    assert not staged.exists() or not any(staged.iterdir()), "nothing staged, so no job was started"


def test_a_failed_job_leaves_the_twin_as_it_was(setup, sim_capture):
    p, scene, d, path, fc = setup
    before = path.read_bytes()
    r = run(p, scene, d, path, sim_capture, fc, max_seconds=0.001)
    assert r.state == "failed" and r.stages["job"]["state"] != "succeeded", r.reason
    assert path.read_bytes() == before and not (d / "splats").exists()


def test_a_job_output_that_names_another_input_is_not_used(setup, sim_capture, monkeypatch):
    p, scene, d, path, fc = setup
    real = sp._mirrored

    def swapped(platform, ws, run_id):
        out = real(platform, ws, run_id)
        info = json.loads(out["train.json"])
        info["input_sha256"] = "0" * 64
        return {**out, "train.json": json.dumps(info).encode()}

    monkeypatch.setattr(sp, "_mirrored", swapped)
    r = run(p, scene, d, path, sim_capture, fc)
    assert r.state == "failed" and "does not name this job's input" in r.reason
    assert not (d / "splats").exists()


def test_promotion_refuses_when_the_scene_changed_while_the_splat_ran(setup, sim_capture, monkeypatch):
    """Deterministic interleaving: another writer changes the scene between the pipeline's start and its promote."""
    p, scene, d, path, fc = setup
    real = sp.promote

    def other_writer_first(*a, **k):
        changed = Scene.build(
            scene.twin_of,
            {
                **{kk: v.model_dump(mode="json") for kk, v in scene.values.items()},
                "visual.note": {"value": "relit", "source": {"tag": "default", "ref": "x"}},
            },
        )
        changed.save(path)
        return real(*a, **k)

    monkeypatch.setattr(sp, "promote", other_writer_first)
    r = run(p, scene, d, path, sim_capture, fc)
    assert r.state == "rejected" and "scene changed while the splat ran" in r.reason
    assert Scene.load(path).values["visual.note"].value == "relit", "the other writer's scene stands"
    assert [x.name for x in (d / "splats").iterdir()] == [], "no splat directory, no staging"


def test_two_promotions_of_one_scene_one_wins(tmp_path):
    """Two pipelines started from the same scene race to promote: the lock makes the second see the first's scene."""
    from rplat.twin.scene import scene_from_sim6

    scene = scene_from_sim6()
    d = tmp_path / "twin"
    d.mkdir()
    path = d / "scene.yaml"
    scene.save(path)
    base = scene.digest()
    results = {}
    go = threading.Barrier(2)

    def one(run_id):
        new = sp.scene_with_splat(scene, run_id[-1] * 64, "c" * 64, 0.001, run_id)
        go.wait()
        try:
            sp.promote(d, path, base, new, run_id, {"splat.ply": b"x"})
            results[run_id] = "promoted"
        except sp.SplatError as e:
            results[run_id] = str(e)

    ts = [threading.Thread(target=one, args=(f"job_{c}",)) for c in "ab"]
    [t.start() for t in ts]
    [t.join() for t in ts]
    won = [k for k, v in results.items() if v == "promoted"]
    assert len(won) == 1, results
    lost = next(k for k in results if k not in won)
    assert "scene changed" in results[lost]
    assert sorted(x.name for x in (d / "splats").iterdir()) == won
    assert Scene.load(path).values["visual.splat.sha256"].value == won[0][-1] * 64


def test_a_scene_write_that_fails_removes_the_splat_directory(tmp_path, monkeypatch):
    from rplat.twin.scene import scene_from_sim6

    scene = scene_from_sim6()
    d = tmp_path / "twin"
    d.mkdir()
    path = d / "scene.yaml"
    scene.save(path)
    before = path.read_bytes()

    def disk_full(p, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(sp, "_write_whole", disk_full)
    new = sp.scene_with_splat(scene, "a" * 64, "c" * 64, 0.001, "job_x")
    with pytest.raises(OSError):
        sp.promote(d, path, scene.digest(), new, "job_x", {"splat.ply": b"x", "evidence/a.png": b"y"})
    assert path.read_bytes() == before and list((d / "splats").iterdir()) == []


def _promote_with(tmp_path, monkeypatch, fake_replace, which="replace"):
    """promote one splat with ``os.<which>`` in splat.py swapped for ``fake_replace(real, src, dst, scene_path)``."""
    import hashlib
    import os

    from rplat.twin.scene import scene_from_sim6

    scene = scene_from_sim6()
    d = tmp_path / "twin"
    d.mkdir()
    path = d / "scene.yaml"
    scene.save(path)
    ply = b"a complete splat"
    new = sp.scene_with_splat(scene, hashlib.sha256(ply).hexdigest(), "c" * 64, 0.001, "job_x")
    real = getattr(os, which)
    monkeypatch.setattr(sp.os, which, lambda src, dst: fake_replace(real, src, dst, path))
    with pytest.raises((KeyboardInterrupt, OSError)):
        sp.promote(d, path, scene.digest(), new, "job_x", {"splat.ply": ply})
    monkeypatch.setattr(sp.os, which, real)
    return scene, new, d, path


def test_an_interrupt_after_the_scene_is_replaced_keeps_the_splat_the_scene_names(tmp_path, monkeypatch):
    """Review R2: SIGINT landing after the scene's rename but before the write returned ran the rollback, so the new
    scene named a splat directory that had just been removed. Cleanup now reads the scene on disk."""

    def replace_then_sigint(real, src, dst, scene_path):
        real(src, dst)
        if dst == scene_path:
            raise KeyboardInterrupt

    _, new, d, path = _promote_with(tmp_path, monkeypatch, replace_then_sigint)
    assert Scene.load(path).digest() == new.digest(), "the scene was replaced"
    assert (d / "splats" / "job_x" / "splat.ply").read_bytes() == b"a complete splat", "and its splat is kept"
    assert sorted(x.name for x in (d / "splats").iterdir()) == ["job_x"], "no staging left"


def test_an_interrupt_before_the_scene_is_replaced_removes_the_new_splat(tmp_path, monkeypatch):
    def sigint(real, src, dst, scene_path):
        raise KeyboardInterrupt

    old, _, d, path = _promote_with(tmp_path, monkeypatch, sigint)
    assert Scene.load(path).digest() == old.digest() and list((d / "splats").iterdir()) == []


def test_an_interrupt_right_after_the_splat_dir_is_renamed_removes_it(tmp_path, monkeypatch):
    """The scene was not replaced, so it does not name the splat: no unused directory is left either."""

    def rename_then_sigint(real, src, dst, scene_path):
        real(src, dst)
        raise KeyboardInterrupt

    old, _, d, path = _promote_with(tmp_path, monkeypatch, rename_then_sigint, "rename")
    assert Scene.load(path).digest() == old.digest() and list((d / "splats").iterdir()) == []


def test_a_scene_that_cannot_be_read_after_a_failed_write_keeps_the_splat(tmp_path, monkeypatch):
    """A reference that cannot be resolved means keep: an unused directory is harmless, a scene naming a removed
    splat is not."""

    def garbled(real, src, dst, scene_path):
        scene_path.write_bytes(b"\x00 not yaml: [")
        raise OSError(5, "Input/output error")

    _, _, d, path = _promote_with(tmp_path, monkeypatch, garbled)
    assert (d / "splats" / "job_x" / "splat.ply").exists()


# ---------------------------------------------------------------- the twin's cameras, from the scene


def test_the_scenes_cameras_are_where_sim6_puts_them_at_home(sim6_scene):
    from rplat import slots
    from rplat.twin.scene import camera_poses

    arm = slots.create("robot", "sim6")
    arm.connect()
    want = arm.camera_poses()
    got = camera_poses(sim6_scene)
    assert set(got) == set(want) == {"front", "overhead", "wrist"}
    for cam in want:
        assert np.allclose(got[cam][0], want[cam][0], atol=1e-12) and np.allclose(got[cam][1], want[cam][1], atol=1e-12)
        assert got[cam][2] == want[cam][2]


def test_the_scenes_camera_values_move_its_cameras(sim6_scene):
    from rplat.twin.scene import camera_poses

    base = camera_poses(sim6_scene)
    hand = list(sim6_scene.get("geometry.link.hand.offset_m"))
    hand[2] += 0.01
    moved = camera_poses(
        sim6_scene.with_value("geometry.link.hand.offset_m", hand, "measured", "t")
        .with_value("cameras.front.pos_m", [0.62, 0.04, 0.35], "measured", "t")
        .with_value("cameras.front.fovy_deg", 50.0, "measured", "t")
    )
    assert np.linalg.norm(moved["wrist"][0] - base["wrist"][0]) == pytest.approx(0.01, abs=1e-9)
    assert np.allclose(moved["front"][0], [0.62, 0.04, 0.35]) and moved["front"][2] == 50.0
    assert not np.allclose(moved["front"][1], base["front"][1]), "the front camera still looks at its target"
    assert np.allclose(moved["overhead"][0], base["overhead"][0])


def test_a_scene_that_cannot_place_its_cameras_is_refused(sim6_scene, setup, sim_capture):
    from rplat.twin.scene import SceneError, camera_poses

    vals = {k: v.model_dump(mode="json") for k, v in sim6_scene.values.items()}
    with pytest.raises(SceneError, match="no camera model for station 'sim7'"):
        camera_poses(Scene.build("sim7", vals))
    extra = sim6_scene.with_value("cameras.side.pos_m", [1.0, 0.0, 0.3], "measured", "t")
    with pytest.raises(SceneError, match="cameras.*side.*sim6 does not have"):
        camera_poses(extra)
    gone = Scene.build("sim6", {k: v for k, v in vals.items() if k != "cameras.wrist.pos_m"})
    with pytest.raises(SceneError, match="no cameras.wrist.pos_m"):
        camera_poses(gone)
    p, _, d, path, fc = setup
    with pytest.raises(sp.SplatRefused, match="scene: .*no cameras.wrist.pos_m"):
        run(p, gone, d, path, sim_capture, fc)


# ---------------------------------------------------------------- live, through the CLI


def test_live_capture_and_splat_through_the_cli_then_the_image_gate_records(tmp_path, monkeypatch):
    from b08_helpers import good_geom

    from rplat.schema import new_id

    home = tmp_path / "home"
    home.mkdir()
    (home / "compute.yaml").write_text("targets:\n  gpu:\n    adapter: fake_cloud\n    options: {usd_per_hour: 0.5}\n")
    (home / "improve.yaml").write_text('spend:\n  currency: USD\n  total_cap: "1.00"\n  ask_above: "0.50"\n')
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    cli = CliRunner()

    def go(*args):
        return cli.invoke(build_app(), list(args))

    assert go("twin", "build", "sim6").exit_code == 0
    g = go("twin", "capture", "sim6", "--guide")
    assert g.exit_code == 0 and "anchor_wrist" in g.output
    c = go("--json", "twin", "capture", "sim6", "--out", str(tmp_path / "cap"))
    assert c.exit_code == 0, c.output
    assert json.loads(c.output)["anchors"] == ["front", "overhead", "wrist"]
    s = go(
        "--json",
        "twin",
        "splat",
        "sim6",
        "--capture",
        str(tmp_path / "cap"),
        "--on",
        "gpu",
        "--member",
        new_id("mem"),
        "--solver-noise-mm",
        "0.5",
        "--solver-noise-deg",
        "0.05",
        "--solver-seed",
        "4",
    )
    assert s.exit_code == 0, s.output
    body = json.loads(s.output)
    assert body["state"] == "promoted"
    assert body["stages"]["alignment"]["max_position_error_m"] < 0.005
    ev = body["stages"]["promoted"]["splat_dir"] + "/evidence/image_evidence.json"
    # the image gate records once geometry and contact pass on the scene that names the splat
    scene = Scene.load(home / "work" / "twins" / "ws_000000000000000a" / "sim6" / "scene.yaml")
    (tmp_path / "geo.json").write_text(json.dumps({"reference": good_geom(scene), "tolerance": 0.002}))
    (tmp_path / "con.json").write_text(json.dumps({"predicted": [1] * 6, "observed": [1] * 6, "tolerance": 0.01}))
    for name in ("geometry", "contact"):
        r = go("twin", "gate", "sim6", name, "-e", str(tmp_path / f"{name[:3]}.json"))
        assert r.exit_code == 0, r.output
    r = go("--json", "twin", "gate", "sim6", "image", "-e", ev)
    assert r.exit_code == 0, r.output
    assert "image" in json.loads(go("--json", "twin", "status", "sim6").output)["gates_passed"]


def test_cli_splat_refuses_a_missing_capture_with_exit_2(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    cli = CliRunner()
    assert cli.invoke(build_app(), ["twin", "build", "sim6"]).exit_code == 0
    r = cli.invoke(
        build_app(),
        [
            "twin",
            "splat",
            "sim6",
            "--capture",
            str(tmp_path / "nope"),
            "--on",
            "gpu",
            "--member",
            "mem_0000000000000000",
        ],
    )
    assert r.exit_code == 2 and "refused" in r.output


# ---------------------------------------------------------------- self-check findings


@pytest.mark.parametrize(
    "kw", [{"align_tolerance_m": 0.1}, {"align_tolerance_deg": 30.0}, {"align_tolerance_m": float("nan")}]
)
def test_an_impossible_alignment_tolerance_is_refused_before_any_job(setup, sim_capture, kw):
    """Grok finding 5: it was checked only after the (paid) job ran."""
    p, scene, d, path, fc = setup
    with pytest.raises(sp.SplatRefused, match="tolerance"):
        run(p, scene, d, path, sim_capture, fc, **kw)
    staged = p.workdir("splat_inputs", "ws_000000000000000a")
    assert not staged.exists() or not any(staged.iterdir())


def test_a_scene_writer_cannot_land_between_promotions_check_and_write(tmp_path, monkeypatch):
    """Grok finding 6: another writer (twin measure) saving after promote's digest check was overwritten. Now every
    writer takes the scene lock: hold promote inside its lock, start the other writer, and it waits; when it runs it
    sees the promoted scene and refuses its stale write."""
    from rplat.twin import scene as sc
    from rplat.twin.scene import SceneError, replace_scene, scene_from_sim6

    base = scene_from_sim6()
    d = tmp_path / "twin"
    d.mkdir()
    path = d / "scene.yaml"
    base.save(path)
    inside, release = threading.Event(), threading.Event()
    real_check = sc.check_scene

    def slow_check(*a, **k):
        real_check(*a, **k)
        if threading.current_thread().name == "promote":
            inside.set()
            release.wait(5)

    monkeypatch.setattr(sc, "check_scene", slow_check)
    new = sp.scene_with_splat(base, "a" * 64, "c" * 64, 0.001, "job_a")
    t = threading.Thread(
        target=sp.promote, args=(d, path, base.digest(), new, "job_a", {"splat.ply": b"x"}), name="promote"
    )
    t.start()
    assert inside.wait(5)
    measured = Scene.build(
        base.twin_of,
        {
            **{k: v.model_dump(mode="json") for k, v in base.values.items()},
            "visual.note": {"value": "m", "source": {"tag": "default", "ref": "x"}},
        },
    )
    other = {}

    def writer():
        try:
            replace_scene(path, base.digest(), measured)
            other["r"] = "wrote"
        except SceneError as e:
            other["r"] = str(e)

    w = threading.Thread(target=writer)
    w.start()
    w.join(0.3)
    assert w.is_alive(), "the other writer waits for the lock"
    release.set()
    t.join(5)
    w.join(5)
    assert "changed since it was read" in other["r"]
    now = Scene.load(path)
    assert now.values["visual.splat.sha256"].value == "a" * 64 and "visual.note" not in now.values


def test_cli_measure_refuses_when_the_scene_changed_under_it(tmp_path, monkeypatch):
    """The CLI writers check too: measure built from a scene that was replaced meanwhile writes nothing."""
    from rplat.twin.scene import scene_from_sim6

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    cli = CliRunner()
    assert cli.invoke(build_app(), ["twin", "build", "sim6"]).exit_code == 0
    import rplat.twin.measure as m

    real = m.measure
    path = tmp_path / "home" / "work" / "twins" / "ws_000000000000000a" / "sim6" / "scene.yaml"

    def meanwhile(*a, **k):
        out = real(*a, **k)
        sp.scene_with_splat(scene_from_sim6(), "b" * 64, "c" * 64, 0.001, "job_b").save(path)
        return out

    monkeypatch.setattr(m, "measure", meanwhile)
    (tmp_path / "m.json").write_text(json.dumps({"ref": "tape", "values": {"geometry.ball.radius_m": 0.021}}))
    r = cli.invoke(build_app(), ["twin", "measure", "sim6", str(tmp_path / "m.json")])
    assert r.exit_code == 1 and "changed since it was read" in r.output
    assert Scene.load(path).values["visual.splat.sha256"].value == "b" * 64
