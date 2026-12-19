"""B11 unit: the capture guide, the sim capture bundle (all or nothing, hashed as read) and the pose solvers."""

import json
import shutil

import numpy as np
import pytest

from rplat.twin import capture as cp
from rplat.twin.capture import CaptureError, Guide, Ring, capture_sim, default_guide, load_capture
from rplat.twin.poses import PoseError, fake_solve, read_colmap_text, solve


def _copy(src, tmp_path):
    dst = tmp_path / "cap"
    shutil.copytree(src, dst)
    return dst


def _manifest(d):
    return json.loads((d / "capture.json").read_text())


def _save(d, m):
    (d / "capture.json").write_text(json.dumps(m))


# ---------------------------------------------------------------- guide


def test_the_default_guide_plans_views_that_overlap():
    g = default_guide()
    assert g.problems() == []
    assert "anchor_front" in g.text() and "home pose" in g.text()


def test_a_guide_with_too_few_views_is_refused_by_ring():
    g = Guide("sim6", (0, 0, 0), (Ring(1.0, 0.3, 6), Ring(0.5, 1.0, 12)), 55.0, 160, 120, ("front",))
    bad = g.problems()
    assert any(b.startswith("ring 0:") for b in bad)
    assert any("add a ring between" in b for b in bad), "15 and 63 deg up share too little"
    with pytest.raises(CaptureError, match="ring 0"):
        capture_sim("/nonexistent/never-written", g)


@pytest.mark.parametrize(
    "field,value",
    [
        ("fovy_deg", float("nan")),
        ("width", 10.5),
        ("anchors", ("front", "front")),
        ("target_m", (0, 0, True)),
        ("min_overlap", 0.1),
        ("near_views", -1),
    ],
)
def test_a_guide_refuses_bad_numbers(field, value):
    d = dict(
        station="sim6",
        target_m=(0, 0, 0),
        rings=(Ring(1.0, 0.3, 16),),
        fovy_deg=55.0,
        width=160,
        height=120,
        anchors=("front",),
    )
    d[field] = value
    with pytest.raises(CaptureError):
        Guide(**d)


def test_guide_round_trip():
    g = default_guide()
    assert Guide.from_dict(g.to_dict()) == g


# ---------------------------------------------------------------- bundle


def test_a_sim_capture_loads_with_every_frame_checked(sim_capture):
    cap = load_capture(sim_capture)
    g = default_guide()
    assert cap.source == "sim" and cap.station == "sim6"
    assert len(cap.of_role("guide")) == sum(r.views for r in g.rings) + g.near_views * len(g.anchors)
    assert sorted(cap.anchors) == ["front", "overhead", "wrist"]
    for cam in cap.anchors:
        f = cap.anchor_frame(cam)
        assert f.image.shape == (120, 160, 3) and f.image.dtype == np.uint8
    names = list(map(str, cap.truth["names"]))
    for cam, (c, r, src) in cap.anchors.items():
        i = names.index(f"anchor_{cam}")
        assert np.allclose(cap.truth["centers"][i], c) and np.allclose(cap.truth["rotations"][i], r)
        assert "home pose" in src


def test_a_changed_frame_is_refused(sim_capture, tmp_path):
    d = _copy(sim_capture, tmp_path)
    p = d / "frames" / "guide_003.png"
    from PIL import Image

    img = np.asarray(Image.open(p)).copy()
    img[0, 0] = 255 - img[0, 0]
    Image.fromarray(img).save(p)
    with pytest.raises(CaptureError, match="guide_003.*sha256"):
        load_capture(d)


def test_a_missing_anchor_frame_or_pose_is_refused(sim_capture, tmp_path):
    d = _copy(sim_capture, tmp_path)
    m = _manifest(d)
    m["frames"] = [f for f in m["frames"] if f["name"] != "anchor_wrist"]
    _save(d, m)
    with pytest.raises(CaptureError, match="wrist"):
        load_capture(d)
    m = _manifest(_copy(sim_capture, tmp_path / "b"))
    del m["anchors"]["front"]
    _save(tmp_path / "b" / "cap", m)
    with pytest.raises(CaptureError, match="anchors"):
        load_capture(tmp_path / "b" / "cap")


@pytest.mark.parametrize(
    "edit",
    [
        lambda m: m.update(extra=1),
        lambda m: m.update(format="rplat.capture/0"),
        lambda m: m["frames"][0].update(file="../outside.png"),
        lambda m: m["frames"][0].update(width=True),
        lambda m: m["anchors"]["front"].update(center=[0, "0", 0]),
        lambda m: m["anchors"]["front"].update(source="  "),
        lambda m: m["frames"][1].update(name=m["frames"][0]["name"]),
        lambda m: m.update(source="real"),
    ],
)
def test_a_malformed_manifest_is_refused(sim_capture, tmp_path, edit):
    d = _copy(sim_capture, tmp_path)
    m = _manifest(d)
    edit(m)
    _save(d, m)
    with pytest.raises(CaptureError):
        load_capture(d)


def test_a_nan_in_the_manifest_is_refused(sim_capture, tmp_path):
    d = _copy(sim_capture, tmp_path)
    text = (d / "capture.json").read_text()
    m = _manifest(d)
    c = m["anchors"]["front"]["center"][0]
    (d / "capture.json").write_text(text.replace(json.dumps(c), "NaN", 1))
    with pytest.raises(CaptureError):
        load_capture(d)


def test_a_capture_is_never_written_over_another(sim_capture):
    with pytest.raises(CaptureError, match="exists"):
        capture_sim(sim_capture)


def test_a_capture_that_fails_midway_leaves_nothing(tmp_path, monkeypatch):
    from rplat import slots

    real = slots.create("renderer", "flat")
    calls = {"n": 0}

    class Breaks:
        def render(self, robot, cam, w, h):
            calls["n"] += 1
            if calls["n"] == 5:
                raise KeyboardInterrupt
            return real.render(robot, cam, w, h)

    out = tmp_path / "cap"
    with pytest.raises(KeyboardInterrupt):
        capture_sim(out, renderer=Breaks())
    assert not out.exists() and list(tmp_path.iterdir()) == [], "no bundle, no claim, no temporary directory"


def test_two_writers_one_bundle(tmp_path, monkeypatch):
    """The claim is the directory itself: the second writer finds it taken even if it checked before the first one
    made it."""
    out = tmp_path / "cap"
    out.mkdir()  # another writer's claim, made after this one's exists() check
    monkeypatch.setattr(cp.Path, "exists", lambda self: False)
    with pytest.raises(CaptureError, match="exists"):
        capture_sim(out)
    assert list(out.iterdir()) == []


# ---------------------------------------------------------------- poses


def test_the_fake_solver_hands_back_the_truth_in_a_frame_of_its_own(sim_capture):
    cap = load_capture(sim_capture)
    sol = solve(cap, "fake", {"seed": 5})
    g = sol.truth_gauge
    assert abs(g.scale - 1.0) > 1e-3 or not np.allclose(g.translation, 0), "a real gauge, not the station frame"
    names = list(map(str, cap.truth["names"]))
    i = names.index("anchor_front")
    assert np.allclose(sol.poses["anchor_front"][0], g.points(cap.truth["centers"][i]))


def test_the_fake_solver_refuses_a_capture_with_no_truth(sim_capture):
    cap = load_capture(sim_capture)
    cap.truth = None
    with pytest.raises(PoseError, match="truth"):
        fake_solve(cap)


def test_a_solution_missing_an_anchor_or_most_guides_is_refused(sim_capture):
    cap = load_capture(sim_capture)
    sol = fake_solve(cap)
    del sol.poses["anchor_overhead"]
    with pytest.raises(PoseError, match="anchor_overhead"):
        sol.check(cap)
    sol = fake_solve(cap)
    for n in [f.name for f in cap.of_role("guide")][:10]:
        del sol.poses[n]
    with pytest.raises(PoseError, match="guide frames posed"):
        sol.check(cap)


def test_unknown_solver_or_option_is_refused(sim_capture):
    cap = load_capture(sim_capture)
    with pytest.raises(PoseError, match="known"):
        solve(cap, "vggt")
    with pytest.raises(PoseError, match="takes"):
        solve(cap, "fake", {"noise": 1})


def _colmap(cap, d, model="PINHOLE", focal_scale=1.0):
    """The sim truth written as a COLMAP text model (world to camera, +z forward, y down)."""
    from rplat.twin.splat import _rot_to_quat

    d.mkdir()
    flip = np.diag([1.0, -1.0, -1.0])
    cams, imgs = {}, []
    names = list(map(str, cap.truth["names"]))
    for i, n in enumerate(names):
        f = cap.frames[n]
        h, w = f.image.shape[:2]
        key = round(f.fovy_deg, 6)
        if key not in cams:
            fy = (h / 2) / np.tan(np.radians(f.fovy_deg) / 2) * focal_scale
            params = f"{fy} {fy} {w / 2} {h / 2}" if model == "PINHOLE" else f"{fy} {w / 2} {h / 2} 0.01"
            cams[key] = (len(cams) + 1, f"{len(cams) + 1} {model} {w} {h} {params}")
        r_cw = flip @ cap.truth["rotations"][i].T
        t = -r_cw @ cap.truth["centers"][i]
        q = _rot_to_quat(r_cw)
        imgs.append(f"{i + 1} {' '.join(map(str, q))} {' '.join(map(str, t))} {cams[key][0]} {n}.png")
        imgs.append("")
    (d / "cameras.txt").write_text("# cams\n" + "\n".join(c for _, c in cams.values()) + "\n")
    (d / "images.txt").write_text("# images\n" + "\n".join(imgs) + "\n")
    pts = cap.truth["points"][:50]
    (d / "points3D.txt").write_text("\n".join(f"{k} {x} {y} {z} 0 0 0 0.1" for k, (x, y, z) in enumerate(pts)) + "\n")
    return d


def test_a_colmap_text_model_reads_back_the_poses_it_holds(sim_capture, tmp_path):
    cap = load_capture(sim_capture)
    sol = solve(cap, "colmap_text", {"model_dir": str(_colmap(cap, tmp_path / "m"))})
    names = list(map(str, cap.truth["names"]))
    for i, n in enumerate(names):
        c, r = sol.poses[n]
        assert np.allclose(c, cap.truth["centers"][i], atol=1e-9)
        assert np.allclose(r, cap.truth["rotations"][i], atol=1e-9)


def test_a_distorted_or_mismatched_colmap_camera_is_refused(sim_capture, tmp_path):
    cap = load_capture(sim_capture)
    with pytest.raises(PoseError, match="SIMPLE_RADIAL"):
        read_colmap_text(_colmap(cap, tmp_path / "a", model="SIMPLE_RADIAL"), cap)
    with pytest.raises(PoseError, match="does not match the frame"):
        read_colmap_text(_colmap(cap, tmp_path / "b", focal_scale=1.05), cap)


# ---------------------------------------------------------------- self-check findings


def test_a_linked_frames_directory_is_refused(sim_capture, tmp_path):
    """Grok finding 1: a link anywhere on the path, not only the file itself, would read from outside the bundle."""
    d = _copy(sim_capture, tmp_path)
    outside = tmp_path / "outside"
    shutil.move(str(d / "frames"), outside)
    (d / "frames").symlink_to(outside, target_is_directory=True)
    with pytest.raises(CaptureError, match="link"):
        load_capture(d)


def test_a_linked_capture_directory_is_refused(sim_capture, tmp_path):
    link = tmp_path / "cap_link"
    link.symlink_to(sim_capture, target_is_directory=True)
    with pytest.raises(CaptureError, match="link"):
        load_capture(link)


def test_an_unreadable_capture_is_a_refusal_not_a_crash(sim_capture, tmp_path):
    """Grok finding 2: a read error is a CaptureError, so the pipeline refuses by name."""
    import os

    d = _copy(sim_capture, tmp_path)
    os.chmod(d / "capture.json", 0)
    try:
        if os.access(d / "capture.json", os.R_OK):
            pytest.skip("running as a user who reads everything")
        with pytest.raises(CaptureError, match="cannot read"):
            load_capture(d)
    finally:
        os.chmod(d / "capture.json", 0o644)


def test_an_unreadable_colmap_file_is_a_pose_error(sim_capture, tmp_path):
    """Same defect as Grok finding 2, in the COLMAP reader."""
    cap = load_capture(sim_capture)
    d = _colmap(cap, tmp_path / "m")
    (d / "images.txt").write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(PoseError, match="cannot read images.txt"):
        read_colmap_text(d, cap)


def test_sampling_no_parts_is_refused():
    with pytest.raises(CaptureError, match="no visible parts"):
        cp.sample_surfaces([])
