"""B11 unit: the splat file, the renderer, the fake trainer and the job's own command."""

import hashlib
import io
import json
import subprocess
import sys

import numpy as np
import pytest
from b11_helpers import random_similarity

from rplat import slots
from rplat.adapters.compute._paid import CHECKPOINT_ENV
from rplat.twin import splat as sp
from rplat.twin.capture import load_capture
from rplat.twin.poses import solve


def _splat(n=50, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    return sp.Splat(
        rng.uniform(-0.3, 0.3, (n, 3)),
        rng.uniform(0.005, 0.03, (n, 3)),
        q / np.linalg.norm(q, axis=1)[:, None],
        rng.uniform(0.2, 0.95, n),
        rng.uniform(0, 1, (n, 3)),
    )


def test_ply_round_trip_keeps_every_field():
    s = _splat()
    back = sp.parse_ply(sp.ply_bytes(s))
    for k in ("means", "scales", "opacities", "colors"):
        assert np.allclose(getattr(back, k), getattr(s, k), rtol=1e-5, atol=1e-6), k
    same_sign = np.sign(back.rotations[:, :1]) * back.rotations
    assert np.allclose(same_sign, np.sign(s.rotations[:, :1]) * s.rotations, atol=1e-6)


def test_a_ply_with_higher_colour_terms_reads_its_base_colour():
    s = _splat(3)
    data = sp.ply_bytes(s)
    head, body = data.split(b"end_header\n")
    head = head.replace(b"property float opacity", b"property float f_rest_0\nproperty float opacity")
    a = np.frombuffer(body, "<f4").reshape(3, -1)
    a = np.insert(a, 9, 7.0, axis=1).astype("<f4")
    back = sp.parse_ply(head + b"end_header\n" + a.tobytes())
    assert np.allclose(back.colors, s.colors, atol=1e-6)


@pytest.mark.parametrize(
    "mangle,match",
    [
        (lambda d: d.replace(b"binary_little_endian", b"ascii"), "binary_little_endian"),
        (lambda d: d.replace(b"property float rot_3", b"property float spin"), "unknown splat property"),
        (lambda d: d.replace(b"property float rot_3\n", b""), "missing|bytes"),
        (lambda d: d[:-4], "bytes"),
        (lambda d: d.replace(b"property float x", b"property double x"), "float"),
        (lambda d: b"plx" + d[3:], "not a PLY"),
    ],
)
def test_a_malformed_ply_is_refused_by_name(mangle, match):
    with pytest.raises(sp.SplatError, match=match):
        sp.parse_ply(mangle(sp.ply_bytes(_splat(4))))


def test_a_nan_in_a_ply_is_refused():
    data = bytearray(sp.ply_bytes(_splat(4)))
    end = data.find(b"end_header\n") + len(b"end_header\n")
    data[end : end + 4] = np.array([np.nan], "<f4").tobytes()
    with pytest.raises(sp.SplatError, match="finite"):
        sp.parse_ply(bytes(data))


def test_read_ply_checks_the_bytes_it_parses(tmp_path):
    p = tmp_path / "s.ply"
    p.write_bytes(sp.ply_bytes(_splat()))
    sp.read_ply(p, hashlib.sha256(p.read_bytes()).hexdigest())
    with pytest.raises(sp.SplatError, match="sha256"):
        sp.read_ply(p, "0" * 64)


@pytest.mark.parametrize("field,value", [("scales", -1.0), ("opacities", 1.5), ("colors", np.nan), ("rotations", 0.0)])
def test_a_splat_refuses_values_out_of_range(field, value):
    s = _splat(5)
    d = {k: np.array(getattr(s, k)) for k in ("means", "scales", "rotations", "opacities", "colors")}
    d[field] = np.full_like(d[field], value)
    with pytest.raises(sp.SplatError):
        sp.Splat(**d)


def test_moving_the_splat_and_the_camera_together_draws_the_same_picture():
    """The splat's transform and the renderer agree: G(splat) seen from G(camera) is the splat seen from the camera."""
    s = _splat(200, 3)
    g = random_similarity(11)
    c, r = np.array([0.0, -0.9, 0.4]), None
    from rplat.twin.capture import look_at

    r = look_at(c, [0, 0, 0])
    a = slots.create("renderer", "splat", splat=s).render_view(c, r, 50.0, 80, 60)
    b = slots.create("renderer", "splat", splat=s.transformed(g)).render_view(g.points(c), g.rotate(r), 50.0, 80, 60)
    assert a.std() > 5, "something is in view"
    assert np.mean(np.abs(a.astype(int) - b.astype(int))) < 0.5


def test_one_gaussian_draws_its_colour_at_its_centre_and_fades():
    s = sp.Splat(
        np.array([[0.0, 0.0, 0.0]]),
        np.full((1, 3), 0.02),
        np.array([[1.0, 0, 0, 0]]),
        np.array([0.9]),
        np.array([[1.0, 0.5, 0.0]]),
    )
    from rplat.adapters.renderer.splat import rasterize

    img = rasterize(s, np.array([0.0, 0.0, 1.0]), np.eye(3), 60.0, 41, 41, (0.0, 0.0, 1.0))
    mid = img[20, 20]
    assert np.allclose(mid, 0.9 * np.array([1.0, 0.5, 0.0]) + 0.1 * np.array([0, 0, 1.0]), atol=0.02)
    assert np.allclose(img[0, 0], [0, 0, 1.0]), "far from the Gaussian the background shows"


def test_the_splat_renderer_needs_a_splat_and_a_robot_with_cameras():
    with pytest.raises(sp.SplatError):
        slots.create("renderer", "splat")
    r = slots.create("renderer", "splat", splat=_splat())
    with pytest.raises(TypeError, match="camera_poses"):
        r.render(object(), "front", 8, 8)


def _input(sim_capture, tmp_path):
    cap = load_capture(sim_capture)
    sol = solve(cap, "fake")
    train = cap.of_role("guide")
    data = sp.input_bytes(
        [f.name for f in train],
        np.stack([f.image for f in train]),
        np.stack([sol.poses[f.name][0] for f in train]),
        np.stack([sol.poses[f.name][1] for f in train]),
        np.array([f.fovy_deg for f in train]),
        sol.points,
    )
    p = tmp_path / "input.npz"
    p.write_bytes(data)
    return p, hashlib.sha256(data).hexdigest()


def _job(args, out, env_extra=None):
    import os

    env = {**os.environ, CHECKPOINT_ENV: str(out), **(env_extra or {})}
    return subprocess.run(
        [sys.executable, "-m", "rplat.twin.splat", "train", *args], env=env, capture_output=True, text=True, timeout=120
    )


def test_the_job_trains_and_writes_whole_files(sim_capture, tmp_path):
    p, sha = _input(sim_capture, tmp_path)
    out = tmp_path / "ckpt"
    out.mkdir()
    r = _job(["--input", str(p), "--sha256", sha, "--trainer", "fake"], out)
    assert r.returncode == 0, r.stderr
    assert sorted(x.name for x in out.iterdir()) == ["splat.ply", "train.json"], "no temporary files left"
    info = json.loads((out / "train.json").read_text())
    assert info["input_sha256"] == sha and info["trainer"] == "fake"
    assert info["splat_sha256"] == hashlib.sha256((out / "splat.ply").read_bytes()).hexdigest()
    assert len(sp.read_ply(out / "splat.ply")) == info["gaussians"] > 1000


def test_the_job_refuses_an_input_that_changed(sim_capture, tmp_path):
    p, sha = _input(sim_capture, tmp_path)
    out = tmp_path / "ckpt"
    out.mkdir()
    p.write_bytes(p.read_bytes() + b"\0")
    r = _job(["--input", str(p), "--sha256", sha, "--trainer", "fake"], out)
    assert r.returncode == 2 and "not the" in r.stderr and list(out.iterdir()) == []


def test_the_job_refuses_without_a_checkpoint_directory_or_with_an_unknown_trainer(sim_capture, tmp_path):
    p, sha = _input(sim_capture, tmp_path)
    r = _job(["--input", str(p), "--sha256", sha, "--trainer", "fake"], tmp_path / "missing")
    assert r.returncode == 2 and CHECKPOINT_ENV in r.stderr
    out = tmp_path / "ckpt"
    out.mkdir()
    r = _job(["--input", str(p), "--sha256", sha, "--trainer", "gsplat"], out)
    assert r.returncode == 2 and "unknown trainer" in r.stderr and list(out.iterdir()) == []


def test_a_job_input_with_bad_arrays_is_refused(tmp_path):
    buf = io.BytesIO()
    np.savez(
        buf,
        names=np.array(["a"]),
        images=np.zeros((1, 8, 8, 3), np.uint8),
        centers=np.full((1, 3), np.nan),
        rotations=np.eye(3)[None],
        fovy=np.array([50.0]),
        points=np.zeros((5, 3)),
    )
    p = tmp_path / "in.npz"
    p.write_bytes(buf.getvalue())
    out = tmp_path / "ckpt"
    out.mkdir()
    r = _job(["--input", str(p), "--sha256", hashlib.sha256(buf.getvalue()).hexdigest(), "--trainer", "fake"], out)
    assert r.returncode == 2 and "finite" in r.stderr


def test_the_fake_trainer_refuses_points_no_view_sees():
    imgs = np.zeros((2, 16, 16, 3), np.uint8)
    rot = np.stack([np.eye(3)] * 2)
    behind = np.array([[0, 0, 5.0]] * 10) + np.random.default_rng(0).normal(0, 0.01, (10, 3))
    with pytest.raises(sp.SplatError, match="seen"):
        sp.train_fake(imgs, np.zeros((2, 3)), rot, np.array([50.0, 50.0]), behind)


# ---------------------------------------------------------------- self-check findings


def test_gaussians_in_front_but_all_off_image_draw_the_background():
    """Grok finding 3: none of them reaches the image, which crashed the compositor."""
    from rplat.adapters.renderer.splat import rasterize

    s = sp.Splat(
        np.array([[0.0, 0.0, 0.0]]),
        np.full((1, 3), 0.001),
        np.array([[1.0, 0, 0, 0]]),
        np.array([0.9]),
        np.array([[1.0, 0.0, 0.0]]),
    )
    # half width tan = tan(10 deg) * 16 / 12 = 0.235, the cull guard 1.3x that = 0.306: at 0.30 the Gaussian is in
    # front of the lens and kept by the cull, but its few pixels fall right of the image
    c = np.array([-0.30, 0.0, 1.0])
    img = rasterize(s, c, np.eye(3), 20.0, 16, 12, (0.0, 0.0, 1.0))
    assert np.allclose(img, [0.0, 0.0, 1.0])


def test_a_job_that_cannot_write_train_json_leaves_no_splat(sim_capture, tmp_path, monkeypatch):
    """Grok finding 4: both output files or neither."""
    p, sha = _input(sim_capture, tmp_path)
    out = tmp_path / "ckpt"
    out.mkdir()
    real = sp._write_whole

    def full_on_second(path, data):
        if path.name == "train.json":
            raise OSError(28, "No space left on device")
        real(path, data)

    monkeypatch.setattr(sp, "_write_whole", full_on_second)
    monkeypatch.setenv(CHECKPOINT_ENV, str(out))
    assert sp.job_main(["train", "--input", str(p), "--sha256", sha, "--trainer", "fake"]) == 2
    assert list(out.iterdir()) == []


def test_an_unreadable_splat_file_is_a_splat_error(tmp_path):
    """Same defect as Grok finding 2, in the splat reader: a read error is refused by name, not raised raw."""
    with pytest.raises(sp.SplatError, match="cannot read"):
        sp.read_ply(tmp_path)  # a directory: read_bytes raises IsADirectoryError
