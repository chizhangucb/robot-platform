"""`rplat sim view sim6` renders a frame to a PNG."""

import json

import numpy as np
from cells import ball_pixels
from PIL import Image
from typer.testing import CliRunner

from rplat.cli import build_app

runner = CliRunner()


def run(*args):
    return runner.invoke(build_app(), list(args))


def test_view_writes_a_png_with_the_ball_in_it(tmp_path):
    out = tmp_path / "frame.png"
    r = run("sim", "view", "sim6", "--out", str(out), "--renderer", "flat", "--width", "320", "--height", "240")
    assert r.exit_code == 0, r.output
    img = Image.open(out)
    assert img.format == "PNG" and img.size == (320, 240)
    assert ball_pixels(np.asarray(img)).sum() > 30


def test_view_all_cameras_json(tmp_path):
    r = run(
        "--json",
        "sim",
        "view",
        "sim6",
        "--camera",
        "all",
        "--out",
        str(tmp_path / "f.png"),
        "--renderer",
        "flat",
        "--width",
        "64",
        "--height",
        "48",
        "--seed",
        "3",
    )
    assert r.exit_code == 0, r.output
    data = json.loads(r.output)
    assert [f["camera"] for f in data["frames"]] == ["overhead", "front", "wrist"]
    assert data["seed"] == 3 and all((tmp_path / f"f_{f['camera']}.png").is_file() for f in data["frames"])


def test_view_refuses_an_unknown_target_camera_or_renderer(tmp_path):
    for args in (
        ["sim", "view", "sim9"],
        ["sim", "view", "sim6", "--camera", "side"],
        ["sim", "view", "sim6", "--renderer", "ray"],
    ):
        r = run(*args, "--out", str(tmp_path / "x.png"))
        assert r.exit_code == 2, (args, r.output)
    assert not list(tmp_path.iterdir())


def test_the_seed_changes_the_picture(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    run(
        "sim", "view", "sim6", "--out", str(a), "--renderer", "flat", "--width", "160", "--height", "120", "--seed", "1"
    )
    run(
        "sim", "view", "sim6", "--out", str(b), "--renderer", "flat", "--width", "160", "--height", "120", "--seed", "2"
    )
    assert not np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b)))
