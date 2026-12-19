"""Live, on sim6 through the command line: swap two cameras in config, run check. Pass: blocked, both roles named."""

import os

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations


@pytest.mark.parametrize("renderer", ["flat", "mujoco"])
def test_swapping_two_cameras_in_config_blocks_the_check_and_names_both_roles(tmp_path, monkeypatch, renderer):
    from rplat import slots

    ok, why = slots.get("renderer", renderer).available()
    if not ok:
        pytest.skip(f"renderer:{renderer} skipped: {why}")
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    nominal = tmp_path / "nominal.yaml"
    nominal.write_text(f"renderer: {renderer}\n")
    swapped = tmp_path / "swapped.yaml"
    swapped.write_text(f"renderer: {renderer}\ncameras: {{overhead: front, front: overhead, wrist: wrist}}\n")
    run = CliRunner().invoke
    app = build_app()
    assert run(app, ["station", "enroll", "sim6", "-c", str(nominal)]).exit_code == 0
    good = run(app, ["station", "check", "sim6", "-c", str(nominal)])
    bad = run(app, ["station", "check", "sim6", "-c", str(swapped)])
    print("\n" + good.output + "\n" + bad.output)
    if proof := os.environ.get("RPLAT_PROOF_DIR"):
        os.makedirs(proof, exist_ok=True)
        with open(os.path.join(proof, f"a05_live_{renderer}.txt"), "w") as f:
            f.write(good.output + "\n" + bad.output + "\n")
    assert good.exit_code == 0 and good.output.startswith("PASS")
    assert bad.exit_code == 1 and bad.output.startswith("BLOCKED")
    line = next(ln for ln in bad.output.splitlines() if ln.strip().startswith("identity"))
    assert "cam_overhead" in line and "cam_front" in line and "cam_wrist" not in line
    reset_stations()
