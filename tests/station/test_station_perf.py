"""Perf: `station check` on three cameras fails above 5 seconds."""
import time

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations

LIMIT_S = 5.0


@pytest.mark.parametrize("renderer,size", [("flat", "[120, 160]"), ("flat", "[480, 640]"), ("mujoco", "[120, 160]"),
                                           ("mujoco", "[480, 640]")])
def test_station_check_on_three_cameras_is_under_five_seconds(tmp_path, monkeypatch, renderer, size):
    from rplat import slots

    ok, why = slots.get("renderer", renderer).available()
    if not ok:
        pytest.skip(f"renderer:{renderer} skipped: {why}")
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    cfg = tmp_path / "s.yaml"
    cfg.write_text(f"renderer: {renderer}\nsize: {size}\n")
    run, app = CliRunner().invoke, build_app()
    assert run(app, ["station", "enroll", "sim6", "-c", str(cfg)]).exit_code == 0
    t0 = time.monotonic()
    r = run(app, ["station", "check", "sim6", "-c", str(cfg)])
    took = time.monotonic() - t0
    print(f"\nperf station check, 3 cameras, {renderer} {size}: {took:.2f}s (limit {LIMIT_S}s)")
    assert r.exit_code == 0, r.output
    assert took < LIMIT_S
    reset_stations()
