"""B08 live: build an L1 twin of sim6; status shows L1 and blocks an L2-only decision."""

import json

import pytest
from b08_helpers import good_geom
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.twin.scene import scene_from_sim6

runner = CliRunner()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def run(*args):
    return runner.invoke(build_app(), list(args))


def _write(path, reference):
    path.write_text(json.dumps({"reference": reference, "tolerance": 0.001}))
    return path


def test_status_without_a_twin_says_how_to_build_one():
    r = run("twin", "status", "sim6")
    assert r.exit_code == 1 and "rplat twin build sim6" in r.output


def test_live_l1_twin_of_sim6_shows_l1_and_blocks_an_l2_decision():
    b = run("twin", "build", "sim6")
    assert b.exit_code == 0, b.output
    s = run("--json", "twin", "status", "sim6")
    assert s.exit_code == 0, s.output
    data = json.loads(s.output)
    assert data["level"] == "L1" and data["gates_passed"] == []
    assert "scripted_baseline_smoke" in data["may_decide"] and "contact_outcome" not in data["may_decide"]
    assert data["may_not_decide"]["promotion"] == "real trials"
    text = run("twin", "status", "sim6").output
    assert "level L1" in text and "gates passed: none" in text and "may not decide:" in text
    ok = run("twin", "decide", "sim6", "pipeline_check")
    assert ok.exit_code == 0 and "allowed" in ok.output
    blocked = run("twin", "decide", "sim6", "contact_outcome")
    assert blocked.exit_code == 1 and "BLOCKED at L1" in blocked.output and "needs L2" in blocked.output


def test_build_will_not_overwrite_without_force():
    assert run("twin", "build", "sim6").exit_code == 0
    assert run("twin", "build", "sim6").exit_code == 1
    assert run("twin", "build", "sim6", "--force").exit_code == 0


def test_gate_out_of_order_is_refused_and_in_order_is_recorded(tmp_path):
    run("twin", "build", "sim6")
    contact = tmp_path / "c.json"
    contact.write_text(json.dumps({"predicted": [1] * 6, "observed": [1] * 6, "tolerance": 0.1}))
    r = run("twin", "gate", "sim6", "contact", "-e", str(contact))
    assert r.exit_code == 1 and "needs the geometry gate" in r.output
    geo = tmp_path / "g.json"
    one = run("twin", "gate", "sim6", "geometry", "-e", str(_write(geo, {"geometry.ball.radius_m": 0.02})))
    assert one.exit_code == 1 and "geometry: FAIL" in one.output  # one key does not cover the station's geometry
    geo.write_text(json.dumps({"reference": good_geom(scene_from_sim6(), off=0), "tolerance": 0.001}))
    r = run("twin", "gate", "sim6", "geometry", "-e", str(geo))
    assert r.exit_code == 0 and "geometry: pass" in r.output and "gates passed: geometry" in r.output
    # a passed gate on an all-default scene does not lift the level: the evidence ranks do not allow L2
    assert json.loads(run("--json", "twin", "status", "sim6").output)["level"] == "L1"


def test_unknown_station_is_refused():
    assert run("twin", "status", "sim9").exit_code == 2
