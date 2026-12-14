"""`rplat collect` through the command line, on sim6. The live case is the A07 pass: 20 committed, the gate passes."""
import json
import os

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    reset_stations()
    yield
    reset_stations()


def run(*args):
    return CliRunner().invoke(build_app(), ["collect", "--station", "sim6", *args])


def test_live_collect_twenty_episodes_with_the_scripted_expert():
    r = run("--teleop", "scripted_expert", "-n", "20", "--sim-time", "--json")
    d = json.loads(r.output)
    print(f"\n20 episodes: committed {d['committed']}, gate passed {d['gate_passed']}, "
          f"outcomes {sorted(e['outcome'] for e in d['episodes']).count('success')} success of {len(d['episodes'])}")
    print(f"coverage: {d['coverage']['covered']}/{d['coverage']['cells']} cells, counts {d['coverage']['counts']}")
    if proof := os.environ.get("RPLAT_PROOF_DIR"):
        os.makedirs(proof, exist_ok=True)
        open(os.path.join(proof, "a07_live.json"), "w").write(r.output)
    assert r.exit_code == 0, r.output
    assert d["committed"] == 20 and d["gate_passed"] is True and d["stopped"] is None
    assert all(len(v) >= 2 for v in d["labels"].values()) and len(d["labels"]) == 20
    assert d["coverage"]["episodes"] == 20 and sum(d["coverage"]["counts"].values()) == 20


def test_text_output_has_labels_coverage_and_the_gate():
    r = run("--teleop", "sim_leader", "-n", "1", "--episode-s", "1", "--sim-time", "--label", "bench")
    assert r.exit_code == 0, r.output
    assert "teleop:sim_leader" in r.output and "label=bench" in r.output
    assert "coverage of ball placements" in r.output and "gate: PASS" in r.output


def test_an_unknown_teleop_or_a_fake_without_the_switch_does_nothing(tmp_path, monkeypatch):
    assert run("--teleop", "joystick", "-n", "1").exit_code == 2
    monkeypatch.delenv("RPLAT_ALLOW_FAKES")
    r = run("--teleop", "sim_leader", "-n", "1")
    assert r.exit_code == 2 and "fake" in r.output
    assert not (tmp_path / "home" / "sessions").exists()


def test_bad_grid_and_placement_are_usage_errors():
    assert run("--teleop", "sim_leader", "--grid", "0x4").exit_code == 2
    assert run("--teleop", "sim_leader", "--placement", "nowhere").exit_code == 2
