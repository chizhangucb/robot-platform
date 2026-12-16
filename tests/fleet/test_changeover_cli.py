"""C03 from the command line: `rplat changeover start`, the steps, and a station that waits for the line."""
import json

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations
from rplat.schema.ids import new_id

BY = new_id("mem")
STEPS = ["line_stopped", "cell_cleared", "tooling_fitted", "station_checked", "first_part_ready"]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    reset_stations()
    monkeypatch.chdir(tmp_path)  # no rplat.yaml from elsewhere
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    yield tmp_path / "home"
    reset_stations()


def rplat(*args):
    return CliRunner().invoke(build_app(), list(args))


def line_run(cycles=1):
    return rplat("--json", "line", "run", "--station", "sim6", "--line", "fake", "--cycles", str(cycles),
                 "--simulate-line", "--episode-s", "0.4", "--wait-s", "20")


def task_id():
    """The station's default task, made by its first run."""
    r = line_run()
    assert r.exit_code == 0, r.output
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.schema import Task

    return Platform(Config.load()).meta.all(Task)[0].id


def test_changeover_from_start_to_finish_and_the_line_runs_again():
    t = task_id()
    r = rplat("--json", "changeover", "start", "--station", "sim6", "--task", t, "--by", BY)
    assert r.exit_code == 0, r.output
    co = json.loads(r.output)
    assert co["state"] == "open" and [s["name"] for s in co["steps"]] == STEPS and co["to_task_id"] == t
    # the station waits for nothing while the changeover is open
    blocked = line_run()
    assert blocked.exit_code == 1 and "is open" in blocked.output
    # a skipped step blocks the finish
    assert rplat("changeover", "done", STEPS[0], "--station", "sim6", "--by", BY).exit_code == 0
    r = rplat("changeover", "skip", STEPS[1], "--station", "sim6", "--by", BY, "--reason", "fixture stuck")
    assert r.exit_code == 0 and "skipped" in r.output
    for s in STEPS[2:]:
        assert rplat("changeover", "done", s, "--station", "sim6", "--by", BY).exit_code == 0
    r = rplat("changeover", "finish", "--station", "sim6", "--by", BY)
    assert r.exit_code == 1 and f"skipped steps block it: {STEPS[1]}" in r.output
    assert line_run().exit_code == 1
    status = json.loads(rplat("--json", "changeover", "status", "--station", "sim6").output)
    assert status["state"] == "open" and status["blockers"] and len(status["exception_ids"]) == 1
    # done for real, then it finishes and the line runs
    assert rplat("changeover", "done", STEPS[1], "--station", "sim6", "--by", BY).exit_code == 0
    r = rplat("--json", "changeover", "finish", "--station", "sim6", "--by", BY)
    assert r.exit_code == 0 and json.loads(r.output)["state"] == "finished"
    ok = line_run(2)
    assert ok.exit_code == 0, ok.output
    out = json.loads(ok.output)
    assert out["cycles"] == 2 and [e["end_reason"] for e in out["session"]["episodes"]] == ["finished"] * 2
    assert [e["signal"] for e in out["log"] if e["kind"] == "signal" and e["value"] is True] == [
        "cycle_start", "done", "cycle_start", "done"]


def test_bad_input_is_refused():
    t = task_id()
    r = rplat("changeover", "start", "--station", "sim6", "--task", t, "--by", "alice")
    assert r.exit_code == 1 and "member id" in r.output
    r = rplat("changeover", "start", "--station", "sim6", "--task", "no_such_task", "--by", BY)
    assert r.exit_code == 1 and "no task" in r.output
    r = rplat("changeover", "done", STEPS[0], "--station", "nowhere", "--by", BY)
    assert r.exit_code == 2 and "no station" in r.output
    r = rplat("--json", "changeover", "status", "--station", "sim6")
    assert r.exit_code == 0 and json.loads(r.output)["changeover"] is None


def test_a_line_that_is_not_a_known_adapter_or_badly_set_up_is_refused(home):
    r = rplat("line", "run", "--station", "sim6", "--line", "nope", "--cycles", "1")
    assert r.exit_code == 2 and "no adapter 'nope'" in r.output
    cfg = home.parent / "plc.yaml"
    cfg.write_text("host: plc.local\nsignals: {done: {direction: out, type: float, address: 0}}\n")
    r = rplat("line", "run", "--station", "sim6", "--line", "modbus", "--line-config", str(cfg), "--cycles", "1")
    assert r.exit_code == 2 and "float" in r.output


def test_no_cycle_start_ends_the_run_with_exit_1():
    r = rplat("--json", "line", "run", "--station", "sim6", "--line", "fake", "--cycles", "1", "--wait-s", "0.2",
              "--episode-s", "0.4")
    assert r.exit_code == 1
    assert json.loads(r.output)["ended"] == "no cycle start within 0.2 s"


def test_a_line_adapter_whose_package_is_missing_is_refused_by_name(monkeypatch):
    from rplat import slots

    cls = slots.adapters("line_io")["modbus_testserver"]
    monkeypatch.setattr(cls, "REQUIRES", ("pkg:no_such_package_c03",))
    r = rplat("line", "run", "--station", "sim6", "--line", "modbus_testserver", "--cycles", "1")
    assert r.exit_code == 2 and "missing package no_such_package_c03" in r.output
