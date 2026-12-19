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
    return rplat(
        "--json",
        "line",
        "run",
        "--station",
        "sim6",
        "--line",
        "fake",
        "--cycles",
        str(cycles),
        "--simulate-line",
        "--episode-s",
        "0.4",
        "--wait-s",
        "20",
    )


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
        "cycle_start",
        "done",
        "cycle_start",
        "done",
    ]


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
    r = rplat(
        "--json",
        "line",
        "run",
        "--station",
        "sim6",
        "--line",
        "fake",
        "--cycles",
        "1",
        "--wait-s",
        "0.2",
        "--episode-s",
        "0.4",
    )
    assert r.exit_code == 1
    assert json.loads(r.output)["ended"] == "no cycle start within 0.2 s"


def test_a_line_adapter_whose_package_is_missing_is_refused_by_name(monkeypatch):
    from rplat import slots

    cls = slots.adapters("line_io")["modbus_testserver"]
    monkeypatch.setattr(cls, "REQUIRES", ("pkg:no_such_package_c03",))
    r = rplat("line", "run", "--station", "sim6", "--line", "modbus_testserver", "--cycles", "1")
    assert r.exit_code == 2 and "missing package no_such_package_c03" in r.output


_RUNNER = """
import os, sys
from pathlib import Path
from rplat.fleet import line as LN
_wait = LN.LineCycle.wait
def wait(self, index):
    Path(os.environ["C03_MARK"]).write_text(str(index))
    return _wait(self, index)
LN.LineCycle.wait = wait
from rplat.cli import main
sys.argv = ["rplat", *sys.argv[1:]]
main()
"""


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGINT"])
def test_a_stop_signal_while_the_station_waits_ends_the_run_cleanly(home, sig):
    """Live lane: SIGTERM while the station waited for the line (where it spends most of its time) ended the process
    with the session unsealed and unindexed. It stops the run like a Ctrl-C: sealed, indexed, the line log stored,
    exit 128 + the signal."""
    import os
    import signal
    import subprocess
    import sys
    import threading
    import time

    runner, mark = home.parent / "runner.py", home.parent / "waiting"
    runner.write_text(_RUNNER)
    env = {**os.environ, "RPLAT_HOME": str(home), "RPLAT_ALLOW_FAKES": "1", "C03_MARK": str(mark)}
    p = subprocess.Popen(
        [
            sys.executable,
            str(runner),
            "line",
            "run",
            "--station",
            "sim6",
            "--line",
            "fake",
            "--cycles",
            "1",
            "--wait-s",
            "120",
            "--episode-s",
            "0.4",
        ],
        env=env,
        cwd=str(home.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        pause, deadline = threading.Event(), time.time() + 120  # no wall time asserted: polls only
        while not mark.exists() and p.poll() is None and time.time() < deadline:
            pause.wait(0.01)
        assert mark.exists(), p.communicate(timeout=30)
        pause.wait(0.3)  # inside the wait's poll loop
        p.send_signal(getattr(signal, sig))
        out, err = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
            p.communicate()
    assert p.returncode == 128 + getattr(signal, sig), (p.returncode, err[-2000:])
    # nothing ran before the first cycle: no file is kept (S3, ``FILE_DROPPED``); the line log still is
    assert "is removed: the run stopped before System 0 started motion" in err, err[-2000:]
    from rplat.config import Config
    from rplat.fleet.line import SIGNAL_EVENT
    from rplat.platform import Platform
    from rplat.schema import Event

    stored = [dict(e.data) for e in Platform(Config.load()).meta.find(Event, type=SIGNAL_EVENT)]
    name = "Terminated: SIGTERM" if sig == "SIGTERM" else "KeyboardInterrupt"
    assert [(e["kind"], e["why"]) for e in stored] == [("ended", f"interrupted: {name}")]


# ------------------------------------------------------------ round 2 (PR 123): failures said by name


def test_an_exception_inside_system0_start_is_said_by_name_never_a_traceback(home, monkeypatch):
    """Live lane: an exception inside the start printed a raw traceback with exit 1."""
    from rplat.safety.system0 import System0

    def start(self, token=None):
        raise RuntimeError("bus gone at torque on")

    monkeypatch.setattr(System0, "start", start)
    r = line_run()
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit), r.output
    assert "station stopped: RuntimeError: bus gone at torque on" in r.output and "Traceback" not in r.output
    # where the session is, from the run's note: System 0 never started, so no file is kept (S3)
    assert "is removed: the run stopped before System 0 started motion" in r.output


def test_an_index_lock_that_cannot_be_taken_refuses_the_episode_by_name(home, monkeypatch):
    """Live lane: a lock that could not be taken at arming printed a raw traceback with exit 1."""
    from rplat.data.index import Index
    from rplat.fleet.line import LOCK_WAIT_S

    real = Index._locked

    def locked(self, timeout_s=None):
        if (timeout_s or getattr(self, "lock_timeout_s", None)) == LOCK_WAIT_S:  # the arming lock only
            raise PermissionError(13, "Permission denied", str(self.root / ".lock"))
        return real(self, timeout_s)

    monkeypatch.setattr(Index, "_locked", locked)
    r = line_run()
    assert r.exit_code == 1 and isinstance(r.exception, SystemExit), r.output
    out = json.loads(r.stdout)
    assert out["cycles"] == 0 and out["session"]["episodes"] == []
    assert out["ended"].startswith(
        "the index lock cannot be taken, so the changeover gate could not be read under "
        "it: PermissionError: [Errno 13] Permission denied"
    )
    assert out["session"]["stopped"] == f"GateRefused: motion gate refused: {out['ended']}"


def test_an_interrupted_run_says_when_its_line_log_was_not_stored(home, monkeypatch):
    """Grok: a line log that failed to store on Ctrl-C or SIGTERM became only an exception note, and the interrupt
    message printed the session's state alone, so the failure was never shown. It is said by name, exit 130."""
    from rplat.fleet import line as LN

    def recorder(meta, ws, station):
        def record(e):
            raise OSError("meta store gone")

        return record

    armed = LN.LineCycle.armed

    def pressed(self):
        armed(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(LN, "meta_recorder", recorder)
    monkeypatch.setattr(LN.LineCycle, "armed", pressed)
    r = line_run()
    assert r.exit_code == 130 and isinstance(r.exception, SystemExit), r.output
    assert "interrupted: session " in r.output
    assert "storing the line log failed: OSError: meta store gone" in r.output
