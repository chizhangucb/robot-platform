"""`rplat agent run`: the session runs as `rplat run` does while a sync worker process sends what it records."""

import json

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.safety import reset_stations
import os

from rplat.station.agent import WORKER_NICE, WorkerFailed, follow, start_worker


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    reset_stations()
    yield
    reset_stations()


def server_yaml(tmp_path, folder="srv"):
    p = tmp_path / f"{folder}.yaml"
    p.write_text(
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/{folder}/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/{folder}/blobs}}}}\n"
    )
    return p


def agent(*args):
    return CliRunner().invoke(build_app(), ["agent", *args])


def test_agent_run_records_locally_and_the_server_ends_with_the_same(tmp_path):
    (tmp_path / "srv").mkdir()
    srv = server_yaml(tmp_path)
    out = agent(
        "run",
        "--server",
        str(srv),
        "--station",
        "sim6",
        "--policy",
        "scripted",
        "-n",
        "2",
        "--episode-s",
        "0.5",
        "--sim-time",
        "--interval-s",
        "0.2",
        "--wait-s",
        "20",
        "--json",
    )
    assert out.exit_code == 0, out.output
    d = json.loads(out.output)
    assert d["worker_exit"] == 0 and d["session"]["file_state"] == "sealed and indexed"
    assert d["sync"]["counts"]["pending"] == 0 and d["sync"]["counts"]["refused"] == 0
    assert d["sync"]["sent"]["bytes"] > 0
    v = agent("verify", "--server", str(srv), "--json")
    assert v.exit_code == 0, v.output
    vd = json.loads(v.output)
    assert vd["same"] and vd["ok"]["files"] >= 2 and vd["ok"]["records"] >= 6


def test_agent_run_with_the_server_down_runs_the_session_and_buffers_it(tmp_path):
    srv = server_yaml(tmp_path, "down")  # its folder does not exist: unreachable
    out = agent(
        "run",
        "--server",
        str(srv),
        "--station",
        "sim6",
        "--policy",
        "scripted",
        "-n",
        "1",
        "--episode-s",
        "0.5",
        "--sim-time",
        "--interval-s",
        "0.2",
        "--wait-s",
        "0.5",
        "--json",
    )
    assert out.exit_code == 3, out.output
    d = json.loads(out.output)
    assert d["session"]["stopped"] is None and d["session"]["file_state"] == "sealed and indexed"
    assert d["worker_exit"] == 3 and d["sync"]["counts"]["synced"] == 0 and d["sync"]["counts"]["pending"] > 0
    (tmp_path / "down").mkdir()  # the server comes back
    assert agent("sync", "--server", str(srv)).exit_code == 0
    assert agent("verify", "--server", str(srv)).exit_code == 0


def test_a_bad_server_config_moves_nothing(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("meta: {adapter: sqlite}\n")
    out = agent("run", "--server", str(p), "--station", "sim6", "--policy", "scripted", "--sim-time")
    assert out.exit_code == 2 and "names its own blob store" in out.output
    assert not (tmp_path / "home" / "sessions").exists()


def test_a_worker_that_cannot_start_refuses_before_anything_runs(tmp_path):
    (tmp_path / "srv").mkdir()
    with pytest.raises(WorkerFailed, match="station home"):
        start_worker(tmp_path / "elsewhere", server_yaml(tmp_path), interval_s=0.2, wait_s=0.0)


def test_follow_syncs_while_the_run_goes_on_then_drains():
    calls = []

    class S:
        def scan(self):
            calls.append("scan")

        def push(self):
            calls.append("push")
            return passes.pop(0)

        def drain(self, wait_s, interval_s, on_pass):
            calls.append(("drain", wait_s))
            on_pass(PassReport(stopped=down))  # still down while draining: already said
            return "report"

    from rplat.store.sync import PassReport

    down = "server unreachable: ConnectionError"
    passes = [
        PassReport(records=2, blobs=1, bytes=10),
        PassReport(stopped=down),
        PassReport(stopped=down),
        PassReport(),
    ]
    answers = iter([False, False, False, False, False, False, False, True])
    said = []
    assert follow(S(), interval_s=0.0, wait_s=7.0, finished=lambda t: next(answers), say=said.append) == "report"
    assert calls == ["scan", "push"] * 4 + [("drain", 7.0)]
    # one line per send, one when the server goes away, one when it is back: not one per pass while it is down
    assert said == [
        "sent 2 records and 1 files (10 bytes), refused 0",
        f"pass stopped: {down}",
        "server reachable again",
        "session over: draining what is left",
        f"pass stopped: {down}",
    ]


def test_the_worker_runs_at_the_lowest_cpu_priority(tmp_path):
    (tmp_path / "srv").mkdir()
    (tmp_path / "home").mkdir()
    w = start_worker(tmp_path / "home", server_yaml(tmp_path), interval_s=0.2, wait_s=0.0)
    try:
        assert os.getpriority(os.PRIO_PROCESS, w.proc.pid) == WORKER_NICE > os.getpriority(os.PRIO_PROCESS, 0)
    finally:
        assert w.finish(30.0) == 0
