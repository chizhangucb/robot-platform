"""`rplat data gate` and `rplat data except`: exit codes, the named fault, the recorded exception."""

import json
import re
import subprocess
import sys

import pytest
from gate_faults import build
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.schema import CheckException, new_id

runner = CliRunner()


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_a_clean_session_exits_0(tmp_path):
    path, _ = build(tmp_path / "clean.mcap")
    code, out = run("data", "gate", str(path))
    assert code == 0 and "pass (6 checks)" in out


def test_a_seeded_session_exits_1_and_names_the_fault(tmp_path):
    path, (ep1, _) = build(tmp_path / "bad.mcap", "dead_camera")
    code, out = run("data", "gate", str(path))
    assert code == 1
    assert "FAIL" in out and "stream_rate: /camera/cam_side/image/compressed" in out and "no samples" in out


def test_json_output_lists_each_check(tmp_path):
    path, _ = build(tmp_path / "bad.mcap", "stale_camera")
    code, out = run("--json", "data", "gate", str(path))
    d = json.loads(out)
    assert code == 1 and d["passed"] is False and d["clean"] is False
    assert {c["name"]: c["status"] for c in d["checks"]} == {
        "stream_rate": "pass",
        "repeated_frames": "pass",
        "frame_age": "fail",
        "missing_fields": "pass",
        "timestamp_order": "pass",
        "warm_up": "pass",
    }


def test_a_session_id_is_found_through_the_index(tmp_path, home):
    path, _ = build(tmp_path / "bad.mcap", "frozen_camera")
    idx = Index(home / "index")
    built = idx.ingest(path, raw_log_key="bad.mcap")
    sid = built.session.id
    code, out = run("data", "gate", sid, "--raw-dir", str(tmp_path))
    assert code == 1 and "repeated_frames" in out
    code, out = run("data", "gate", "ses_nope")
    assert code == 2 and "no session" in out


def test_record_flags_the_failed_episode_invalid_in_the_index(tmp_path, home):
    path, (ep1, ep2) = build(tmp_path / "bad.mcap", "frozen_camera")
    idx = Index(home / "index")
    sid = idx.ingest(path, raw_log_key="bad.mcap").session.id
    code, _ = run("data", "gate", sid, "--raw-dir", str(tmp_path), "--record")
    assert code == 1
    flags = {e.id: set(e.validity_flags) for e in idx.episodes(sid)}
    assert "invalid" in flags[ep1] and "invalid" not in flags[ep2]


def test_a_recorded_exception_lets_the_session_through_as_excepted(tmp_path, home):
    path, _ = build(tmp_path / "bad.mcap", "stale_camera")
    assert run("data", "gate", str(path))[0] == 1
    code, out = run(
        "data",
        "except",
        str(path),
        "--check",
        "frame_age",
        "--whole-session",
        "--reason",
        "slow hub today",
        "--skipped-by",
        new_id("mem"),
    )
    assert code == 0 and "recorded exception exc_" in out
    code, out = run("data", "gate", str(path))
    assert code == 0 and "pass with exceptions" in out and "excepted by exc_" in out
    code, out = run("--json", "data", "gate", str(path))
    assert json.loads(out)["clean"] is False and len(json.loads(out)["exception_ids"]) == 1
    assert len(Platform().meta.all(CheckException)) == 1


def test_except_refuses_an_unknown_check(tmp_path):
    path, _ = build(tmp_path / "s.mcap")
    code, out = run(
        "data",
        "except",
        str(path),
        "--check",
        "vibes",
        "--whole-session",
        "--reason",
        "x",
        "--skipped-by",
        new_id("mem"),
    )
    assert code == 2 and "unknown check" in out


def test_exit_codes_hold_in_a_real_process(tmp_path, home):
    clean, _ = build(tmp_path / "clean.mcap")
    bad, _ = build(tmp_path / "bad.mcap", "reordered_joint")
    cmd = [sys.executable, "-c", "from rplat.cli import main; main()", "data", "gate"]
    env = {"RPLAT_HOME": str(home), "PATH": ""}
    a = subprocess.run([*cmd, str(clean)], capture_output=True, text=True, env=env)
    b = subprocess.run([*cmd, str(bad)], capture_output=True, text=True, env=env)
    assert a.returncode == 0 and "pass" in a.stdout
    assert b.returncode == 1 and "timestamp_order" in b.stdout
