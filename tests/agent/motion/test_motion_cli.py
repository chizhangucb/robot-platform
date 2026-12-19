"""`rplat motion submit/review/run/show`: exit codes, who may do what, and the live proof's shape (submit, review,
run; one byte changed; the retry refused with nothing moved)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from _helpers.agent_motion_kit import flip_one_byte, sessions, source
from typer.testing import CliRunner

from rplat.cli import build_app

runner = CliRunner()


def cli(*args, key=None):
    env = {"RPLAT_ALLOW_FAKES": "1", "RPLAT_AGENT_KEY": key}
    return runner.invoke(build_app(), list(args), env=env)


@pytest.fixture
def motion_file(tmp_path, enrolled):
    p = tmp_path / "motion.json"
    p.write_bytes(source(enrolled.start))
    return p


def test_submit_review_run_then_one_byte_changed_is_refused(platform, agent_key, motion_file, owner):
    r = cli("motion", "submit", str(motion_file), "--station", "sim6", "--json", key=agent_key)
    assert r.exit_code == 0, r.output
    sha = json.loads(r.output)["sha256"]
    r = cli("motion", "run", sha, "--station", "sim6", "--episode-s", "4")
    assert r.exit_code == 2 and "not reviewed" in r.output and "nothing moved" in r.output
    r = cli("motion", "review", sha)  # read only
    assert r.exit_code == 0 and "read only" in r.output and "approved by nobody" in r.output
    r = cli("motion", "review", sha, "--approve")
    assert r.exit_code == 0, r.output
    assert f"approved by {owner}" in r.output
    r = cli("motion", "run", sha, "--station", "sim6", "--episode-s", "4", "--json")
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert out["sha256"] == sha and out["approved_by"] == [owner] and out["steps"][0]["state"] == "ok"
    assert out["timing"]["wall_seconds"] > 0
    before = sessions(platform)
    flip_one_byte(platform, sha)
    r = cli("motion", "run", sha, "--station", "sim6", "--episode-s", "4")
    assert r.exit_code == 2 and "changed after it was submitted" in r.output and "nothing moved" in r.output
    assert sessions(platform) == before
    assert cli("motion", "show", sha).exit_code == 2


def test_submit_without_the_agents_key_is_refused(platform, motion_file):
    r = cli("motion", "submit", str(motion_file), "--station", "sim6")
    assert r.exit_code == 2 and "no agent key" in r.output


def test_a_shell_holding_an_agent_key_cannot_review(platform, agent_key, submit, owner):
    from rplat.agent.motion import EV_REVIEWED
    from rplat.schema import Event

    sha = submit()
    r = cli("motion", "review", sha, "--approve", key=agent_key)
    assert r.exit_code == 2 and "RPLAT_AGENT_KEY is set" in r.output
    assert not platform.meta.find(Event, type=EV_REVIEWED)


def test_review_takes_one_decision(platform, submit):
    r = cli("motion", "review", submit(), "--approve", "--reject")
    assert r.exit_code == 2 and "not both" in r.output


def test_run_on_another_station_than_the_config_names_is_refused(platform, approved):
    r = cli("motion", "run", approved, "--station", "sim7")
    assert r.exit_code == 2 and "not 'sim7'" in r.output


def test_a_fresh_process_dry_runs_clean(platform, agent_key, motion_file):
    """A cold process loads modules lazily: the dry run is warmed first, so no module loads while it is armed."""
    env = {**os.environ, "RPLAT_HOME": str(platform.home), "RPLAT_ALLOW_FAKES": "1", "RPLAT_AGENT_KEY": agent_key}
    r = subprocess.run(
        [
            sys.executable,
            "-c",
            "from rplat.cli import main; main()",
            "motion",
            "submit",
            str(motion_file),
            "--station",
            "sim6",
            "--json",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["dry_run"]["ok"]


def test_run_with_a_robot_the_station_is_not_enrolled_with_is_refused_cleanly(platform, approved, tmp_path):
    """Round 1 (live N2): a config naming ``so101_fakebus`` on sim6 passed every check and then raised a TypeError
    with a traceback and no record. Now: refused by name, exit 2, recorded, nothing started."""
    from _helpers.agent_motion_kit import refusals

    cfg = tmp_path / "fakebus.yaml"
    cfg.write_text("station: sim6\nrobot: so101_fakebus\n")
    r = cli("motion", "run", approved, "--station", "sim6", "--config", str(cfg), "--episode-s", "4")
    assert r.exit_code == 2 and (r.exception is None or isinstance(r.exception, SystemExit)), r.output
    assert (
        "refused: the station config's robot 'so101_fakebus' is not the arm station sim6 is enrolled with" in r.output
        and "nothing moved" in r.output
        and "Traceback" not in r.output
    )
    assert refusals(platform, "run") and sessions(platform) == []


def test_run_text_reports_clamped_rows_and_a_stopping_check():
    from rplat.cli.motion import _run_text

    r = {
        "sha256": "a" * 64,
        "approved_by": ["mem_1"],
        "session_id": "ses_1",
        "file_state": "sealed and indexed",
        "episode_id": "ep_1",
        "end_reason": "stop_latch",
        "completed": False,
        "steps": [{"skill": "agent_motion", "state": "stopped"}],
        "stopped": "Stopped: stop latch: x",
        "clamped_rows": 2,
        "stopped_by_check": {"stage": "running", "reason": "was rejected by ['mem_2']"},
    }
    text = _run_text(r)
    assert "System 0 clamped 2 of the motion's rows" in text
    assert "stopped by the check at running: was rejected by ['mem_2']" in text
