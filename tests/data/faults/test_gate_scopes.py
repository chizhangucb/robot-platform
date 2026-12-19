"""Review round 1 of the gate: still scenes, runs across episodes, per-episode age, exception scope."""

import json
import re

import pytest
from gate_faults import build
from typer.testing import CliRunner

from rplat import slots
from rplat.cli import build_app
from rplat.data.gate import gate_session
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.schema import CheckException, Episode, new_id

runner = CliRunner()


def cli(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def episodes_of(report, ids):
    return [
        Episode(
            id=e,
            workspace_id=report.workspace_id,
            session_id=report.session_id,
            station_id=report.station_id,
            index=i,
            num_frames=90,
            source="sim",
        )
        for i, e in enumerate(ids)
    ]


def exc_for(report, check, **scope):
    return CheckException(workspace_id=report.workspace_id, check=check, skipped_by=new_id("mem"), reason="x", **scope)


# 1. a still scene is not a frozen camera


def test_an_idle_arm_and_an_unchanging_scene_pass(tmp_path):
    path, _ = build(tmp_path / "static.mcap", "static_scene")
    r = gate_session(path)
    assert r.passed and r.clean, r.render()


# 2. a repeated run is blamed on every episode it overlaps


def test_a_frozen_camera_across_two_episodes_fails_both(tmp_path):
    path, ids = build(tmp_path / "both.mcap", "frozen_camera_both")
    r = gate_session(path)
    assert [bool(r.failed_for(e)) for e in ids] == [True, True]
    assert {f.episode_id for f in r.failed[0].findings} == set(ids)
    out = slots.create("pipeline_step", "integrity").run(episodes_of(r, ids), {"sessions": {r.session_id: str(path)}})
    assert out.kept == () and set(out.dropped) == set(ids)


# 3. one stale episode among many is not averaged away


def test_one_stale_episode_among_twenty_five_fails(tmp_path):
    path, ids = build(tmp_path / "stale.mcap", "stale_last", episodes=25)
    r = gate_session(path)
    assert [c.name for c in r.failed] == ["frame_age"]
    assert {f.episode_id for f in r.failed[0].findings} == {ids[-1]}
    assert not r.failed_for(ids[0]) and r.failed_for(ids[-1])


# 4. an episode exception covers that episode only


def test_an_exception_for_a_healthy_episode_does_not_excuse_the_faulty_one(tmp_path):
    path, (e1, e2) = build(tmp_path / "one.mcap", "frozen_camera")  # only episode 1 is frozen
    bad = gate_session(path)
    healthy = exc_for(bad, "repeated_frames", session_id=bad.session_id, episode_id=e2)
    r = gate_session(path, exceptions=[healthy])
    assert not r.passed and r.failed_for(e1) and r.exception_ids == ()


def test_an_episode_exception_covers_its_episode_and_leaves_the_other_failing(tmp_path):
    path, (e1, e2) = build(tmp_path / "each.mcap", "frozen_camera_each")
    bad = gate_session(path)
    exc = exc_for(bad, "repeated_frames", session_id=bad.session_id, episode_id=e1)
    r = gate_session(path, exceptions=[exc])
    assert (
        not r.failed_for(e1) and r.failed_for(e2) and r.exceptions_for(e1) == (exc.id,) and r.exceptions_for(e2) == ()
    )
    out = slots.create("pipeline_step", "integrity").run(
        episodes_of(r, (e1, e2)), {"sessions": {r.session_id: str(path)}, "exceptions": [exc]}
    )
    assert out.kept == (e1,) and set(out.dropped) == {e2} and out.artifacts["excepted"] == {e1: (exc.id,)}


# 5. the step keeps the exceptions of a check that is partly covered


def test_the_step_lists_exceptions_when_a_check_is_partly_covered(tmp_path):
    path, (e1, e2) = build(tmp_path / "each.mcap", "frozen_camera_each")
    bad = gate_session(path)
    exc = exc_for(bad, "repeated_frames", episode_id=e1)
    r = gate_session(path, exceptions=[exc])
    assert [c.status for c in r.checks if c.name == "repeated_frames"] == ["fail"]  # partly covered: still a fail
    out = slots.create("pipeline_step", "integrity").run(
        episodes_of(r, (e1, e2)), {"sessions": {r.session_id: str(path)}, "exceptions": [exc]}
    )
    assert out.artifacts["excepted"] == {e1: (exc.id,)}


# 6. an exception for a check that did not fail is refused


def test_an_exception_for_a_passing_check_is_refused_and_nothing_is_recorded(tmp_path):
    path, _ = build(tmp_path / "clean.mcap")
    code, out = cli(
        "data",
        "except",
        str(path),
        "--check",
        "frame_age",
        "--whole-session",
        "--reason",
        "skip",
        "--skipped-by",
        new_id("mem"),
    )
    assert code == 2 and "did not fail" in out
    assert Platform().meta.all(CheckException) == []
    code, out = cli("--json", "data", "gate", str(path))
    assert code == 0 and json.loads(out)["clean"] is True and json.loads(out)["exception_ids"] == []


def test_an_exception_needs_an_explicit_scope_and_a_failed_finding_there(tmp_path):
    path, (e1, e2) = build(tmp_path / "one.mcap", "frozen_camera")
    who = ["--reason", "x", "--skipped-by", new_id("mem")]
    code, out = cli("data", "except", str(path), "--check", "repeated_frames", *who)
    assert code == 2 and "exactly one of" in out  # no default scope
    code, out = cli("data", "except", str(path), "--check", "repeated_frames", "--episode", e2, *who)
    assert code == 2 and "did not fail" in out  # episode 2 is healthy
    code, out = cli("data", "except", str(path), "--check", "repeated_frames", "--episode", e1, *who)
    assert code == 0 and Platform().meta.all(CheckException)[0].episode_id == e1
    code, out = cli("--json", "data", "gate", str(path))
    assert code == 0 and json.loads(out)["passed"] is True and json.loads(out)["clean"] is False


def test_record_flags_only_the_episodes_an_exception_covers(tmp_path, home):
    path, (e1, e2) = build(tmp_path / "each.mcap", "frozen_camera_each")
    idx = Index(home / "index")
    sid = idx.ingest(path, raw_log_key="each.mcap").session.id
    who = ["--reason", "x", "--skipped-by", new_id("mem")]
    assert cli("data", "except", str(path), "--check", "repeated_frames", "--episode", e1, *who)[0] == 0
    code, _ = cli("data", "gate", sid, "--raw-dir", str(tmp_path), "--record")
    assert code == 1
    flags = {e.id: set(e.validity_flags) for e in idx.episodes(sid)}
    assert flags[e1] == {"exception"} and flags[e2] == {"invalid"}
