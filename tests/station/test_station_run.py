"""A whole run: station check, limits from the snapshot's safety profile, episodes, the session indexed and stored."""
import json

import pytest
from typer.testing import CliRunner

from rplat.adapters.robot.sim6 import HOME
from rplat.cli import build_app
from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.safety import SPENT, reset_stations
from rplat.schema import Checkpoint, Episode, Session, Task
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.executor import LoadRefused
from rplat.station.limits import ProfileError, limits_from_profile
from rplat.station.loop import StationBlocked, run_sim_session


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def go(platform, wiring=None, **kw):
    kw = {"episodes": 2, "episode_s": 0.5, "sim_time": True, "threaded": False, **kw}
    if "checkpoint_id" not in kw:
        kw.setdefault("policy_name", "scripted")
    return run_sim_session(platform, wiring or SimWiring(control_hz=50.0), workspace_id=snap.LOCAL_WORKSPACE_ID,
                           allow_fakes=True, **kw)


def test_a_run_records_one_session_with_its_snapshot_and_indexes_it(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    r = go(p)
    assert r.enrolled and r.stopped is None and len(r.episodes) == 2
    assert all(e.end_reason == "finished" for e in r.episodes)
    rd = SessionReader(r.path)
    assert rd.meta.snapshot_id == r.snapshot_id and rd.meta.snapshot_digest == r.snapshot_digest
    ses = p.meta.get(Session, r.session_id)
    assert ses.snapshot_id == r.snapshot_id and ses.station_id == r.station_id
    eps = p.meta.find(Episode, session_id=r.session_id)
    assert sorted(e.id for e in eps) == sorted(e.episode_id for e in r.episodes)
    assert all(e.checkpoint_id == r.checkpoint_id for e in eps)
    # the station's own database holds its spent start tokens
    assert SPENT.store_problems(r.station_id) == []
    # jitter is stored in the file and read back from it
    assert r.jitter["ticks"] > 0 and r.jitter["rate_hz"] == 50.0


def test_limits_come_from_the_enrolled_snapshot(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    w = SimWiring(control_hz=50.0, safety={"max_speed": 0.4, "watchdog_s": 0.3})
    r = go(p, w, episodes=1)
    s = snap.current_snapshot(p.meta, snap.ensure_station(p.meta, "sim6", snap.LOCAL_WORKSPACE_ID))
    assert s.id == r.snapshot_id
    prof = s.safety_profile
    assert prof["watchdog_s"] == 0.3 and set(prof["max_speed"]) == {0.4}
    assert tuple(prof["start_pose"]) == tuple(HOME) and tuple(prof["safe_pose"]) == tuple(HOME)
    from rplat import slots

    lim = limits_from_profile(prof, slots.create("robot", "sim6").equipment())
    assert lim.watchdog_s == 0.3


def test_changed_safety_settings_block_the_run_until_enrolled_again(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    go(p, episodes=1)
    with pytest.raises(StationBlocked):
        go(p, SimWiring(control_hz=50.0, safety={"max_speed": 0.2}), episodes=1)


def test_a_snapshot_without_a_safety_profile_does_not_run(tmp_path):
    from rplat import slots

    with pytest.raises(ProfileError, match="enroll the station again"):
        limits_from_profile({}, slots.create("robot", "sim6").equipment())


def test_the_same_configuration_reuses_its_task_and_checkpoint(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    a, b = go(p, episodes=1), go(p, episodes=1)
    assert a.checkpoint_id == b.checkpoint_id and a.session_id != b.session_id
    assert len(p.meta.find(Task, key="ball_into_tray")) == 1
    assert len(p.meta.find(Checkpoint)) == 1
    c = go(p, episodes=1, steps_per_call=3)
    assert c.checkpoint_id != a.checkpoint_id


def test_only_the_scripted_policy_runs_today(tmp_path):
    with pytest.raises(LoadRefused, match="A10"):
        go(Platform.ephemeral(tmp_path / "home"), policy_name="pi0")


def test_the_a02_integrity_gate_passes_on_a_run(tmp_path):
    gate = pytest.importorskip("rplat.data.gate", reason="the A02 integrity gate is not merged yet")
    r = go(Platform.ephemeral(tmp_path / "home"))
    report = gate.gate_session(r.path)
    assert report.passed, report.render()


# ---------------------------------------------------------------- the command line


@pytest.fixture
def cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_rplat_run_records_a_session(cli_home, monkeypatch):
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    r = CliRunner().invoke(build_app(), ["run", "--station", "sim6", "--policy", "scripted", "--episodes", "2",
                                         "--episode-s", "0.3", "--json"])
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert len(out["episodes"]) == 2 and out["snapshot_id"].startswith("snap_")
    assert all(e["end_reason"] == "finished" for e in out["episodes"])
    assert (cli_home / "home" / "sessions" / f"{out['session_id']}.mcap").exists()


def test_rplat_run_needs_fakes_allowed_for_a_simulated_station(cli_home, monkeypatch):
    monkeypatch.delenv("RPLAT_ALLOW_FAKES", raising=False)
    r = CliRunner().invoke(build_app(), ["run", "--station", "sim6", "--policy", "scripted"])
    assert r.exit_code == 2 and "fake" in r.output
    assert not (cli_home / "home" / "sessions").exists()


def test_rplat_run_refuses_an_unknown_policy(cli_home, monkeypatch):
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    r = CliRunner().invoke(build_app(), ["run", "--station", "sim6", "--policy", "pi0"])
    assert r.exit_code == 2 and "A10" in r.output


def test_station_config_safety_settings_are_checked(tmp_path):
    from rplat.config import ConfigError
    from rplat.station.discovery import load_wiring

    ok = tmp_path / "ok.yaml"
    ok.write_text("control_hz: 50\nsafety: {max_speed: 0.4, start_pose_tol: 0.1}\n")
    assert dict(load_wiring(ok).safety) == {"max_speed": 0.4, "start_pose_tol": 0.1}
    bad = tmp_path / "bad.yaml"
    bad.write_text("safety: {max_torque: 3}\n")
    with pytest.raises(ConfigError, match="max_torque"):
        load_wiring(bad)
