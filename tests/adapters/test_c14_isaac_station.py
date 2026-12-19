"""C14 acceptance on the fake Isaac server: the sim6 task runs on the Isaac path with config changes only, its
results sit next to MuJoCo's for the same seeds and policy, a slow link never changes them, every command goes
through System 0, and a dropped link ends the episode with a named reason and leaves the arm held."""

import json
import threading

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rplat import assets
from rplat.cli import build_app
from rplat.data.session import SessionReader, applied_topic, joint_topic
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import load_wiring
from rplat.station.loop import FILE_INDEXED, StationBlocked, run_sim_session
from rplat.adapters.simulator import fake_isaac
from rplat.adapters.simulator.fake_isaac import fake_server
from rplat.adapters.simulator.isaac_lab import ENV

STATIONS = assets.HERE / "stations"
WS = snap.LOCAL_WORKSPACE_ID


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def run(platform, config, **kw):
    kw = {
        "episodes": 1,
        "episode_s": 1.0,
        "sim_time": True,
        "threaded": False,
        "seed": 0,
        "policy_name": "scripted",
        **kw,
    }
    return run_sim_session(platform, load_wiring(STATIONS / config), workspace_id=WS, allow_fakes=True, **kw)


def joints(path):
    rd = SessionReader(path)
    return [m.data["position"] for m in rd.messages([joint_topic("follower")])]


def applied(path):
    return [m.data["position"] for m in SessionReader(path).messages([applied_topic("follower")])]


# ---------------------------------------------------------------- config only


def test_the_isaac_station_is_the_sim6_station_config_with_its_name_and_robot_changed():
    base = yaml.safe_load((STATIONS / "sim6.yaml").read_text())
    isaac = yaml.safe_load((STATIONS / "sim6-isaac.yaml").read_text())
    changed = {k for k in set(base) | set(isaac) if base.get(k) != isaac.get(k)}
    assert changed == {"station", "robot"} and isaac["robot"] == "sim6_isaac"
    w = load_wiring(STATIONS / "sim6-isaac.yaml")
    assert (w.station, w.robot) == ("sim6-isaac", "sim6_isaac")


def test_same_seeds_same_policy_same_results_as_mujoco(tmp_path, monkeypatch):
    """Full scripted episodes, two seeds, on MuJoCo and on the Isaac path: the same outcomes, and the same joint
    trajectory tick for tick (the fake server's physics is MuJoCo's, behind the wire)."""
    p = Platform.ephemeral(tmp_path / "home")
    mj = run(p, "sim6.yaml", episodes=2, episode_s=12.0)
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        isaac = run(p, "sim6-isaac.yaml", episodes=2, episode_s=12.0)
    assert mj.stopped is None and isaac.stopped is None
    assert [e.outcome for e in mj.episodes] == [e.outcome for e in isaac.episodes] == ["success", "success"]
    assert [e.ticks for e in mj.episodes] == [e.ticks for e in isaac.episodes]
    assert joints(mj.path) == joints(isaac.path) and applied(mj.path) == applied(isaac.path)
    assert mj.station_id != isaac.station_id and isaac.file_state == FILE_INDEXED  # side by side, not mixed


def test_a_slow_link_slows_the_run_and_never_changes_it(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    out = []
    for delay in (0.0, 0.003):
        reset_stations()
        with fake_server(step_delay_s=delay) as srv:
            monkeypatch.setenv(ENV, srv.address)
            r = run(p, "sim6-isaac.yaml", seed=5)
        assert r.stopped is None
        out.append((joints(r.path), applied(r.path), [e.outcome for e in r.episodes]))
    assert out[0] == out[1]


def test_every_command_and_reset_goes_through_system0(tmp_path, monkeypatch):
    """The server stepped exactly once per write System 0 recorded, and was reset once per recorded scene reset."""
    p = Platform.ephemeral(tmp_path / "home")
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        resets = []
        real_reset = srv.backend.reset
        srv.backend.reset = lambda *a: (resets.append(a), real_reset(*a))[1]
        r = run(p, "sim6-isaac.yaml", episodes=2, episode_s=0.5)
        steps = srv.backend.steps
        builds = [e for e in srv.events if e["event"] == "built"]
    assert r.stopped is None
    n_applied = len(applied(r.path))
    events = SessionReader(r.path).events()
    scene_resets = [e for e in events if e["type"] == "scene_reset"]
    assert steps == n_applied > 0
    # one reset per connection (enrolment, the health check, the run: each puts the cell where its mirror stands)
    # plus one per scene reset System 0 recorded; nothing else moved the cell
    assert len(scene_resets) == 2 and len(resets) == len(builds) + len(scene_resets)
    assert all(list(a[0]) == list(resets[0][0]) for a in resets[: len(builds)])


def test_a_dropped_link_ends_the_episode_with_a_named_reason_and_leaves_the_arm_held(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    with fake_server(drop_at_tick=40) as srv:
        monkeypatch.setenv(ENV, srv.address)
        r = run(p, "sim6-isaac.yaml", episodes=3, episode_s=2.0)
        for _ in range(200):
            if srv.held:
                break
            threading.Event().wait(0.01)
        held, steps, tick = srv.held, srv.backend.steps, srv.tick
        ctrl = srv.backend.arm.data.ctrl.copy()
    assert r.stopped and r.stopped.startswith("IsaacLinkLost: the link to the Isaac server") and "is lost" in r.stopped
    assert not r.episodes  # the episode in flight ended aborted; none finished
    # the step that failed may have reached the server (a reply lost on the way back looks the same), so the
    # platform's rule for any write that raised holds: the file names the gap and is left for recover_unsealed
    assert r.file_state.startswith("recording failed: never indexed")
    # held: the server stopped at the drop, its targets are the last ones System 0 wrote
    assert held and "tick 40" in held and steps == tick == 40
    last = np.asarray(applied(r.path)[-1])
    assert np.array_equal(ctrl, last)
    ev = SessionReader(r.path).events()
    latch = [e for e in ev if e["type"] == "stop_latch"]
    assert len(latch) == 1 and latch[0]["data"]["reason"].startswith("write failed: IsaacLinkLost: the link to the")
    assert [e["data"]["reason"] for e in ev if e["type"] == "episode_end"] == ["aborted"]
    gap = [e for e in ev if e["type"] == "record_failed"]
    assert gap and gap[0]["data"]["part"] == "applied_unrecorded" and "41 arm commands" in gap[0]["data"]["error"]


def test_a_server_that_goes_wrong_mid_run_stops_it_by_name_never_as_a_crash(tmp_path, monkeypatch):
    """A state off by a tick (the server stepped twice, or lost one) is a safety stop like a dropped link: System 0
    holds, the run ends with the reason, nothing is raised past it."""
    p = Platform.ephemeral(tmp_path / "home")
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        real = srv.state
        monkeypatch.setattr(srv, "state", lambda: {**real(), "tick": real()["tick"] + (real()["tick"] >= 25)})
        r = run(p, "sim6-isaac.yaml", episodes=2, episode_s=2.0)
    assert r.stopped and r.stopped.startswith("IsaacCellFault: the Isaac server is at tick 26, the station expected 25")
    latch = [e for e in SessionReader(r.path).events() if e["type"] == "stop_latch"]
    assert len(latch) == 1 and "IsaacCellFault" in latch[0]["data"]["reason"]


def test_an_engine_that_changes_after_enrolment_blocks_the_station(tmp_path, monkeypatch):
    """The snapshot names the engine that served the arm: a station enrolled on one is blocked on another."""
    p = Platform.ephemeral(tmp_path / "home")
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        assert run(p, "sim6-isaac.yaml", episode_s=0.3).stopped is None
        monkeypatch.setattr(fake_isaac, "VERSION", "2")
        reset_stations()
        with pytest.raises(StationBlocked, match="differs from its enrolled snapshot: follower: params changed"):
            run(p, "sim6-isaac.yaml", episode_s=0.3)


# ---------------------------------------------------------------- the command line


@pytest.fixture
def cli_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_rplat_run_on_the_isaac_station_by_config(cli_home, monkeypatch):
    with fake_server() as srv:
        monkeypatch.setenv(ENV, srv.address)
        r = CliRunner().invoke(
            build_app(),
            [
                "run",
                "--station",
                "sim6",
                "--config",
                str(STATIONS / "sim6-isaac.yaml"),
                "--policy",
                "scripted",
                "-n",
                "2",
                "--episode-s",
                "0.3",
                "--sim-time",
                "--json",
            ],
        )
    assert r.exit_code == 0, r.output
    out = json.loads(r.output)
    assert len(out["episodes"]) == 2 and all(e["end_reason"] == "finished" for e in out["episodes"])


def test_rplat_run_without_a_server_address_names_it(cli_home, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    r = CliRunner().invoke(
        build_app(),
        [
            "run",
            "--station",
            "sim6",
            "--config",
            str(STATIONS / "sim6-isaac.yaml"),
            "--policy",
            "scripted",
            "--sim-time",
        ],
    )
    assert r.exit_code == 2 and ENV in r.output
    assert not list((cli_home / "home").rglob("*.mcap"))


def test_rplat_run_with_no_server_listening_names_where_it_looked(cli_home, monkeypatch, tmp_path):
    monkeypatch.setenv(ENV, f"unix://{tmp_path}/none.sock")
    r = CliRunner().invoke(
        build_app(),
        [
            "run",
            "--station",
            "sim6",
            "--config",
            str(STATIONS / "sim6-isaac.yaml"),
            "--policy",
            "scripted",
            "--sim-time",
        ],
    )
    assert r.exit_code == 2 and "cannot reach the Isaac server at unix://" in r.output
    assert not list((cli_home / "home").rglob("*.mcap"))


def test_rplat_run_reports_a_dropped_link_and_exits_1(cli_home, monkeypatch):
    with fake_server(drop_at_tick=20) as srv:
        monkeypatch.setenv(ENV, srv.address)
        r = CliRunner().invoke(
            build_app(),
            [
                "run",
                "--station",
                "sim6",
                "--config",
                str(STATIONS / "sim6-isaac.yaml"),
                "--policy",
                "scripted",
                "-n",
                "2",
                "--episode-s",
                "1",
                "--sim-time",
            ],
        )
    assert r.exit_code == 1, r.output
    assert "stopped: IsaacLinkLost: the link to the Isaac server" in r.output
