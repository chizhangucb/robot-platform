"""Lesson (B01): moving the loop to another arm, or the policy behind a server, is a config change, never a code
change. The station config names the arm (``robot: sim7``), the policy runtime config names where the policy runs
(``adapter: http``); the platform code outside the adapters names neither, and the same run code runs both.

Runs here put the fake policy server on 127.0.0.1 (TCP), as ``rplat demo --policy http`` does.
"""

import ast
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

import rplat
from rplat import assets, slots
from rplat.cli.demo import config_file, demo_wiring
from rplat.data.session import SessionReader, control_topic
from rplat.platform import Platform
from rplat.schema import Event
from rplat.station import snapshot as snap
from rplat.station.discovery import ConfigError, SimWiring, check_policy_runtime, load_wiring
from rplat.station.loop import run_sim_session

SRC = Path(rplat.__file__).resolve().parent
SECOND = {"sim7", "http", "fake_remote"}  # the second arm and the second policy runtime, by name
HTTP_OK = {"agent/serving.py", "cli/agent_serve.py"}
MODULES = {"rplat.adapters.robot.sim7", "rplat.adapters.policy.http", "rplat.adapters.policy.fake_remote"}
local = pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])


def platform_modules():
    for p in sorted(SRC.rglob("*.py")):
        rel = p.relative_to(SRC).as_posix()
        if not rel.startswith(("adapters/", "assets/")):
            yield rel, ast.parse(p.read_text(encoding="utf-8"))


def test_no_platform_code_names_the_second_arm_or_policy_runtime():
    found = []
    for rel, tree in platform_modules():
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value in SECOND - {"http"}:
                found.append(f"{rel}:{n.lineno} {n.value!r}")
            # "http" that is not the policy runtime: an ASGI scope type (api/, the agent server's request count) or
            # the agent server's MCP transport name (C06)
            if isinstance(n, ast.Constant) and n.value == "http" and not rel.startswith("api/") and rel not in HTTP_OK:
                found.append(f"{rel}:{n.lineno} {n.value!r}")
            if isinstance(n, ast.ImportFrom) and (n.module or "") in MODULES:
                found.append(f"{rel}:{n.lineno} imports {n.module}")
            if isinstance(n, ast.Import) and any(a.name in MODULES for a in n.names):
                found.append(f"{rel}:{n.lineno} imports {[a.name for a in n.names]}")
    assert not found, "platform code names an adapter it should read from config: " + "; ".join(found)


def test_the_two_station_configs_differ_only_in_the_arm():
    six, seven = load_wiring(config_file("sim6", "stations")), load_wiring(config_file("sim7", "stations"))
    assert (six.station, six.robot, seven.station, seven.robot) == ("sim6", "sim6", "sim7", "sim7")
    assert dataclasses.replace(seven, station="sim6", robot="sim6") == six
    local_cfg = yaml.safe_load(config_file("local", "policies").read_text())
    assert local_cfg == {} and check_policy_runtime(local_cfg) == {}
    _, used = demo_wiring("sim7", "http")
    assert set(used) == {"station", "policy"} and all(len(u["sha256"]) == 64 for u in used.values())


def test_the_arm_comes_from_the_config():
    sim7 = slots.adapters("robot")["sim7"]
    w, _ = demo_wiring("sim7", None)
    assert w.robot == "sim7" and w.policy == {}
    robot = sim7(role="follower")
    order = robot.equipment().joint_order
    assert len(order) == 7 and order[3] == "follower/forearm_roll" and len(robot.home_pose) == 7
    assert robot.devices()[0]["asset_pins"] == sim7.asset_pins() != slots.adapters("robot")["sim6"].asset_pins()
    assert assets.HERE.joinpath("sim7", "sim7_cell.xml").is_file()


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"adapter": "nope"}, "must name a policy adapter"),
        ({"adapter": "bc_mlp"}, "has no host"),
        ({"adapter": "http"}, "exactly one of url"),
        ({"adapter": "http", "url": "http://127.0.0.1:1", "serve": "fake_remote"}, "exactly one of url"),
        ({"adapter": "http", "serve": "something_else"}, "serve must be fake_remote"),
        ({"adapter": "http", "url": "ftp://x:1"}, "url"),
        ({"adapter": "http", "serve": "fake_remote", "timeout_s": 0}, "timeout_s"),
        ({"adapter": "http", "serve": "fake_remote", "timeout_s": float("nan")}, "timeout_s"),
        ({"adapter": "http", "serve": "fake_remote", "retries": 3}, "unknown keys"),
        ({"adapter": "http", "serve": "fake_remote", "server_version": ""}, "server_version"),
        (["http"], "must be a mapping"),
        ("http", "must be a mapping"),
    ],
)
def test_a_policy_runtime_config_that_does_not_check_is_refused(bad, match):
    with pytest.raises(ConfigError, match=match):
        check_policy_runtime(bad)


def test_a_station_config_naming_an_unknown_arm_or_runtime_is_refused(tmp_path):
    for body, match in (("robot: sim9\n", "sim9"), ("robot: ''\n", "robot"), ("policy: {adapter: http}\n", "url")):
        f = tmp_path / "station.yaml"
        f.write_text("station: s\n" + body)
        with pytest.raises((ConfigError, KeyError, ValueError), match=match):
            w = load_wiring(f)
            from rplat.station.discovery import SimStation

            SimStation(w, allow_fakes=True)


def _run(tmp_path, wiring, **kw):
    p = Platform.ephemeral(tmp_path / "home")
    r = run_sim_session(
        p,
        wiring,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        episodes=2,
        episode_s=0.4,
        sim_time=True,
        threaded=False,
        policy_name="scripted",
        **kw,
    )
    return p, r


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_session_on_the_seven_joint_arm_with_the_policy_behind_a_server_runs(tmp_path):
    wiring, _ = demo_wiring("sim7", "http")
    wiring = dataclasses.replace(wiring, control_hz=50.0)
    p, r = _run(tmp_path, wiring)
    assert r.stopped is None and [e.end_reason for e in r.episodes] == ["finished", "finished"]
    rd = SessionReader(r.path)
    rows = [m.data for m in rd.messages([control_topic("follower")])]
    assert rows
    chunks = list(rd.messages(["/policy/chunk"]))
    assert chunks and all(len(c.data["names"]) == 7 for c in chunks)
    assert any("forearm_roll" in n for n in chunks[0].data["names"])
    sel = [e for e in p.meta.find(Event, type="policy_selected") if e.data["session_id"] == r.session_id]
    runs = sel[0].data["runs"]
    assert runs["adapter"] == "http" and runs["served_by"] == "fake_remote" and runs["url"].startswith("http://127.")
    assert runs["p99_ms"] < 10.0 and runs["calls"] > 0
    s = snap.current_snapshot(p.meta, snap.ensure_station(p.meta, "sim7", snap.LOCAL_WORKSPACE_ID))
    assert len(s.safety_profile["start_pose"]) == 7


def test_the_same_session_in_process_records_where_the_policy_ran(tmp_path):
    p, r = _run(tmp_path, SimWiring(control_hz=50.0, station="sim7", robot="sim7"))
    assert r.stopped is None
    sel = [e for e in p.meta.find(Event, type="policy_selected") if e.data["session_id"] == r.session_id]
    assert sel[0].data["runs"] == {"adapter": "in_process"}


def test_a_fake_policy_server_needs_allow_fakes(tmp_path):
    wiring, _ = demo_wiring("sim6", "http")
    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(Exception, match="fake"):
        run_sim_session(
            p,
            dataclasses.replace(wiring, control_hz=50.0),
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=False,
            episodes=1,
            episode_s=0.2,
            sim_time=True,
            threaded=False,
            policy_name="scripted",
        )


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_server_that_does_not_serve_the_checkpoint_stops_the_run_before_anything_moves(tmp_path, monkeypatch):
    from rplat.adapters.policy import fake_remote

    real = fake_remote.info_for
    monkeypatch.setattr(
        fake_remote,
        "info_for",
        lambda *a, **k: {
            **real(*a, **k),
            "observation_spec": [
                {"key": "follower/joint_states", "kind": "joint_state", "role": "follower", "shape": [7], "history": 3}
            ],
        },
    )
    wiring, _ = demo_wiring("sim7", "http")
    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(Exception, match="observation spec"):
        run_sim_session(
            p,
            dataclasses.replace(wiring, control_hz=50.0),
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            episodes=1,
            episode_s=0.2,
            sim_time=True,
            threaded=False,
            policy_name="scripted",
        )
    assert not p.meta.find(Event, type="policy_selected")


def test_the_demo_refuses_a_config_it_cannot_find(tmp_path):
    from rplat.cli import build_app

    for args, match in (
        (["--station", "sim9"], "no bundled station config 'sim9'"),
        (["--policy", "grpc"], "no bundled policy config 'grpc'"),
        (["--station", str(tmp_path / "missing.yaml")], "is not a file"),
    ):
        r = CliRunner().invoke(build_app(), ["demo", "--home", str(tmp_path / "h"), *args])
        assert r.exit_code == 2 and match in r.output, r.output


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_demo_runs_on_sim7_with_the_policy_behind_a_server(tmp_path, monkeypatch):
    from rplat.cli import build_app

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "config-home"))
    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN", "RPLAT_ALLOW_FAKES"):
        monkeypatch.delenv(k, raising=False)
    r = CliRunner().invoke(
        build_app(),
        [
            "demo",
            "--home",
            str(tmp_path / "demo"),
            "--station",
            "sim7",
            "--policy",
            "http",
            "--start-episodes",
            "2",
            "--episodes",
            "2",
            "--pairs",
            "2",
            "--json",
        ],
    )
    assert r.exit_code in (0, 1), r.output  # 1: the round ran and did not promote (too few pairs to confirm)
    data = json.loads(r.stdout)
    assert data["round"]["status"] in ("promoted", "not_promoted"), data["round"]
    assert data["station"] == "sim7" and data["robot"] == "sim7"
    assert data["config"]["policy"]["file"].endswith("policies/http.yaml")
    runs = data["policy_runs"]
    assert runs and all(x["adapter"] == "http" for x in runs)
    assert np.max([x["p99_ms"] for x in runs]) < 10.0
    assert data["round"]["station"] == "sim7"


@pytest.fixture
def closes(monkeypatch):
    """Every fake policy server this test starts, and whether it was closed."""
    from rplat.adapters.policy import fake_remote

    started, real_start, real_close = [], fake_remote.FakeRemoteServer.start, fake_remote.FakeRemoteServer.close

    def start(self):
        started.append(self)
        self.closed_by_run = False
        return real_start(self)

    def close(self):
        self.closed_by_run = True
        return real_close(self)

    monkeypatch.setattr(fake_remote.FakeRemoteServer, "start", start)
    monkeypatch.setattr(fake_remote.FakeRemoteServer, "close", close)
    return started


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_policy_server_is_closed_when_the_run_ends(tmp_path, closes):
    wiring, _ = demo_wiring("sim7", "http")
    _run(tmp_path, dataclasses.replace(wiring, control_hz=50.0))
    assert len(closes) == 1 and closes[0].closed_by_run


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_policy_server_is_closed_when_setup_fails_after_it_started(tmp_path, closes, monkeypatch):
    import rplat.data.session as session

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(session, "SessionWriter", broken)
    wiring, _ = demo_wiring("sim7", "http")
    with pytest.raises(OSError, match="disk full"):
        _run(tmp_path, dataclasses.replace(wiring, control_hz=50.0))
    assert len(closes) == 1 and closes[0].closed_by_run


def test_the_config_hash_names_the_bytes_that_were_read(tmp_path, monkeypatch):
    """A config file replaced while the demo reads it: the wiring and the reported sha256 come from one read."""
    import hashlib

    station, policy = tmp_path / "station.yaml", tmp_path / "policy.yaml"
    station.write_text("station: sim7\nrobot: sim7\n")
    policy.write_text("adapter: http\nserve: fake_remote\n")
    later = {station: b"station: sim6\nrobot: sim6\n", policy: b"adapter: http\nurl: http://127.0.0.1:9\n"}
    reads: dict = {}
    real_bytes, real_text = Path.read_bytes, Path.read_text

    def swap(self):
        reads[self] = reads.get(self, 0) + 1
        return later[self] if self in later and reads[self] > 1 else real_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", swap)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: swap(self).decode(k.get("encoding") or "utf-8"))
    wiring, used = demo_wiring(str(station), str(policy))
    monkeypatch.setattr(Path, "read_bytes", real_bytes)
    monkeypatch.setattr(Path, "read_text", real_text)
    first = {station: b"station: sim7\nrobot: sim7\n", policy: b"adapter: http\nserve: fake_remote\n"}
    if wiring.robot == "sim7":
        assert used["station"]["sha256"] == hashlib.sha256(first[station]).hexdigest()
    else:
        assert used["station"]["sha256"] == hashlib.sha256(later[station]).hexdigest()
    if wiring.policy.get("serve") == "fake_remote":
        assert used["policy"]["sha256"] == hashlib.sha256(first[policy]).hexdigest()
    else:
        assert used["policy"]["sha256"] == hashlib.sha256(later[policy]).hexdigest()
