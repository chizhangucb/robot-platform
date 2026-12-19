"""Lesson (B03, generality): running a station's policy on an openpi or Isaac-GR00T server is a station config
change (``policy: {adapter: openpi | gr00t, url, keys, ...}``), never a code change, and no cloud is needed: the
same run code runs the scripted sim6 baseline behind either fake server, every chunk recorded with its timing and
the run with where its policy ran. A server that answers wrongly (a huge reply, the wrong shape, another call's
reply, no reply) stops the run before any chunk of its answer reaches the arm.

The fake servers (``tests/adapters/fake_servers``) speak the vendor wire formats over a unix socket (openpi) or an
ipc socket (GR00T); the suite blocks TCP.
"""

import ast
import contextlib
import re
from pathlib import Path

import pytest
from fake_servers.gr00t_server import FakeGr00tServer
from fake_servers.gr00t_server import SERVER_VERSION as GR00T_VERSION
from fake_servers.openpi_server import FakeOpenpiServer
from fake_servers.openpi_server import SERVER_VERSION as OPENPI_VERSION

import rplat
from rplat.adapters.policy._vendor import PROFILE, VendorPolicy
from rplat.adapters.policy.http import PROBE_CALLS, PROBE_WARMUP
from rplat.data.msgs import stamp_ns
from rplat.data.session import SessionReader, applied_topic
from rplat.platform import Platform
from rplat.schema import Event
from rplat.station import snapshot as snap
from rplat.station.discovery import ConfigError, SimWiring, check_policy_runtime
from rplat.station.loop import run_sim_session, scripted_policy

SRC = Path(rplat.__file__).resolve().parent
VENDOR_MODULES = {"rplat.adapters.policy.openpi", "rplat.adapters.policy.gr00t", "rplat.adapters.policy._vendor"}
STATE = "follower/joint_states"
CONFIG = {
    "openpi": {"keys": {STATE: "observation/state"}},
    "gr00t": {"keys": {STATE: "state.single_arm"}, "action_keys": [["single_arm", 5], ["gripper", 1]]},
}
VERSION = {"openpi": OPENPI_VERSION, "gr00t": GR00T_VERSION}


@contextlib.contextmanager
def serving(wire):
    """The station's scripted sim6 baseline behind the fake ``wire`` server, and the station's policy config."""
    policy = scripted_policy("follower", 30.0)
    cfg = CONFIG[wire]
    server = (
        FakeOpenpiServer(policy, cfg["keys"])
        if wire == "openpi"
        else FakeGr00tServer(policy, cfg["keys"], cfg["action_keys"])
    )
    with server:
        yield server, {"adapter": wire, "url": server.url, "timeout_s": 1.0, **cfg}


def _run(tmp_path, wiring, episodes=2, episode_s=0.4):
    p = Platform.ephemeral(tmp_path / "home")
    r = run_sim_session(
        p,
        wiring,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        episodes=episodes,
        episode_s=episode_s,
        sim_time=True,
        threaded=False,
        policy_name="scripted",
    )
    return p, r


def test_no_platform_code_imports_a_vendor_client():
    found = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("adapters/"):
            continue
        for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom) and (n.module or "") in VENDOR_MODULES:
                found.append(f"{rel}:{n.lineno}")
            if isinstance(n, ast.Import) and any(a.name in VENDOR_MODULES for a in n.names):
                found.append(f"{rel}:{n.lineno}")
    assert not found, f"platform code imports a vendor policy client: {found}"


@pytest.mark.parametrize("wire", ["openpi", "gr00t"])
def test_an_episode_on_sim6_against_each_vendor_server_completes(tmp_path, wire):
    with serving(wire) as (server, cfg):
        assert check_policy_runtime(cfg)["adapter"] == wire
        p, r = _run(tmp_path, SimWiring(control_hz=30.0, policy=cfg))
        calls = server.calls
    assert r.stopped is None and [e.end_reason for e in r.episodes] == ["finished", "finished"]
    assert calls > PROBE_CALLS + PROBE_WARMUP  # the host probe, then the episodes, all through the server
    chunks = [m.data for m in SessionReader(r.path).messages(["/policy/chunk"])]
    assert chunks
    for c in chunks:  # chunk timing and provenance filled
        assert c["dt"] == pytest.approx(1 / 30) and c["horizon"] == 10 and len(c["names"]) == 6
        assert c["checkpoint_id"] == r.checkpoint_id and c["policy_call_id"] and c["obs_topics"]
        assert stamp_ns(c["request_time"]) <= stamp_ns(c["response_time"])
    sel = [e for e in p.meta.find(Event, type="policy_selected") if e.data["session_id"] == r.session_id]
    runs = sel[0].data["runs"]
    assert runs["adapter"] == wire and runs["wire"] == wire and runs["profile"] == PROFILE
    assert runs["url"] == server.url and runs["served_by"] == "url" and runs["identity"] == server.identity
    assert runs["server_version"] == VERSION[wire] and runs["artifact_sha256"] is None
    assert runs["calls"] == PROBE_CALLS and runs["p99_ms"] < 1000 / 30 / 2
    assert re.fullmatch(r"[0-9a-f]{64}", runs["handshake_sha256"])  # the handshake the session checked, hashed


@pytest.mark.parametrize("wire", ["openpi", "gr00t"])
@pytest.mark.parametrize(
    "fault, error",
    [("huge", "ReplyTooLarge"), ("wrong_shape", "shape"), ("replay", "WrongReply"), ("stall", "RemoteTimeout")],
)
def test_a_hostile_server_stops_the_run_before_any_of_its_answer_reaches_the_arm(
    tmp_path, monkeypatch, wire, fault, error
):
    at = PROBE_CALLS + PROBE_WARMUP + 4  # an episode call, after the host probe
    accepted_after, real_infer = [], VendorPolicy.infer
    with serving(wire) as (server, cfg):

        def infer(self, inp):
            chunk = real_infer(self, inp)
            if server.calls >= at:
                accepted_after.append(chunk)
            return chunk

        monkeypatch.setattr(VendorPolicy, "infer", infer)
        server.fault, server.fault_at, server.stall_s = fault, at, 2.0
        p, r = _run(tmp_path, SimWiring(control_hz=30.0, policy=cfg), episodes=1, episode_s=2.0)
        assert server.fault_sent is not None, "the fault never happened"
    assert accepted_after == []
    assert r.stopped is not None and error in r.stopped, r.stopped
    applied = [m.data["position"] for m in SessionReader(r.path).messages([applied_topic("follower")])]
    assert applied and all(abs(float(x)) < 3.2 for row in applied for x in row)


@pytest.mark.parametrize(
    "cfg, match",
    [
        ({"adapter": "openpi", "keys": {STATE: "observation/state"}}, "url is required"),
        ({"adapter": "openpi", "url": "unix:///tmp/x.sock"}, "keys must map"),
        ({"adapter": "openpi", "url": "http://127.0.0.1:1", "keys": {STATE: "s"}}, "scheme must be ws or unix"),
        ({"adapter": "openpi", "url": "unix:///tmp/x.sock", "keys": {STATE: "s"}, "serve": "fake"}, "unknown keys"),
        ({"adapter": "gr00t", "url": "ipc:///tmp/x.sock", "keys": {STATE: "state.a"}}, "action_keys is required"),
        (
            {"adapter": "gr00t", "url": "ipc:///tmp/x.sock", "keys": {STATE: "state.a"}, "action_keys": [["a", 0]]},
            "width >= 1",
        ),
        (
            {"adapter": "gr00t", "url": "tcp://*:5555", "keys": {STATE: "state.a"}, "action_keys": [["a", 6]]},
            "tcp://host:port",
        ),
        (
            {
                "adapter": "gr00t",
                "url": "ipc:///tmp/x.sock",
                "keys": {STATE: "state.a"},
                "action_keys": [["a", 6]],
                "timeout_s": float("nan"),
            },
            "timeout_s",
        ),
    ],
)
def test_a_vendor_policy_config_that_does_not_check_is_refused_by_name(cfg, match):
    with pytest.raises(ConfigError, match=match):
        check_policy_runtime(cfg)
