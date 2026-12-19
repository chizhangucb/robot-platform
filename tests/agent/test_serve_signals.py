"""`rplat agent serve` as a real process under real stop signals (C06 round 1, items 2 to 5).

Each test starts the server on a throwaway home, sends SIGINT or SIGTERM, and reads what it left: its exit code,
the answer to a run that was going, the session file (sealed whole, its ``stop_latch`` before its ``episode_end``)
and the serve and call events. HTTP binds 127.0.0.1 on a free port in 20300 to 20399.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

RUN = {
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {"name": "run_skill_v1", "arguments": {"skill": "sweep"}},
}
EXIT = {"SIGINT": 130, "SIGTERM": 143}


def _rplat() -> list[str]:
    exe = shutil.which("rplat", path=str(Path(sys.executable).parent))
    return [exe] if exe else [sys.executable, "-c", "from rplat.cli import main; main()"]


@pytest.fixture
def env(tmp_path):
    e = {
        k: v
        for k, v in os.environ.items()
        if k not in ("ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "RPLAT_LOCAL_VLM_URL", "RPLAT_AGENT_KEY")
    }
    e.update(RPLAT_HOME=str(tmp_path / "home"), RPLAT_ALLOW_FAKES="1", RPLAT_NO_GL="1")
    return e


@pytest.fixture
def key(env):
    out = subprocess.run(
        [*_rplat(), "agent", "key", "add", "--station", "sim6", "--level", "R2", "--json"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    return json.loads(out.stdout)["key"]


def _free_port() -> int:
    for port in range(20300 + (os.getpid() % 50), 20400):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 20300 to 20399")


def _serve(env, transport: str, *extra: str) -> subprocess.Popen:
    return subprocess.Popen(
        [*_rplat(), "agent", "serve", "--station", "sim6", "--transport", transport, "--episode-s", "8", *extra],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )


def _stdio(env, key) -> subprocess.Popen:
    p = _serve({**env, "RPLAT_AGENT_KEY": key}, "stdio")
    _send(
        p,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
    )
    assert json.loads(p.stdout.readline())["id"] == 1
    _send(p, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    return p


def _send(p, msg) -> None:
    p.stdin.write((json.dumps(msg) + "\n").encode())
    p.stdin.flush()


def _moving(env, deadline_s: float = 60.0) -> None:
    """Wait until a run's session file is being written (the arm is moving)."""
    d = Path(env["RPLAT_HOME"]) / "sessions"
    t0 = time.monotonic()
    while time.monotonic() - t0 < deadline_s:
        files = list(d.glob("*.mcap")) if d.is_dir() else []
        if files and files[0].stat().st_size > 20_000:
            return
        time.sleep(0.02)
    raise AssertionError("no run started moving")


def _stop(p, signame: str, wait_s: float = 30.0) -> int:
    p.send_signal(getattr(signal, signame))
    try:
        return p.wait(wait_s)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
        raise AssertionError(f"the server did not stop within {wait_s} s of {signame}") from None


def _events(env, type_: str) -> list[dict]:
    code = (
        "import json,sys; from rplat.config import Config; from rplat.platform import Platform; "
        "from rplat.schema import Event; m = Platform(Config.load()).meta; "
        f"print(json.dumps([e.model_dump(mode='json')['data'] for e in m.find(Event, type={type_!r})]))"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True, timeout=120)
    return json.loads(out.stdout)


def _session_ok(env, session_id: str) -> None:
    from rplat.data.session import SessionReader
    from rplat.station.loop import recording_problem

    path = Path(env["RPLAT_HOME"]) / "sessions" / f"{session_id}.mcap"
    evs = sorted(
        (e for e in SessionReader(path).events() if e["topic"] == "/session/events"), key=lambda e: e["sequence"]
    )
    types = [e["type"] for e in evs]
    assert "stop_latch" in types and types.index("stop_latch") < types.index("episode_end"), types
    assert recording_problem(path) is None


@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM"])
def test_an_idle_stdio_server_stops_on_the_signal(env, key, signame):
    p = _stdio(env, key)
    time.sleep(0.3)
    assert _stop(p, signame, wait_s=10) == EXIT[signame]
    stopped = _events(env, "agent_serve_stopped")
    assert stopped and stopped[-1]["signal"] == signame


@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM"])
def test_a_stdio_run_is_stopped_answered_and_sealed_then_the_server_exits(env, key, signame):
    p = _stdio(env, key)
    _send(p, RUN)
    _moving(env)
    code = _stop(p, signame)
    lines = [json.loads(x) for x in p.stdout.read().splitlines() if x.strip()]
    assert code == EXIT[signame]
    [answer] = [m for m in lines if m.get("id") == 2]
    got = answer["result"]["structuredContent"]
    assert got["stopped"] and signame in got["stopped"] and got["episode_id"] and not got["completed"]
    _session_ok(env, got["session_id"])
    ends = _events(env, "agent_call_end")
    assert [e["session_id"] for e in ends if e["tool"] == "run_skill_v1"] == [got["session_id"]]
    assert _events(env, "agent_serve_stopped")[-1]["signal"] == signame


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
@pytest.mark.parametrize("signame", ["SIGINT", "SIGTERM"])
def test_an_http_run_is_stopped_answered_and_sealed_then_the_server_exits(env, key, signame):
    import anyio
    import httpx
    from mcp import Client
    from mcp.client.streamable_http import streamable_http_client

    port = _free_port()
    p = _serve(env, "http", "--port", str(port))
    for _ in range(600):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    got: dict = {}

    def client() -> None:
        async def go():
            hc = httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=60)
            async with Client(
                streamable_http_client(f"http://127.0.0.1:{port}/mcp", http_client=hc), read_timeout_seconds=60
            ) as c:
                r = await c.call_tool("run_skill_v1", {"skill": "sweep"})
                got["r"] = r.structured_content

        try:
            anyio.run(go)
        except BaseException as e:  # noqa: BLE001 (the client may see the server go after its answer)
            got.setdefault("exc", repr(e))

    th = threading.Thread(target=client, daemon=True)
    th.start()
    _moving(env)
    code = _stop(p, signame)
    th.join(30)
    assert code == EXIT[signame]
    assert "r" in got, got  # the run that was going was answered before the server closed
    assert got["r"]["stopped"] and signame in got["r"]["stopped"] and got["r"]["episode_id"]
    _session_ok(env, got["r"]["session_id"])
    assert _events(env, "agent_serve_stopped")[-1]["signal"] == signame


def test_a_call_with_args_that_are_not_an_object_is_logged_over_stdio(env, key):
    p = _stdio(env, key)
    _send(
        p, {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "run_task_v1", "arguments": [1, 2]}}
    )
    reply = json.loads(p.stdout.readline())
    assert reply["id"] == 5 and ("error" in reply or reply["result"].get("isError"))
    _stop(p, "SIGTERM", wait_s=10)
    starts, ends = _events(env, "agent_call"), _events(env, "agent_call_end")
    assert [s["tool"] for s in starts] == ["run_task_v1"] and [e["outcome"] for e in ends] == ["refused"]
    assert "object" in ends[0]["reason"]


def test_serve_takes_json_and_says_its_status_as_json_on_stderr(env, key):
    """``--json``: the serving and stopped lines are JSON on stderr; stdout stays the protocol (nothing else on it)."""
    p = _serve({**env, "RPLAT_AGENT_KEY": key}, "stdio", "--json")
    _send(
        p,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
    )
    assert json.loads(p.stdout.readline())["id"] == 1
    assert _stop(p, "SIGTERM", wait_s=10) == 143
    assert p.stdout.read() == b""
    lines = [json.loads(line) for line in p.stderr.read().decode().splitlines() if line.startswith("{")]
    assert lines[0]["serving"] == "sim6" and lines[0]["transport"] == "stdio" and lines[0]["where"] == "stdio"
    assert lines[-1] == {"stopped": "SIGTERM", "exit": 143}
