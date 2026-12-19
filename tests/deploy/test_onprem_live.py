"""The on-prem stack for real (C11): compose up, no route out, the demo completes against the bundled services.

Opt-in, because it builds images and runs containers: ``RPLAT_DEPLOY_LIVE=1`` and the docker daemon, else skipped
with the unmet requirement named. Run with ``-s --force-enable-socket`` to see the proof lines.

1. Build, then time ``docker compose up -d --wait`` to every service healthy. Fails above 60 s (the plan's budget).
2. Health is 200 and another path 401 on the published port: the server started against Postgres and Garage.
   No secret value shows in ``docker compose config``, ``docker inspect`` of any container (environment, labels,
   command, mounts, health log), the containers' logs, or the images' config and layers. Counts only are printed.
3. Take the gateway, the only container on ``edge``, off it. Now every container is on the internal ``backend``
   network only. Show that the server, Postgres, the gateway and the station cannot reach the internet (no route to
   a public address, no DNS for a public name).
4. Run the demo station: a sim6 session synced into Postgres and Garage, then ``rplat agent verify``. Pass: exit 0,
   nothing differs, nothing unsynced. The server's Postgres holds the session.
5. ``docker compose down -v`` on this test's own project only, whatever happened.
"""

from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import time

import pytest
from deploy_kit import COMPOSE, fresh_secrets, write_env, write_secrets

BUDGET_S = 60.0
pytestmark = pytest.mark.skipif(
    os.environ.get("RPLAT_DEPLOY_LIVE") != "1",
    reason="env:RPLAT_DEPLOY_LIVE=1 not set (builds images and runs containers)",
)
#: a public address and a public name: neither may be reachable from inside the stack
PROBE = (
    "import socket, sys\n"
    "out = []\n"
    "try:\n"
    "    socket.getaddrinfo('example.com', 443); out.append('dns: resolved example.com')\n"
    "except OSError as e:\n"
    "    out.append(f'dns: no ({type(e).__name__}: {e})')\n"
    "try:\n"
    "    socket.create_connection(('1.1.1.1', 443), timeout=3).close(); out.append('tcp: reached 1.1.1.1:443')\n"
    "except OSError as e:\n"
    "    out.append(f'tcp: no ({type(e).__name__}: {e})')\n"
    "print('; '.join(out)); sys.exit(1 if any('reached' in o or 'resolved' in o for o in out) else 0)\n"
)


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


@pytest.fixture
def stack(tmp_path):
    docker = shutil.which("docker")
    if docker is None or _run([docker, "info"]).returncode != 0:
        pytest.skip("needs a running docker daemon")
    project = f"rplat-c11-test-{secrets.token_hex(3)}"
    values = fresh_secrets()
    folder = write_secrets(tmp_path / "secrets", values)
    env_file = write_env(
        tmp_path / "site.env", {"RPLAT_SECRETS_DIR": str(folder), "RPLAT_PORT": str(18000 + secrets.randbelow(999))}
    )
    base = [docker, "compose", "-f", str(COMPOSE), "-p", project, "--env-file", str(env_file)]
    try:
        yield docker, project, base, env_file, values
    finally:
        down = _run([*base, "--profile", "demo", "down", "-v", "--remove-orphans"], timeout=300)
        print(f"teardown: docker compose -p {project} down -v -> exit {down.returncode}")


def _leaks(values: dict[str, str], text: str) -> dict[str, int]:
    """How often each secret's value appears in ``text``, by the secret's name (never the value)."""
    return {name: text.count(v) for name, v in values.items()}


def test_compose_up_is_healthy_in_budget_and_the_demo_completes_with_no_route_out(stack):
    docker, project, base, env_file, values = stack
    build = _run([*base, "build"], timeout=1800)
    assert build.returncode == 0, build.stderr[-4000:]

    load = os.getloadavg()[0]
    t0 = time.monotonic()
    up = _run([*base, "up", "-d", "--wait", "--no-build"], timeout=300)
    up_s = time.monotonic() - t0
    assert up.returncode == 0, up.stderr[-4000:]
    ps = _run([*base, "ps", "-a", "--format", "{{.Service}} {{.State}} {{.Status}}"]).stdout
    print(f"\ncompose up -d --wait: healthy in {up_s:.1f} s (budget {BUDGET_S:.0f} s), load average {load:.2f}\n{ps}")
    assert up_s <= BUDGET_S

    port = dict(ln.split("=", 1) for ln in env_file.read_text().split())["RPLAT_PORT"]
    codes = {
        p: _run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", f"http://127.0.0.1:{port}{p}"]).stdout
        for p in ("/health", "/sessions")
    }
    print(f"server on the published port: GET /health {codes['/health']}, GET /sessions {codes['/sessions']}")
    assert codes == {"/health": "200", "/sessions": "401"}

    ids = _run([*base, "ps", "-aq"]).stdout.split()
    images = sorted({_run([docker, "inspect", "-f", "{{.Image}}", i]).stdout.strip() for i in ids})
    seen = {
        "compose config": _run([*base, "--profile", "demo", "config"]).stdout + up.stdout + up.stderr,
        f"docker inspect of {len(ids)} containers": _run([docker, "inspect", *ids]).stdout,
        "container logs": _run([*base, "logs", "--no-color"]).stdout,
        f"config and layers of {len(images)} images": "".join(
            _run([docker, "image", "inspect", i]).stdout + _run([docker, "history", "--no-trunc", i]).stdout
            for i in images
        ),
    }
    for where, text in seen.items():
        found = _leaks(values, text)
        print(f"secret values in {where}: {found}")
        assert not any(found.values()), f"a secret's value is in {where}"

    gateway = _run([*base, "ps", "-q", "gateway"]).stdout.strip()
    off = _run([docker, "network", "disconnect", f"{project}_edge", gateway])
    assert off.returncode == 0, off.stderr
    internal = _run([docker, "network", "inspect", "-f", "{{.Internal}}", f"{project}_backend"]).stdout.strip()
    assert internal == "true"
    for cid in _run([*base, "ps", "-q"]).stdout.split():
        nets = _run(
            [docker, "inspect", "-f", "{{.Name}} {{range $k, $v := .NetworkSettings.Networks}}{{$k}} {{end}}", cid]
        ).stdout.split()
        print(f"networks of {nets[0].lstrip('/')}: {' '.join(nets[1:])}")
        assert nets[1:] == [f"{project}_backend"]

    wget = "wget -q -T 3 -O /dev/null http://1.1.1.1/ 2>&1; echo wget exit $?; nslookup example.com 2>&1 | tail -1"
    for svc, cmd in (
        ("server", ["python", "-c", PROBE]),
        ("postgres", ["sh", "-c", wget]),
        ("gateway", ["sh", "-c", wget]),
    ):
        r = _run([*base, "exec", "-T", svc, *cmd], timeout=60)
        print(f"egress from {svc}: {' '.join(r.stdout.split())}")
        assert ("wget exit 0" not in r.stdout) and r.returncode == 0, r.stdout + r.stderr
    st = _run(
        [*base, "--profile", "demo", "run", "--rm", "--no-deps", "--entrypoint", "python", "station", "-c", PROBE],
        timeout=120,
    )
    print(f"egress from station: {st.stdout.strip()}")
    assert st.returncode == 0, st.stdout + st.stderr

    t0 = time.monotonic()
    demo = _run([*base, "--profile", "demo", "run", "--rm", "--no-deps", "station"], timeout=900)
    demo_s = time.monotonic() - t0
    print(f"demo (station run, sync, verify) exit {demo.returncode} in {demo_s:.1f} s:\n{demo.stdout}")
    assert demo.returncode == 0, demo.stderr[-4000:]
    found = _leaks(values, demo.stdout + demo.stderr + _run([*base, "logs", "--no-color"]).stdout)
    print(f"secret values in the demo's output and every log after it: {found}")
    assert not any(found.values())
    assert "0 differ; 0 not synced" in demo.stdout

    q = (
        "select kind, count(*) from records where kind in ('station', 'session', 'episode', 'stream') "
        "group by kind order by kind"
    )
    rows = _run([*base, "exec", "-T", "postgres", "psql", "-U", "rplat", "-d", "rplat", "-At", "-c", q]).stdout
    print(f"server Postgres records: {' '.join(rows.split())}")
    got = dict(r.split("|") for r in rows.split())
    assert got.get("session") == "1" and int(got.get("episode", 0)) >= 1
    health = _run(
        [
            *base,
            "exec",
            "-T",
            "server",
            "python",
            "-c",
            "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/health').read().decode())",
        ]
    )
    print(f"server health with no route out: {health.stdout.strip()}")
    assert '"ok"' in health.stdout
