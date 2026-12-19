"""Perf (B07): the sync worker adds no loop lateness. The loop runs at 50 Hz on sim6 in real time while the worker
sends a 60 MB backlog to a server (half of it arriving between the episodes); every tick's lateness is recomputed
from the recorded control steps, and p99 must stay under the same 5 ms the loop alone is held to. The sync
throughput is printed."""

import hashlib
import os

import pytest
from timing_calibration import check_lateness  # tests/ is on sys.path

from rplat.config import Config
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.agent import start_worker, sync_summary
from rplat.station.buffer import Outbox, outbox_path
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session
from rplat.store.sync import ServerSpec

LIMIT_MS = 5.0
pytestmark = pytest.mark.loop_perf  # on CI a failure runs once more in a fresh process (tests/perf_retry.py)
BACKLOG_FILES, FILE_BYTES = 30, 2_000_000


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def _run(platform, on_episode=None):
    return run_sim_session(
        platform,
        SimWiring(control_hz=50.0),
        episodes=2,
        episode_s=3.0,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        policy_name="scripted",
        on_episode=on_episode,
    )


def _backlog(station, tag):
    for _ in range(BACKLOG_FILES // 2):
        data = os.urandom(FILE_BYTES)
        # named for its content, as checkpoint artifacts are: a key the sync sends (``key_problem``)
        station.blob.put(f"backlog/{tag}/{hashlib.sha256(data).hexdigest()}.bin", data)


def test_the_sync_worker_adds_no_loop_lateness(tmp_path, monkeypatch):
    alone = _run(Platform.ephemeral(tmp_path / "alone")).jitter["lateness_ms"]
    reset_stations()

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    station = Platform(Config.load())
    _backlog(station, "before")  # files an earlier offline stretch left buffered
    (tmp_path / "srv").mkdir()
    srv = tmp_path / "server.yaml"
    srv.write_text(
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/srv/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/srv/blobs}}}}\n"
    )
    spec = ServerSpec.load(srv)
    worker = start_worker(station.home, srv, interval_s=0.2, wait_s=60.0)
    try:
        # half the backlog arrives after the first episode, so the worker sends it while the second one runs
        r = _run(station, on_episode=lambda res: _backlog(station, "during") if res.index == 0 else None)
    finally:
        code = worker.finish(90.0)
    j = r.jitter["lateness_ms"]
    s = sync_summary(Outbox(outbox_path(station.home)), spec.identity, worker.started_ns)
    sent = s["sent"]
    print(
        f"\nperf loop lateness, sim6 50 Hz: alone p50 {alone['p50']:.3f} p99 {alone['p99']:.3f} max "
        f"{alone['max']:.3f} ms; with the sync worker p50 {j['p50']:.3f} p99 {j['p99']:.3f} max {j['max']:.3f} ms"
    )
    print(
        f"perf sync throughput: {sent['bytes']} bytes, {sent['blobs']} files, {sent['records']} records in "
        f"{sent['sending_s']:.3f} s of sending = {(sent['bytes_per_s'] or 0) / 1e6:.1f} MB/s, "
        f"{sent['records_per_s']} records/s; load {os.getloadavg()[0]:.2f}"
    )
    assert code == 0 and s["counts"]["pending"] == 0 and s["counts"]["refused"] == 0, (code, s)
    assert sent["bytes"] >= BACKLOG_FILES * FILE_BYTES
    # the same runner's loop alone is the comparison: it goes in the line, the limit is the loop's own
    check_lateness(
        f"loop with the sync worker, sim6 50 Hz (alone p99 {alone['p99']:.3f} ms)", j["p99"], LIMIT_MS, (j, alone)
    )
