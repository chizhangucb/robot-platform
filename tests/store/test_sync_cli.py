"""`rplat agent sync`, `status` and `verify` through the command line, in process."""

import json

import pytest
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.config import Config
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    monkeypatch.chdir(tmp_path)
    reset_stations()
    yield
    reset_stations()


def agent(*args):
    return CliRunner().invoke(build_app(), ["agent", *args])


def server_yaml(tmp_path, folder="srv"):
    p = tmp_path / f"{folder}.yaml"
    p.write_text(
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/{folder}/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/{folder}/blobs}}}}\n"
        "quota: {cap_bytes: 100000000}\n"
    )
    return p


def session():
    p = Platform(Config.load())
    return run_sim_session(
        p,
        SimWiring(control_hz=50.0),
        episodes=1,
        episode_s=0.5,
        sim_time=True,
        threaded=False,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        policy_name="scripted",
    )


def test_sync_status_and_verify(tmp_path):
    r = session()
    (tmp_path / "srv").mkdir()
    srv = server_yaml(tmp_path)
    out = agent("sync", "--server", str(srv), "--json")
    assert out.exit_code == 0, out.output
    d = json.loads(out.output)
    assert d["counts"]["pending"] == 0 and d["counts"]["refused"] == 0 and d["sent"]["bytes"] > 0
    assert d["sent"]["bytes_per_s"] > 0
    again = agent("sync", "--server", str(srv), "--json")
    assert again.exit_code == 0 and json.loads(again.output)["sent"]["bytes"] == 0  # nothing sent twice
    st = agent("status", "--json")
    assert st.exit_code == 0 and json.loads(st.output)[0]["counts"]["synced"] == d["counts"]["synced"]
    v = agent("verify", "--server", str(srv))
    assert v.exit_code == 0 and "0 differ; 0 not synced" in v.output, v.output
    # a file changed on the server is found
    (tmp_path / "srv" / "blobs" / "sessions" / f"{r.session_id}.mcap").write_bytes(b"not the session")
    v = agent("verify", "--server", str(srv))
    assert v.exit_code == 1 and f"differs blob:sessions/{r.session_id}.mcap" in v.output


def test_an_unreachable_server_leaves_everything_buffered(tmp_path):
    session()
    srv = server_yaml(tmp_path, "down")  # its folder does not exist: the database cannot be opened
    out = agent("sync", "--server", str(srv))
    assert out.exit_code == 3, out.output
    assert "0 synced" in out.output and "server unreachable" in out.output
    st = agent("status")
    assert st.exit_code == 3 and "buffered" in st.output
    (tmp_path / "down").mkdir()
    assert agent("sync", "--server", str(srv)).exit_code == 0


def test_a_server_that_is_the_station_own_store_is_refused(tmp_path):
    p = tmp_path / "own.yaml"
    p.write_text(
        f"meta: {{adapter: sqlite, config: {{path: {tmp_path}/home/meta.db}}}}\n"
        f"blob: {{adapter: local, config: {{root: {tmp_path}/srvb}}}}\n"
    )
    out = agent("sync", "--server", str(p))
    assert out.exit_code == 2 and "this station's own" in out.output


def test_a_second_sync_is_refused_while_one_runs(tmp_path):
    from rplat.station.buffer import Outbox, outbox_path

    srv = server_yaml(tmp_path)
    (tmp_path / "srv").mkdir()
    ob = Outbox(outbox_path(tmp_path / "home"))
    with ob.lock():
        out = agent("sync", "--server", str(srv))
    assert out.exit_code == 2 and "another sync" in out.output


def test_sync_names_a_repair_and_status_says_when_the_server_could_not_be_checked(tmp_path):
    """Round 2 (J1, J2) through the command line."""
    r = session()
    (tmp_path / "srv").mkdir()
    srv = server_yaml(tmp_path)
    assert agent("sync", "--server", str(srv)).exit_code == 0
    f = tmp_path / "srv" / "blobs" / "sessions" / f"{r.session_id}.mcap"
    f.chmod(0o644)
    f.write_bytes(f.read_bytes()[:100])  # truncated on the server
    out = agent("sync", "--server", str(srv))
    assert out.exit_code == 0 and f"repaired blob:sessions/{r.session_id}.mcap" in out.output, out.output
    (tmp_path / "srv").rename(tmp_path / "srv_away")  # the server cannot be reached
    out = agent("sync", "--server", str(srv))
    assert out.exit_code == 3 and "not confirmed: the server could not be checked" in out.output, out.output
    st = agent("status")
    assert st.exit_code == 3 and "not confirmed" in st.output, st.output
    (tmp_path / "srv_away").rename(tmp_path / "srv")
    assert agent("sync", "--server", str(srv)).exit_code == 0
    assert agent("status").exit_code == 0
