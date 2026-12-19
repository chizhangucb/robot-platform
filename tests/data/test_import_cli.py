"""`rplat import lerobot`: what it prints, what it exits with, what it records."""

import json
import re

import pytest
from import_helpers import edit_rows, write_dataset
from rplat.adapters.data_source.lerobot_import import FetchRefused, Fetched
from rplat.cli import build_app
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.schema import Session, Station, StationSnapshot
from typer.testing import CliRunner

runner = CliRunner()


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def ds(tmp_path):
    return write_dataset(tmp_path / "ds", episodes=3, frames=40)


def test_it_imports_lists_sessions_and_prints_the_gate_result(ds, home):
    code, out = run("import", "lerobot", str(ds))
    assert code == 0, out
    assert "imported 3 episodes as 3 sessions" in out and "licence apache-2.0 (from readme)" in out
    assert re.search(r"ses_\w{16}  1 ep\s+40 frames  gate pass", out) and "gate: 3 passed, 0 failed" in out
    assert "x real time" in out and "not imported (no video decoder): observation.images.up" in out
    code, listed = run("session", "list")
    assert code == 0 and listed.count("sealed") == 3 and "teleop" in listed


def test_json_output_has_the_rights_hashes_and_rate(ds, home):
    code, out = run("--json", "import", "lerobot", str(ds))
    d = json.loads(out)
    assert code == 0 and d["episodes_imported"] == 3 and d["license"] == "apache-2.0" and d["units"] == "radians"
    assert d["imported_at_ns"] > 0 and d["rate_x_real_time"] > 0 and len(d["sessions"]) == 3
    s = d["sessions"][0]
    assert s["gate"] == "pass" and s["raw"].startswith(str(home / "sessions"))
    sess = Index(home / "index").session(s["session_id"])
    assert sess.raw_sha256 and sess.raw_log_key == f"sessions/{s['session_id']}.mcap"


def test_a_failing_gate_exits_1_and_flags_the_episodes(tmp_path, home):
    root = write_dataset(tmp_path / "bad", episodes=2, frames=60)
    edit_rows(root, lambda c: c.__setitem__("observation.state", [list(c["observation.state"][5])] * len(c["action"])))
    code, out = run("import", "lerobot", str(root))
    assert code == 1 and "gate fail  failed: repeated_frames" in out and "flagged invalid" in out
    idx = Index(home / "index")
    assert len(idx.sessions()) == 2 and all("invalid" in e.validity_flags for e in idx.episodes())


def test_a_refused_dataset_exits_2_and_writes_nothing(tmp_path, home):
    root = write_dataset(tmp_path / "bad", episodes=2, frames=20)
    edit_rows(root, lambda c: c["action"].__setitem__(3, [float("nan")] * 6))
    code, out = run("import", "lerobot", str(root))
    assert code == 2 and "refused" in out and "episode 0" in out and "NaN" in out
    assert not (home / "sessions").exists() or not list((home / "sessions").iterdir())
    assert Index(home / "index").sessions() == []


def test_skip_bad_imports_the_rest_and_says_what_was_refused(tmp_path, home):
    root = write_dataset(tmp_path / "bad", episodes=3, frames=20)
    edit_rows(root, lambda c: c["action"].__setitem__(3, [float("nan")] * 6))
    code, out = run("import", "lerobot", str(root), "--skip-bad")
    assert code == 0 and "imported 2 episodes" in out and "REFUSED episode 0" in out


def test_units_are_never_assumed_and_a_check_only_warns(tmp_path, home):
    root = write_dataset(tmp_path / "big", episodes=1, frames=20, unit=None)
    edit_rows(root, lambda c: c.__setitem__("action", [[90.0] * 6 for _ in c["action"]]))
    code, out = run("import", "lerobot", str(root))
    assert code == 2 and "does not state its joint unit" in out and "--units" in out
    assert not list((home / "sessions").glob("*.mcap")) if (home / "sessions").exists() else True
    code, out = run("import", "lerobot", str(root), "--units", "raw")
    assert "units unknown" in out and "do not fit this data" in out
    assert code in (0, 1)
    code, out = run("import", "lerobot", str(root), "--units", "radians", "--reimport")
    assert code in (0, 1) and "WARNING: units are radians but values reach" in out  # a warning, not a refusal


def test_the_same_revision_is_not_imported_twice(ds, home):
    assert run("import", "lerobot", str(ds))[0] == 0
    code, out = run("import", "lerobot", str(ds))
    assert code == 2 and "already imported" in out and "--reimport" in out
    assert len(Index(home / "index").sessions()) == 3
    assert run("import", "lerobot", str(ds), "--reimport")[0] == 0
    assert len(Index(home / "index").sessions()) == 6


def test_unknown_licence_is_reported_as_unknown_and_no_export(tmp_path, home):
    root = write_dataset(tmp_path / "nolic", episodes=1, frames=20, license=None)
    code, out = run("import", "lerobot", str(root))
    assert code == 0 and "licence unknown (from none)" in out
    assert "no export is allowed until a workspace admin labels the licence" in out and "ever" not in out
    (ep,) = Index(home / "index").episodes()
    assert ep.rights.license is None and ep.allowed_exports == ()


def test_the_station_and_snapshot_name_the_source(ds, home):
    run("import", "lerobot", str(ds))
    meta = Platform().meta
    (st,) = meta.find(Station)
    assert st.name.startswith("import:path:")
    snap = meta.get(StationSnapshot, st.current_snapshot_id)
    assert snap.devices[0].joint_names[0] == "shoulder_pan" and snap.devices[0].params["units"] == "radians"
    assert {s.snapshot_id for s in Index(home / "index").sessions()} == {snap.id}
    assert meta.find(Session) == []  # sessions live in the index and raw files, as captured ones do


@pytest.mark.parametrize("arg", ["nope/nowhere/deep", "/does/not/exist", "./missing", "bad name"])
def test_something_that_is_neither_a_folder_nor_a_repo_is_refused(arg, home):
    code, out = run("import", "lerobot", arg)
    assert code == 2 and "neither a dataset folder nor a hub dataset id" in out


def test_a_hub_id_fetches_then_imports_with_the_hub_as_origin(ds, home, monkeypatch):
    calls = []

    def fake_fetch(repo, dest, *, revision="main", max_bytes=0, client=None):
        calls.append((repo, revision, max_bytes, dest))
        return Fetched(ds, repo, "c" * 40, 12345, ("meta/info.json",), ("x.mp4",))

    monkeypatch.setattr("rplat.adapters.data_source.lerobot_import.fetch_dataset", fake_fetch)
    code, out = run("--json", "import", "lerobot", "lerobot/some_set", "--revision", "v1", "--max-mb", "50")
    d = json.loads(out)
    assert code == 0 and d["origin"] == "hf:lerobot/some_set" and d["revision"] == "c" * 40
    assert calls == [("lerobot/some_set", "v1", 50_000_000, home / "imports")] and d["fetched_bytes"] == 12345
    (ep, *_) = Index(home / "index").episodes()
    assert ep.rights.provenance == "hf:lerobot/some_set@" + "c" * 40


def test_a_refused_fetch_exits_2_with_the_reason(home, monkeypatch):
    def fake_fetch(*a, **k):
        raise FetchRefused("the data files are 300.0 MB, over the 200 MB limit; nothing was fetched")

    monkeypatch.setattr("rplat.adapters.data_source.lerobot_import.fetch_dataset", fake_fetch)
    code, out = run("import", "lerobot", "lerobot/big")
    assert code == 2 and "over the 200 MB limit" in out


def test_a_network_failure_is_a_refusal_not_a_traceback(home, monkeypatch):
    def fake_fetch(*a, **k):
        raise ConnectionError("no route")

    monkeypatch.setattr("rplat.adapters.data_source.lerobot_import.fetch_dataset", fake_fetch)
    code, out = run("import", "lerobot", "lerobot/x")
    assert code == 2 and "could not read the hub" in out and "Traceback" not in out


def test_the_group_option_and_the_limit(ds, home):
    code, out = run("--json", "import", "lerobot", str(ds), "--group", "dataset", "--limit", "2")
    d = json.loads(out)
    assert code == 0 and len(d["sessions"]) == 1 and d["episodes_imported"] == 2
    assert run("import", "lerobot", str(ds), "--group", "tree", "--reimport")[0] == 2


def test_help_lists_the_command_without_heavy_imports():
    import subprocess
    import sys

    code = (
        "import sys; from rplat.cli import build_app; import typer.testing as t; "
        "r = t.CliRunner().invoke(build_app(), ['import', '--help']); "
        "print(r.exit_code, 'lerobot' in r.output, 'pyarrow' in sys.modules, 'mujoco' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["0", "True", "False", "False"]
