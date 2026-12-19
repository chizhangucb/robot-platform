"""`rplat export lerobot|gr00t|rlds <revision>` and `rplat retention run`: exit codes, output, what is logged."""

import json
import re

import pytest
import yaml
from dataset_helpers import EpSpec, record_session
from export_helpers import decide_license, grant_export
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data import retention
from rplat.data.index import Index
from rplat.platform import Platform
from rplat.schema import Event, new_id

runner = CliRunner()
T0 = 1_800_000_000_000_000_000


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def make(tmp_path, home):
    """A revision of 4 episodes in 2 sessions. ``allowed`` is the formats each episode (by position) may export as,
    decided before the revision is made, as the rights of an episode are."""

    def build(allowed=None):
        ws = new_id("ws")
        made = [
            record_session(
                tmp_path / f"a{k}.mcap", [EpSpec(control={0: "policy", 1: "policy"}) for _ in range(2)], ws=ws
            )
            for k in range(2)
        ]
        ids = [i for _, ids in made for i in ids]
        idx = Index(home / "index")
        for p, _ in made:
            idx.ingest(p)
        for n, i in enumerate(ids):
            meta = Platform().meta
            decide_license(idx, meta, i, "internal")
            for fmt in allowed[n] if allowed else ("lerobot", "gr00t", "rlds"):
                grant_export(idx, meta, i, fmt)
        f = tmp_path / "recipe.yaml"
        f.write_text(
            yaml.safe_dump(
                {
                    "name": "cli",
                    "task": new_id("task"),
                    "sessions": [str(p) for p, _ in made],
                    "steps": [{"step": "curate"}],
                }
            )
        )
        code, out = run("--json", "data", "revise", "--recipe", str(f))
        assert code == 0, out
        return json.loads(out)["revision_id"], ids

    return build


def test_export_lerobot_exits_0_and_prints_the_digest(make, tmp_path):
    rid, ids = make()
    code, out = run("--json", "export", "lerobot", rid, "--out", str(tmp_path / "lr"))
    assert code == 0, out
    d = json.loads(out)
    assert d["format"] == "lerobot" and d["episodes"] == 4 and d["frames"] > 0 and d["exporter_version"]
    assert len(d["revision_digest"]) == 64 and (tmp_path / "lr/meta/info.json").is_file()
    assert json.loads((tmp_path / "lr/meta/info.json").read_text())["total_frames"] == d["frames"]


@pytest.mark.parametrize("fmt", ["gr00t", "rlds"])
def test_the_other_formats_have_their_commands(make, tmp_path, fmt):
    rid, ids = make()
    code, out = run("export", fmt, rid, "--out", str(tmp_path / fmt))
    assert code == 0 and "4 episodes" in out and (tmp_path / fmt).is_dir()


def test_a_disallowed_episode_exits_1_names_it_and_logs_it(make, tmp_path):
    rid, ids = make([("lerobot",)] * 3 + [()])
    code, out = run("export", "lerobot", rid, "--out", str(tmp_path / "lr"))
    assert code == 1 and "refused" in out and ids[3] in out and not (tmp_path / "lr").exists()
    log = [e for e in Platform().meta.find(Event, type="dataset_refused") if e.data.get("operation") == "export"]
    assert len(log) == 1 and ids[3] in log[0].data["reason"]


def test_an_unknown_revision_exits_2(make, tmp_path):
    code, out = run("export", "lerobot", "ds_aaaaaaaaaaaaaaaa", "--out", str(tmp_path / "x"))
    assert code == 2 and "no dataset revision" in out


def test_a_bad_fps_exits_1(make, tmp_path):
    rid, ids = make()
    code, out = run("export", "lerobot", rid, "--out", str(tmp_path / "x"), "--fps", "100")
    assert code == 1 and "not resampled" in out


def test_retention_is_a_dry_run_unless_apply_is_given(make, tmp_path, monkeypatch):
    rid, ids = make()
    plat = Platform()
    idx = Index(plat.home / "index")
    sessions = idx.sessions()
    # the revision references both, so nothing is deletable: add a third, unreferenced, session in the blob store
    extra, _ = record_session(tmp_path / "extra.mcap", [EpSpec()], ws=sessions[0].workspace_id)
    from rplat.data.session import SessionReader

    idx.ingest(extra, raw_log_key=f"sessions/{extra.name}")
    xs = SessionReader(extra).meta.session_id
    plat.blob.put(f"sessions/{extra.name}", extra.read_bytes())
    monkeypatch.setattr(retention, "_now", lambda: T0 + 100 * 86400 * 10**9)
    code, out = run("--json", "retention", "run", "--older-than-days", "30")
    assert code == 0, out
    d = json.loads(out)
    assert d["dry_run"] is True and d["deletable"] == [xs] and d["deleted"] == []
    assert plat.blob.exists(f"sessions/{extra.name}")
    kept = {v["session_id"]: v for v in d["sessions"]}
    assert all(kept[s.id]["reason"] == "has_dependents" and "revision" in kept[s.id]["dependents"] for s in sessions)
    code, out = run("--json", "retention", "run", "--older-than-days", "30", "--apply")
    assert code == 0 and json.loads(out)["deleted"] == [xs]
    assert not plat.blob.exists(f"sessions/{extra.name}")
    assert all(s.raw_log_key and s.id in {v["session_id"] for v in json.loads(out)["sessions"]} for s in sessions)
    assert all((tmp_path / f"a{k}.mcap").is_file() for k in range(2))  # what a revision uses is untouched
