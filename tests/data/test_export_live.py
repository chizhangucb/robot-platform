"""Live proof on real sim6 recordings: the demo revision exported and loaded with LeRobot.

20 sim6 episodes in 5 sessions (the scripted policy through System 0, recorded here at 50 Hz), a revision built with
`rplat data revise`, then `rplat export lerobot` and the dataset opened by LeRobot's own reader. Pass: LeRobot's
frame count, episode count and per-episode lengths equal the training view's, and one export of an episode that does
not allow it is refused. Run ``uv run pytest tests/data/test_export_live.py -s`` to print the output.
"""

import json
import re
import sys
from pathlib import Path

import pytest
import yaml
from export_helpers import decide_license, grant_export
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data import loader
from rplat.data.index import Index
from rplat.data.revision import Datasets
from rplat.platform import Platform
from rplat.schema import DatasetRevision, new_id

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "faults"), str(HERE)]
runner = CliRunner()


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_live_sim6_demo_revision_exported_and_loaded_with_lerobot(tmp_path, monkeypatch, home):
    pytest.importorskip("lerobot", reason="the live proof needs the lerobot extra: uv sync --extra lerobot")
    import test_gate_sim6 as sim
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    monkeypatch.setattr(sim, "TICKS", 150)
    monkeypatch.setattr(sim, "HOLD", 20)
    monkeypatch.setattr(sim, "GAP", 10)
    ws, real_id = new_id("ws"), sim.new_id
    monkeypatch.setattr(sim, "new_id", lambda prefix, *a, **k: ws if prefix == "ws" else real_id(prefix, *a, **k))
    paths = [sim.record(tmp_path / f"sim{k}.mcap", episodes=4) for k in range(5)]
    idx = Index(home / "index")
    for p in paths:
        idx.ingest(p)
    ids = [e.id for e in idx.episodes()]
    for i in ids:  # rights are decided before the revision is made
        decide_license(idx, Platform().meta, i, "internal")
    for i in ids[:-1]:  # every episode but one is allowed to export as lerobot
        grant_export(idx, Platform().meta, i, "lerobot")
    recipe = {
        "name": "sim20",
        "task": new_id("task"),
        "sessions": [str(p) for p in paths],
        "steps": [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}],
    }
    f = tmp_path / "recipe.yaml"
    f.write_text(yaml.safe_dump(recipe))
    code, out = run("--json", "data", "revise", "--recipe", str(f))
    assert code == 0, out
    rid = json.loads(out)["revision_id"]
    rev = Platform().meta.get(DatasetRevision, rid)
    print(f"\nrevision {rid}: {len(rev.episode_ids)} episodes, digest {rev.digest[:16]}")

    # one episode has no allowed exports: the whole job is refused, naming it
    code, out = run("export", "lerobot", rid, "--out", str(tmp_path / "refused"))
    print("export with a disallowed episode:", out.strip().splitlines()[0][:150])
    assert code == 1 and "does not allow a lerobot export" in out and not (tmp_path / "refused").exists()

    grant_export(idx, Platform().meta, ids[-1], "lerobot")
    recipe["name"] = "sim20-allowed"
    f.write_text(yaml.safe_dump(recipe))
    code, out = run("--json", "data", "revise", "--recipe", str(f))
    assert code == 0, out
    rid = json.loads(out)["revision_id"]
    rev = Platform().meta.get(DatasetRevision, rid)
    out_dir = tmp_path / "lerobot_sim20"
    code, out = run("--json", "export", "lerobot", rid, "--out", str(out_dir))
    assert code == 0, out
    done = json.loads(out)
    print("rplat export lerobot:", {k: done[k] for k in ("export_id", "episodes", "frames", "fps", "seconds")})

    dsets = Datasets.from_platform(Platform(), index=Index(home / "index"))
    view = loader.training_view(dsets, rev)
    want = {e.id: len(view.episode_frames(e)) for e in view.episodes}
    lr = LeRobotDataset("rplat/sim20", root=out_dir)
    manifest = json.loads((out_dir / "rplat_export.json").read_text())
    got = [int(lr.meta.episodes[i]["length"]) for i in range(lr.num_episodes)]
    by_source: dict[str, int] = {}
    for e in manifest["episodes"]:
        by_source[e["episode_id"]] = by_source.get(e["episode_id"], 0) + e["frames"]
    print(
        f"LeRobot: {lr.num_episodes} episodes, {lr.num_frames} frames, fps {lr.fps}, features "
        f"{sorted(k for k in lr.features)}"
    )
    print(
        f"view: {len(want)} episodes, {sum(want.values())} frames; gaps split: {len(manifest['gaps'])}; "
        f"action: {manifest['action']} ({manifest['applied_action_spec']['arms']['follower']['space']}); "
        f"frame counts match: {lr.num_frames == sum(want.values())}"
    )
    assert lr.num_episodes == done["episodes"] == len(manifest["episodes"])
    assert lr.num_frames == sum(want.values()) == done["frames"] and by_source == want
    assert got == [e["frames"] for e in manifest["episodes"]] and len(lr) == lr.num_frames and lr.fps == 50
    sample = lr[0]
    print("first frame:", {k: tuple(v.shape) for k, v in sample.items() if hasattr(v, "shape")})
