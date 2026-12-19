"""Live proof on real sim6 recordings.

- 20 sim6 episodes (the scripted policy through System 0, recorded here): build a revision with the CLI, then try
  to add a held-out episode. Pass: refused with exit 1, and logged.
- The first sim6 recordings (``.tmp/s1.mcap``, ``s2.mcap``, kept out of git): build a revision through the gate,
  trim, curate, split and stats; the audit passes with the stats recomputed; lineage reaches the raw file hash.
"""

import json
import re
import sys
import time
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rplat.cli import build_app
from rplat.data import loader
from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.schema import DatasetRevision, Event, HeldOutSet, new_id

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "faults"), str(HERE)]
runner = CliRunner()
REAL = Path(__file__).resolve().parents[2] / ".tmp"


def run(*args):
    r = runner.invoke(build_app(), list(args))
    return r.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", r.output)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_live_20_sim_episodes_in_five_sessions_then_a_held_out_one_is_refused_and_logged(tmp_path, monkeypatch):
    import test_gate_sim6 as sim
    from rplat.data.index import Index

    monkeypatch.setattr(sim, "TICKS", 150)  # 3 s of motion per episode keeps the recording short
    monkeypatch.setattr(sim, "HOLD", 20)
    monkeypatch.setattr(sim, "GAP", 10)
    ws, real_id = new_id("ws"), sim.new_id
    monkeypatch.setattr(sim, "new_id", lambda prefix, *a, **k: ws if prefix == "ws" else real_id(prefix, *a, **k))
    paths = [sim.record(tmp_path / f"sim{k}.mcap", episodes=4) for k in range(5)]  # train and eval never share one
    peek = Index(tmp_path / "peek")
    for p in paths:
        peek.ingest(p)
    first = sorted(peek.episodes(), key=lambda e: e.start_time_ns)[0].id  # held out: its whole session goes with it
    recipe = {
        "name": "sim20",
        "task": new_id("task"),
        "sessions": [str(p) for p in paths],
        "held_out": {"episodes": [first]},
        "steps": [
            {"step": "integrity"},
            {"step": "trim_idle"},
            {"step": "curate"},
            {"step": "split", "params": {"eval_fraction": 0.25, "seed": 1}},
            {"step": "stats"},
        ],
    }
    f = tmp_path / "recipe.yaml"
    f.write_text(yaml.safe_dump(recipe))

    code, out = run("--json", "data", "revise", "--recipe", str(f), "--member", new_id("mem"))
    assert code == 0, out
    made = json.loads(out)
    print(
        "\nrevise:", {k: made[k] for k in ("revision_id", "episodes", "train", "eval", "held_out_set_id", "stats_id")}
    )
    meta = Platform().meta
    held = meta.get(HeldOutSet, made["held_out_set_id"]).episode_ids
    assert len(held) == 4 and made["train"] > 0  # one episode held out, so its session of four is
    from rplat.schema import Episode

    sessions = lambda ids: {meta.get(Episode, i).session_id for i in ids}  # noqa: E731
    rev = meta.get(DatasetRevision, made["revision_id"])
    assert not sessions(rev.episodes_in("train")) & sessions(rev.episodes_in("eval"))  # never one session on both

    code, out = run("data", "add", made["revision_id"], held[0])
    print("add held-out episode:", out.strip().splitlines()[0][:160])
    assert code == 1 and "refused" in out and "held-out" in out
    log = meta.find(Event, type="dataset_refused")
    assert len(log) == 1 and held[0] in log[0].data["episode_ids"]
    assert len(meta.find(DatasetRevision, name="sim20")) == 1  # nothing new was made

    code, out = run("data", "audit", made["revision_id"])
    assert code == 0, out
    print(out.strip())


def test_live_a_single_session_cannot_give_both_train_and_eval(tmp_path, monkeypatch):
    import test_gate_sim6 as sim

    monkeypatch.setattr(sim, "TICKS", 60)
    monkeypatch.setattr(sim, "HOLD", 10)
    monkeypatch.setattr(sim, "GAP", 5)
    path = sim.record(tmp_path / "one.mcap", episodes=3)
    f = tmp_path / "recipe.yaml"
    f.write_text(
        yaml.safe_dump(
            {
                "name": "one",
                "task": new_id("task"),
                "sessions": [str(path)],
                "steps": [{"step": "split", "params": {"eval_fraction": 0.34}}],
            }
        )
    )
    code, out = run("data", "revise", "--recipe", str(f))
    print("\none session, train and eval:", out.strip().splitlines()[0][:160])
    assert code != 0 and "unit of separation is the raw session" in out


@pytest.mark.skipif(not (REAL / "s1.mcap").is_file(), reason="the real sim6 recordings are not in .tmp/")
def test_live_real_sim6_recording_revises_audits_and_traces_to_its_raw_hash(tmp_path):
    src = REAL / "s1.mcap"
    meta_head = SessionReader(src).meta
    recipe = {
        "name": "real-s1",
        "task": new_id("task"),
        "sessions": [str(src)],
        "steps": [
            {"step": "integrity"},
            {"step": "trim_idle"},
            {"step": "curate"},
            {"step": "split", "params": {"eval_fraction": 0.0}},
            {"step": "stats"},
        ],
    }  # one session: all train
    f = tmp_path / "recipe.yaml"
    f.write_text(yaml.safe_dump(recipe))
    loader._CACHE.clear()
    t0 = time.perf_counter()
    code, out = run("--json", "data", "revise", "--recipe", str(f), "--raw-dir", str(REAL))
    took = time.perf_counter() - t0
    assert code == 0, out
    made = json.loads(out)
    print(
        f"\nrevise real s1 ({SessionReader(src).path.stat().st_size // 10**6} MB, 3 episodes): {took:.1f} s,",
        {k: made[k] for k in ("episodes", "train", "eval", "dropped")},
    )
    assert made["episodes"] == 3 and made["eval"] == 0 and made["stats_id"] and not made["dropped"]
    code, out = run("data", "audit", made["revision_id"], "--raw-dir", str(REAL))
    assert code == 0, out
    print(out.strip())
    code, out = run("--json", "data", "lineage", made["revision_id"])
    info = json.loads(out)
    assert code == 0 and info["sessions"][0]["session_id"] == meta_head.session_id
    import hashlib

    assert info["sessions"][0]["raw_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert [n["derivation"]["operation"] for n in info["chain"]] == [
        "split",
        "curate",
        "trim_idle",
        "integrity",
        "select",
    ]
    print(
        "lineage:",
        " <- ".join(n["derivation"]["operation"] for n in info["chain"]),
        "<-",
        info["sessions"][0]["session_id"],
        "raw sha256",
        info["sessions"][0]["raw_sha256"][:16],
        "matches the file",
    )
    assert Platform().meta.get(DatasetRevision, made["revision_id"]).digest == made["digest"]
