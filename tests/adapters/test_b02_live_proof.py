"""B02 live proof, off by default (``RPLAT_B02_LIVE=1`` with the lerobot extra; ``RPLAT_B02_LIVE_OUT=<file>`` keeps
the report as JSON). CPU only, nothing paid.

1. Expert data: scripted sim6 episodes through A06's loop (sim time), an A03 revision (integrity, trim idle, curate,
   stats), written as a training dataset directory by ``export_view`` (the ``TrainingView`` with its use checks).
2. ``lerobot`` trains ACT for a few hundred steps on the CPU as a local job (``JOB_CODE`` in a subprocess).
3. The artifact goes into the blob store under its sha256 and a checkpoint record names it with its execution
   settings; ``preflight`` smoke-loads it; ACT inference is timed on this host (``rplat.improve.latency``) and
   recorded on the checkpoint.
4. One episode on sim6, real clock, through ``run_sim_session``. Checkpoints only open as ``bc_mlp`` today
   (``open_checkpoint``), so the test swaps in an opener that loads the LeRobot artifact from the blob store and runs
   the same station and start checks (``station_problems``, ``start_problems``); the control loop runs its own
   start checks again (artifact sha, station settings, latency result). Nothing else in the path changes.

Pass: the episode runs end to end (session indexed, no stop). Quality is not the bar. Every timing has the load
average next to it; timings wait for a 1 minute load under ``MAX_LOAD`` first (up to ``LOAD_WAIT_S``)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RPLAT_B02_LIVE") != "1", reason="live proof: set RPLAT_B02_LIVE=1")

RATE = 30.0
EXPERT_EPISODES = 10
STEPS = [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}]
RECIPE = {
    "policy": "act",
    "seed": 0,
    "steps": 300,
    "batch_size": 32,
    "lr": 3e-4,
    "threads": 2,
    "model": {"chunk_size": 10},
}
STEPS_PER_CALL = 5
MAX_LOAD = 8.0
LOAD_WAIT_S = 900


def load():
    return [round(x, 2) for x in os.getloadavg()]


def settle():
    """Waits for the 1 minute load to drop under MAX_LOAD (at most LOAD_WAIT_S); returns the load it starts at."""
    t0 = time.monotonic()
    while os.getloadavg()[0] >= MAX_LOAD and time.monotonic() - t0 < LOAD_WAIT_S:
        time.sleep(15)
    return load()


def test_b02_live_proof(tmp_path, monkeypatch):
    pytest.importorskip("lerobot", reason="needs the lerobot extra: uv sync --extra lerobot")
    from rplat import slots
    from rplat.adapters.policy.lerobot import preflight
    from rplat.adapters.trainer import lerobot as lt
    from rplat.data.derive import RevisionRecipe, revise
    from rplat.data.index import Index
    from rplat.data.revision import Datasets
    from rplat.data.stats import stats_for, verify_stats
    from rplat.improve import checkpoint as ckm
    from rplat.improve import latency
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.schema import Checkpoint, ExecutionSettings, NormStats
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import FILE_INDEXED, ensure_task, run_sim_session

    ws = snap.LOCAL_WORKSPACE_ID
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    p = Platform.ephemeral(home)
    report: dict = {"host_load_at_start": load()}

    # 1. expert data through the checked path
    t0, l0 = time.perf_counter(), load()
    reset_stations()
    r = run_sim_session(
        p,
        SimWiring(control_hz=RATE),
        episodes=EXPERT_EPISODES,
        workspace_id=ws,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
        seed=0,
        episode_s=12.0,
        policy_name="scripted",
    )
    assert r.stopped is None, r.stopped
    task = ensure_task(p.meta, ws)
    ds = Datasets.from_platform(p, index=Index(p.home / "index"))
    rev = revise(
        ds, RevisionRecipe.from_dict({"name": "b02-live", "task": task.id, "sessions": [r.session_id], "steps": STEPS})
    ).revision
    ns = stats_for(ds, rev)
    exported = ckm.export_view(ds, rev, ns, verify_stats(ds, ns, rev), tmp_path / "data")
    report["data"] = {
        "session": r.session_id,
        "revision": rev.id,
        "episodes": len(exported.episodes),
        "frames": exported.frames,
        "outcomes": [e.outcome for e in r.episodes],
        "seconds": round(time.perf_counter() - t0, 1),
        "load_before": l0,
        "load_after": load(),
    }

    # 2. train ACT on the CPU as a local job
    (tmp_path / "recipe.json").write_text(json.dumps(RECIPE))
    l0 = settle()
    t0 = time.perf_counter()
    job = subprocess.run(
        [
            sys.executable,
            "-c",
            lt.JOB_CODE,
            "--recipe",
            str(tmp_path / "recipe.json"),
            "--data",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert job.returncode == 0, job.stderr[-2000:]
    result = json.loads((tmp_path / "out" / lt.RESULT_NAME).read_text())
    report["train"] = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "job_s": round(result["seconds"], 2),
        "log": result["log"],
        "metrics": result["metrics"],
        "recipe": RECIPE,
        "device": "cpu",
        "load_before": l0,
        "load_after": load(),
    }

    # 3. the artifact in the blob store, a checkpoint record, preflight, inference timed on this host
    data = (tmp_path / "out" / lt.ARTIFACT_NAME).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    key = f"checkpoints/{ws}/{sha}.rplerobot"
    p.blob.put(key, data)
    assert preflight(data) == []
    policy = slots.create("policy", "lerobot_act")
    policy.load_bytes(data)
    info = exported.info
    spec = policy.action_spec()
    extra = {
        "rate_hz": float(info["rate_hz"]),
        "arm": info["arm"],
        "joints": list(info["joints"]),
        "joint_order": list(info["joint_order"]),
        "command_space": info["command_space"],
        "artifact_sha256": sha,
        "artifact_format": "rplat.lerobot/1",
        "revision_digest": rev.digest,
        "norm_stats_digest": ns.digest,
        "recipe": RECIPE,
        "recipe_sha256": hashlib.sha256(json.dumps(RECIPE, sort_keys=True).encode()).hexdigest(),
        "seed": RECIPE["seed"],
    }
    ex = ExecutionSettings(
        action_spec=spec,
        action_spec_sha256=spec.sha256(),
        observation_spec=policy.observation_spec(),
        horizon=policy.horizon,
        steps_per_call=STEPS_PER_CALL,
        dt=policy.dt,
        norm_stats_id=ns.id,
        key_map={},
        extra=extra,
    )
    ck = p.meta.put(
        Checkpoint(
            workspace_id=ws,
            task_id=task.id,
            policy_adapter="lerobot_act",
            execution=ex,
            dataset_revision_id=rev.id,
            artifact_key=key,
        )
    )
    l0 = settle()
    bench = latency.benchmark(policy, artifact_sha256=sha, calls=1000, warmup=50)
    latency.record(p.meta, ck.id, bench)
    report["latency"] = {
        **bench.to_dict(),
        "load_before": l0,
        "load_after": load(),
        "budget_ms_at_30hz": latency.BUDGET_FRACTION * 1000.0 / RATE,
    }

    # 4. one episode on sim6, real clock, through the station loop
    def open_lerobot(meta, blob, checkpoint_id, *, equipment, snapshot, workspace_id, host=None):
        c = meta.get(Checkpoint, checkpoint_id)
        raw = blob.get(c.artifact_key)
        if hashlib.sha256(raw).hexdigest() != c.execution.extra["artifact_sha256"]:
            raise ckm.CheckpointRefused([f"checkpoint {c.id}: artifact bytes do not match"])
        pol = slots.create("policy", c.policy_adapter)
        pol.load_bytes(raw)
        problems = ckm.station_problems(
            c, equipment=equipment, rate_hz=float(snapshot.control_hz), steps_per_call=c.execution.steps_per_call
        )
        problems += ckm.start_problems(
            c,
            pol,
            equipment=equipment,
            rate_hz=float(snapshot.control_hz),
            steps_per_call=c.execution.steps_per_call,
            host=host,
        )
        if c.workspace_id != workspace_id:
            problems.append("another workspace")
        if problems:
            raise ckm.CheckpointRefused(problems)
        return ckm.Opened(c, pol, meta.get(NormStats, c.execution.norm_stats_id))

    monkeypatch.setattr(ckm, "open_for_station", open_lerobot)
    reset_stations()
    l0 = settle()
    t0 = time.perf_counter()
    run = run_sim_session(
        p,
        SimWiring(control_hz=RATE),
        episodes=1,
        workspace_id=ws,
        checkpoint_id=ck.id,
        allow_fakes=True,
        seed=1000,
        episode_s=12.0,
    )
    e = run.episodes[0]
    report["episode"] = {
        "session": run.session_id,
        "checkpoint": run.checkpoint_id,
        "file_state": run.file_state,
        "stopped": run.stopped,
        "outcome": e.outcome,
        "ticks": e.ticks,
        "skipped": e.skipped,
        "flags": dict(e.flags),
        "tick_lateness_ms": run.jitter.get("lateness_ms") if run.jitter else None,
        "wall_s": round(time.perf_counter() - t0, 2),
        "clock": "real",
        "load_before": l0,
        "load_after": load(),
    }
    report["host_load_at_end"] = load()
    if os.environ.get("RPLAT_B02_LIVE_OUT"):
        Path(os.environ["RPLAT_B02_LIVE_OUT"]).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    assert run.stopped is None and run.file_state == FILE_INDEXED and e.ticks > 0
