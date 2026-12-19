"""A10 live proof, off by default (``RPLAT_A10_LIVE=1``; ``RPLAT_A10_LIVE_OUT=<file>`` keeps the report as JSON).

1. 50 expert episodes: the scripted sim6 baseline through A06's loop, recorded sessions passing A02's gate (sim
   time; a session's episode the integrity gate refuses is replaced by recording one more).
2. An A03 revision (integrity, trim idle, curate, stats) of exactly 50 episodes; ``rplat train --recipe bc.yaml``.
3. ``rplat checkpoint latency`` on this host; then ``rplat run --station sim6 --checkpoint`` for 10 episodes
   (seeds 1000 to 1009, real clock, one episode per session).
4. The random baseline (``RandomJoints`` below, test only) and the scripted expert on the same 10 seeds through
   the same path: ``rplat run --station sim6 --policy scripted``, real clock, one episode per session. For the
   random baseline the test swaps the policy ``run_sim_session`` builds (``scripted_policy``) for ``RandomJoints``
   and records it under its own checkpoint (adapter ``random``); nothing else in the path changes.

Pass: the trained policy's success rate is above the random policy's. Every timing is reported with the load average
of this machine next to it."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
from a10_kit import RATE, WS, build_revision
from typer.testing import CliRunner

pytestmark = pytest.mark.skipif(os.environ.get("RPLAT_A10_LIVE") != "1", reason="live proof: set RPLAT_A10_LIVE=1")

EXPERT = 50
EVAL_SEEDS = tuple(range(1000, 1010))
RANDOM_SEED = 7
RECIPE = Path(__file__).with_name("bc.yaml")
STEPS = [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}]


def _random_policy(equipment, seed: int, horizon: int = 10, dt: float = 1 / RATE):
    """Test-only random baseline: every call, one target drawn uniformly inside the joint limits, held for the
    whole chunk. Blind like the trained policy."""
    import numpy as np

    from rplat.schema import ActionChunk, ActionPart, ActionSpec, ObservationPart
    from rplat.slots import Policy

    arm = equipment.arms[0]
    lo, hi = [j.lo for j in arm.joints], [j.hi for j in arm.joints]

    class RandomJoints(Policy):
        CAPABILITIES = frozenset({"chunks"})

        def __init__(self):
            self.horizon, self.dt, self.rng = horizon, dt, np.random.default_rng(seed)

        def observation_spec(self):
            return (
                ObservationPart(
                    key=f"{arm.role}/joint_states", kind="joint_state", role=arm.role, shape=(len(arm.joints),)
                ),
            )

        def action_spec(self):
            return ActionSpec(
                parts=[
                    ActionPart(
                        arm=arm.role,
                        space="joint_position",
                        reference="absolute",
                        units="rad",
                        components=tuple(j.name for j in arm.joints),
                    )
                ]
            )

        def load(self, artifact_path):
            assert artifact_path is None

        def reset(self):
            pass

        def infer(self, inp):
            q = self.rng.uniform(lo, hi)
            return ActionChunk(
                names=self.action_spec().names,
                horizon=self.horizon,
                dt=self.dt,
                data=tuple(float(x) for _ in range(self.horizon) for x in q),
            )

    return RandomJoints()


def load():
    return [round(x, 2) for x in os.getloadavg()]


def rate(outcomes):
    n = sum(o == "success" for o in outcomes)
    return {"success": n, "episodes": len(outcomes), "rate": n / len(outcomes), "outcomes": list(outcomes)}


def cli(*args):
    from rplat.cli import build_app

    r = CliRunner().invoke(build_app(), [*args, "--json"])
    assert r.exit_code == 0, r.output
    return json.loads(r.output)


def test_a10_live_proof(tmp_path, monkeypatch):
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.schema import Checkpoint, new_id
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    p = Platform.ephemeral(home)
    report: dict = {"host_load_at_start": load()}

    # 1. expert episodes, recorded through A06's loop
    t0, l0 = time.perf_counter(), load()
    sessions, seed, recorded = [], 0, []

    def record(n):
        nonlocal seed
        reset_stations()
        r = run_sim_session(
            p,
            SimWiring(control_hz=RATE),
            episodes=n,
            workspace_id=WS,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
            seed=seed,
            episode_s=12.0,
            policy_name="scripted",
        )
        assert r.stopped is None, r.stopped
        sessions.append(r.session_id)
        recorded.extend(e.outcome for e in r.episodes)
        seed += n

    for _ in range(5):
        record(10)
    rev = build_revision(p, sessions, name="a10-live-0", steps=STEPS)
    for _ in range(10):  # no split step: every episode of the revision trains
        if len(rev.revision.episode_ids) >= EXPERT:
            break
        record(1)
        rev = build_revision(p, sessions, name=f"a10-live-{len(sessions)}", steps=STEPS)
    trained_on = rev.revision.episode_ids
    assert len(trained_on) == EXPERT
    report["expert"] = {
        "recorded": seed,
        "sessions": len(sessions),
        "revision": rev.revision.id,
        "trained_episodes": len(trained_on),
        "refused": dict(rev.dropped),
        "expert_success_recorded": rate(recorded),
        "seconds": round(time.perf_counter() - t0, 1),
        "load_before": l0,
        "load_after": load(),
    }

    # 2. rplat train
    member = new_id("mem")
    l0, t0 = load(), time.perf_counter()
    out = cli("train", "--revision", rev.revision.id, "--recipe", str(RECIPE), "--member", member)
    report["train"] = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "job_s": out["seconds"],
        "load_before": l0,
        "load_after": load(),
        "checkpoint_id": out["checkpoint_id"],
        "metrics": out["metrics"],
        "frames": out["frames"],
        "episodes": out["episodes"],
    }
    ck_id = out["checkpoint_id"]
    assert report["train"]["wall_s"] < 120, "training on 50 episodes must take under 2 minutes"

    # 3. latency on this host, then the trained policy on sim6 through rplat run
    l0 = load()
    lat_out = cli("checkpoint", "latency", ck_id, "--calls", "1000")
    report["latency"] = {**lat_out, "load_before": l0, "load_after": load()}
    assert lat_out["p99_ms"] <= 500.0 / RATE

    bc, ticks, flags, jitter, skipped = [], 0, {}, [], 0
    l0 = load()
    for s in EVAL_SEEDS:
        reset_stations()
        r = cli("run", "--station", "sim6", "--checkpoint", ck_id, "--episodes", "1", "--seed", str(s))
        e = r["episodes"][0]
        bc.append(e["outcome"])
        ticks += e["ticks"]
        skipped += e["skipped"]
        jitter.append(r["jitter"]["lateness_ms"])  # tick lateness from the recorded file, per session
        for k, v in e["flags"].items():
            flags[k] = flags.get(k, 0) + v
    report["bc"] = {
        **rate(bc),
        "seeds": list(EVAL_SEEDS),
        "clock": "real",
        "ticks": ticks,
        "skipped_ticks": skipped,
        "flags": flags,
        "tick_lateness_ms": {
            "worst_p50": max(j["p50"] for j in jitter),
            "worst_p99": max(j["p99"] for j in jitter),
            "max": max(j["max"] for j in jitter),
        },
        "load_before": l0,
        "load_after": load(),
    }

    # 4. the random baseline and the scripted expert: same seeds, same real-clock `rplat run` path as the trained one
    from rplat import slots
    from rplat.station import loop as loop_mod

    real_scripted, real_ensure = loop_mod.scripted_policy, loop_mod.ensure_checkpoint
    eq = slots.create("robot", "sim6", role="follower", control_hz=RATE).equipment()
    swap: dict = {}

    def policy_for_run(role, rate_hz, horizon=10):  # test-only entry point: the random baseline in place of scripted
        return (
            _random_policy(eq, swap["seed"], horizon, 1.0 / rate_hz) if swap else real_scripted(role, rate_hz, horizon)
        )

    def checkpoint_for_run(meta, task, policy, adapter, steps_per_call):
        return real_ensure(meta, task, policy, "random" if swap else adapter, steps_per_call)

    monkeypatch.setattr(loop_mod, "scripted_policy", policy_for_run)
    monkeypatch.setattr(loop_mod, "ensure_checkpoint", checkpoint_for_run)
    runs: dict = {"random": [], "scripted": []}
    l0 = load()
    for s in EVAL_SEEDS:
        for name in ("random", "scripted"):
            reset_stations()
            swap.clear()
            if name == "random":
                swap["seed"] = RANDOM_SEED + s
            r = cli("run", "--station", "sim6", "--policy", "scripted", "--episodes", "1", "--seed", str(s))
            e = r["episodes"][0]
            assert p.meta.get(Checkpoint, r["checkpoint_id"]).policy_adapter == name  # what actually ran
            runs[name].append((e["outcome"], e["ticks"], r["jitter"]["lateness_ms"]))
    swap.clear()
    for name in ("random", "scripted"):
        outs = runs[name]
        report[name] = {
            **rate([o for o, _, _ in outs]),
            "seeds": list(EVAL_SEEDS),
            "clock": "real",
            "path": "rplat run --policy scripted (random: policy swapped in by the test)",
            "ticks": sum(t for _, t, _ in outs),
            "tick_lateness_ms": {
                "worst_p99": max(j["p99"] for _, _, j in outs),
                "max": max(j["max"] for _, _, j in outs),
            },
        }
    report["random"]["policy_seed"] = f"{RANDOM_SEED} + episode seed"
    report["baselines_load"] = {"before": l0, "after": load()}
    report["checkpoint"] = p.meta.get(Checkpoint, ck_id).model_dump(mode="json")["execution"]["extra"]
    report["host_load_at_end"] = load()

    if os.environ.get("RPLAT_A10_LIVE_OUT"):
        Path(os.environ["RPLAT_A10_LIVE_OUT"]).write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: report[k] for k in ("train", "latency", "bc", "random", "scripted")}, indent=2, default=str))
    assert report["bc"]["rate"] > report["random"]["rate"]
