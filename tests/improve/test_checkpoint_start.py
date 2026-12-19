"""A trained checkpoint starts only when its artifact, norm stats, execution settings and latency all check out."""

import time

import pytest
from a10_kit import RATE, WS, loop_rig, run_one

from rplat import slots
from rplat.data.session import SessionReader
from rplat.improve import latency as lat
from rplat.improve.checkpoint import CheckpointRefused, open_checkpoint, open_for_station, start_problems
from rplat.schema import Checkpoint, NormStats
from rplat.slots import ArmProfile, EquipmentProfile, JointSpec
from rplat.station.executor import LoadRefused
from rplat.station.loop import checkpoint_for


def ck_of(t):
    return t.platform.meta.get(Checkpoint, t.outcome.checkpoint.id)


def opened(t):
    return open_checkpoint(t.platform.meta, t.platform.blob, t.outcome.checkpoint.id)


def result(t, *, host=None, p99=0.2, calls=1000, sha=None):
    return lat.LatencyResult(
        host=host or lat.host_id(),
        artifact_sha256=sha or t.outcome.artifact_sha256,
        calls=calls,
        p50_ms=p99 / 2,
        p99_ms=p99,
        max_ms=p99 * 2,
        load1=1.0,
        measured_at=time.time(),
    )


def measured(t, **kw):
    return lat.record(t.platform.meta, t.outcome.checkpoint.id, result(t, **kw))


def equipment(rate=RATE, joints=None, spaces=("joint_position",), role="follower"):
    from rplat.adapters.robot.sim6 import SO101_JOINTS

    names = joints or SO101_JOINTS
    return EquipmentProfile(
        arms=(
            ArmProfile(
                role=role,
                joints=tuple(JointSpec(n, -2.0, 2.0) for n in names),
                command_spaces=spaces,
                rate_hz=rate,
                serial="sim",
            ),
        )
    )


# ---------------------------------------------------------------- loading


def test_a_good_checkpoint_opens(trained):
    op = opened(trained)
    assert op.policy.artifact_sha256 == trained.outcome.artifact_sha256
    assert op.stats.id == op.checkpoint.execution.norm_stats_id


@pytest.mark.parametrize(
    "tamper, why",
    [
        (
            lambda t, ck: t.platform.blob.put(ck.artifact_key, t.platform.blob.get(ck.artifact_key)[:-1] + b"\0"),
            "sha256",
        ),
        (lambda t, ck: t.platform.blob.delete(ck.artifact_key), "missing"),
        (lambda t, ck: t.platform.meta.update(Checkpoint, ck.id, artifact_key=None), "artifact_key"),
    ],
)
def test_a_changed_or_missing_artifact_is_refused(trained, tamper, why):
    tamper(trained, ck_of(trained))
    with pytest.raises(CheckpointRefused, match=why):
        opened(trained)


def test_an_artifact_key_pointed_at_another_artifact_is_refused(trained):
    other = slots.create("policy", "bc_mlp", seed=5)
    other.load(None)
    trained.platform.blob.put("checkpoints/other.bcmlp", other.to_bytes())
    trained.platform.meta.update(Checkpoint, trained.outcome.checkpoint.id, artifact_key="checkpoints/other.bcmlp")
    with pytest.raises(CheckpointRefused, match="sha256"):
        opened(trained)


def test_missing_or_changed_norm_stats_are_refused(trained):
    ns = trained.platform.meta.get(NormStats, ck_of(trained).execution.norm_stats_id)
    trained.platform.blob.put(ns.artifact_key, trained.platform.blob.get(ns.artifact_key) + b"\n")
    with pytest.raises(CheckpointRefused, match="do not match the recorded digest"):
        opened(trained)
    trained.platform.blob.delete(ns.artifact_key)
    with pytest.raises(CheckpointRefused, match="is missing"):
        opened(trained)


def test_a_norm_stats_record_that_is_gone_is_refused(trained, tmp_path):
    import sqlite3

    ns_id = ck_of(trained).execution.norm_stats_id
    db = sqlite3.connect(trained.platform.home / "meta.db")
    tables = [r[0] for r in db.execute("select name from sqlite_master where type='table'")]
    removed = 0
    for tb in tables:
        cols = [r[1] for r in db.execute(f"pragma table_info({tb})")]
        if "id" in cols:
            removed += db.execute(f"delete from {tb} where id = ?", (ns_id,)).rowcount
    db.commit()
    db.close()
    assert removed == 1
    with pytest.raises(CheckpointRefused, match=f"norm stats {ns_id} are missing"):
        open_checkpoint(trained.platform.meta.reopen(), trained.platform.blob, trained.outcome.checkpoint.id)


# ---------------------------------------------------------------- execution settings


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"rate_hz": 50.0}, "control rate"),
        ({"steps_per_call": 3}, "chunk execution"),
        ({"equipment": equipment(joints=("a", "b", "c", "d", "e", "f"))}, "joints"),
        ({"equipment": equipment(spaces=("joint_velocity",))}, "action space"),
        ({"equipment": equipment(role="follower_left")}, "arm"),
    ],
)
def test_changed_execution_settings_are_refused_with_the_reason(trained, kw, why):
    op = opened(trained)
    measured(trained)
    ck = ck_of(trained)
    args = {"equipment": equipment(), "rate_hz": RATE, "steps_per_call": ck.execution.steps_per_call} | kw
    assert any(why in p for p in start_problems(ck, op.policy, **args))
    assert (
        start_problems(ck, op.policy, equipment=equipment(), rate_hz=RATE, steps_per_call=ck.execution.steps_per_call)
        == []
    )


def test_the_loop_refuses_changed_execution_settings(trained, tmp_path):
    op = opened(trained)
    measured(trained)
    ck = ck_of(trained)
    with pytest.raises(LoadRefused, match="chunk execution"):
        loop_rig(tmp_path, op.policy, ck, steps_per_call=ck.execution.steps_per_call + 1)
    with pytest.raises(LoadRefused, match="control rate"):
        loop_rig(tmp_path, op.policy, ck, rate=50.0)


def test_a_policy_holding_another_artifact_is_refused_by_the_loop(trained, tmp_path):
    op = opened(trained)
    measured(trained)
    other = slots.create("policy", "bc_mlp", horizon=op.policy.horizon, dt=op.policy.dt)
    other.load_bytes(op.policy.to_bytes()[:-8] + bytes(8))  # same shapes, other weights
    with pytest.raises(LoadRefused, match="does not hold checkpoint"):
        loop_rig(tmp_path, other, ck_of(trained))


# ---------------------------------------------------------------- latency


def test_the_loop_refuses_a_checkpoint_with_no_latency_result(trained, tmp_path):
    op = opened(trained)
    with pytest.raises(LoadRefused, match="no latency result for this host"):
        loop_rig(tmp_path, op.policy, ck_of(trained))
    measured(trained)
    rig = loop_rig(tmp_path, op.policy, ck_of(trained))  # now it starts
    rig.loop.setup()
    res = run_one(rig, seed=3)
    rig.loop.close()
    rig.writer.close()
    assert res.end_reason == "finished" and res.ticks > 0


def test_a_result_from_another_host_or_an_older_artifact_does_not_count(trained, tmp_path):
    op = opened(trained)
    measured(trained, host="h0000000000000000")
    with pytest.raises(LoadRefused, match="other hosts"):
        loop_rig(tmp_path, op.policy, ck_of(trained))
    older = "0" * 64
    trained.platform.meta.update(
        Checkpoint,
        trained.outcome.checkpoint.id,
        metrics={**ck_of(trained).metrics, **result(trained, sha=older).metrics()},
    )
    with pytest.raises(LoadRefused, match="another artifact"):
        loop_rig(tmp_path, op.policy, ck_of(trained))


def test_a_result_over_half_the_period_or_with_too_few_calls_is_refused(trained):
    budget = 500.0 / RATE
    measured(trained, p99=budget + 0.01)
    assert "above half the control period" in lat.latency_problem(ck_of(trained), rate_hz=RATE)
    measured(trained, p99=budget - 0.01)
    assert lat.latency_problem(ck_of(trained), rate_hz=RATE) is None
    measured(trained, calls=10)
    assert "fewer than" in lat.latency_problem(ck_of(trained), rate_hz=RATE)


def test_a_result_for_another_artifact_is_not_stored(trained):
    with pytest.raises(lat.LatencyRefused):
        lat.record(trained.platform.meta, trained.outcome.checkpoint.id, result(trained, sha="1" * 64))


def test_two_hosts_recording_at_once_both_keep_their_result(trained, monkeypatch):
    meta = trained.platform.meta
    real = meta.put_expecting
    raced = {"n": 0}

    def put_expecting(rec, version):
        if raced["n"] == 0:  # host B's write lands between host A's read and A's write
            raced["n"] = 1
            real(
                meta.get(Checkpoint, rec.id).model_copy(
                    update={
                        "metrics": {
                            **meta.get(Checkpoint, rec.id).metrics,
                            **result(trained, host="hbbbbbbbbbbbbbbbb").metrics(),
                        }
                    }
                ),
                version,
            )
        return real(rec, version)

    monkeypatch.setattr(meta, "put_expecting", put_expecting)
    measured(trained, host="haaaaaaaaaaaaaaaa")
    m = ck_of(trained).metrics
    assert any(k.startswith("latency/haaaaaaaaaaaaaaaa/") for k in m)
    assert any(k.startswith("latency/hbbbbbbbbbbbbbbbb/") for k in m)


def test_benchmark_measures_only_the_policy_holding_the_artifact(trained):
    op = opened(trained)
    r = lat.benchmark(op.policy, artifact_sha256=trained.outcome.artifact_sha256, calls=200, warmup=5)
    assert r.calls == 200 and 0 < r.p50_ms <= r.p99_ms <= r.max_ms and r.host == lat.host_id()
    with pytest.raises(lat.LatencyRefused):
        lat.benchmark(op.policy, artifact_sha256="2" * 64, calls=200)


def test_the_host_id_changes_with_what_makes_timings_comparable():
    f = lat.host_facts()
    assert lat.host_id(f) == lat.host_id(dict(f))
    for k in f:
        assert lat.host_id({**f, k: f[k] + "x"}) != lat.host_id(f)


# ---------------------------------------------------------------- running it


def test_an_untrained_configured_checkpoint_needs_no_latency(tmp_path):
    from a10_kit import WS as ws

    p = slots.create("policy", "scripted", arm="follower", dt=1 / RATE)
    ck = checkpoint_for(p, "scripted", 5, task_id="task_0000000000000000", workspace_id=ws)
    assert start_problems(ck, p, equipment=equipment(), rate_hz=RATE, steps_per_call=5) == []


def test_a_policy_that_raises_holds_and_ends_the_episode_through_the_loops_path(trained, tmp_path):
    from rplat.station.executor import PolicyError

    op = opened(trained)
    measured(trained)
    calls = {"n": 0}
    real = op.policy.infer

    def flaky(inp):
        calls["n"] += 1
        if calls["n"] > 3:  # warm-up and the first calls pass, then it raises
            raise RuntimeError("boom")
        return real(inp)

    op.policy.infer = flaky
    rig = loop_rig(tmp_path, op.policy, ck_of(trained))
    rig.loop.setup()
    with pytest.raises(PolicyError, match="boom"):
        run_one(rig, seed=1)
    rig.loop.close()
    rig.writer.close()
    assert rig.s0.latch.is_set and "boom" in rig.s0.latch.reason  # held, nothing more sent
    ends = [e for e in SessionReader(rig.path).events() if e["type"] == "episode_end"]
    assert [e["data"]["reason"] for e in ends] == ["aborted"]


def test_a_late_policy_runs_late_and_stale_rows_not_crashes(trained, tmp_path):
    op = opened(trained)
    measured(trained)
    rig = loop_rig(tmp_path, op.policy, ck_of(trained), sim_latency_s=0.4)  # 12 ticks at 30 Hz
    rig.loop.setup()
    res = run_one(rig, seed=2)
    rig.loop.close()
    rig.writer.close()
    assert res.end_reason == "finished"
    assert res.flags.get("late", 0) + res.flags.get("stale", 0) > 0


def test_a_trained_checkpoint_runs_on_sim6_by_id(trained):
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session

    measured(trained)
    r = run_sim_session(
        trained.platform,
        SimWiring(control_hz=RATE),
        episodes=1,
        workspace_id=WS,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
        seed=7,
        episode_s=1.0,
        checkpoint_id=trained.outcome.checkpoint.id,
    )
    assert r.stopped is None and r.checkpoint_id == trained.outcome.checkpoint.id
    loads = [e["data"] for e in SessionReader(r.path).events() if e["type"] == "policy_load"]
    assert loads[0]["norm_stats_id"] == ck_of(trained).execution.norm_stats_id


def test_run_sim_session_refuses_a_checkpoint_without_latency_before_anything_moves(trained):
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session

    before = len(list((trained.platform.home / "sessions").iterdir()))
    with pytest.raises(LoadRefused, match="latency"):
        run_sim_session(
            trained.platform,
            SimWiring(control_hz=RATE),
            episodes=1,
            workspace_id=WS,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
            checkpoint_id=trained.outcome.checkpoint.id,
        )
    assert len(list((trained.platform.home / "sessions").iterdir())) == before


def test_open_for_station_names_every_reason(trained):
    from rplat.station import snapshot as snap

    station = snap.ensure_station(trained.platform.meta, "sim6", WS)
    s = snap.current_snapshot(trained.platform.meta, station)
    with pytest.raises(CheckpointRefused) as e:
        open_for_station(
            trained.platform.meta,
            trained.platform.blob,
            trained.outcome.checkpoint.id,
            equipment=equipment(joints=("a", "b", "c", "d", "e", "f")),
            snapshot=s,
            workspace_id=WS,
        )
    msg = str(e.value)
    assert "joints" in msg and "latency" in msg
    with pytest.raises(CheckpointRefused, match="another workspace"):
        open_for_station(
            trained.platform.meta,
            trained.platform.blob,
            trained.outcome.checkpoint.id,
            equipment=equipment(),
            snapshot=s,
            workspace_id="ws_0000000000000001",
        )
