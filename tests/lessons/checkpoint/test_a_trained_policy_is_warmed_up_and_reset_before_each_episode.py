"""Lesson: warm-up before start, policy state reset at every episode (A10 on A06's loop). The trained policy's first
call happens before the episode starts and is recorded; every episode starts from a reset policy."""
from a10_kit import loop_rig, run_one

from rplat.data.session import SessionReader
from rplat.improve import latency as lat
from rplat.improve.checkpoint import open_checkpoint
from rplat.schema import Checkpoint


def test_each_episode_is_preceded_by_a_warm_up_and_a_reset(trained, tmp_path):
    op = open_checkpoint(trained.platform.meta, trained.platform.blob, trained.outcome.checkpoint.id)
    lat.record(trained.platform.meta, op.checkpoint.id,
               lat.benchmark(op.policy, artifact_sha256=trained.outcome.artifact_sha256, calls=lat.MIN_CALLS, warmup=5))
    resets = []
    real = op.policy.reset

    def counted():
        resets.append(1)
        real()

    op.policy.reset = counted
    rig = loop_rig(tmp_path, op.policy, trained.platform.meta.get(Checkpoint, op.checkpoint.id), episode_s=0.5)
    rig.loop.setup()
    for s in (1, 2):
        rig.robot.reset_scene(None)
        run_one(rig, seed=s)
    rig.loop.close()
    rig.writer.close()
    ev = [e["type"] for e in SessionReader(rig.path).events() if e["type"] in ("policy_warmup", "episode_start")]
    assert ev == ["policy_warmup", "episode_start", "policy_warmup", "episode_start"]
    assert len(resets) >= 2
