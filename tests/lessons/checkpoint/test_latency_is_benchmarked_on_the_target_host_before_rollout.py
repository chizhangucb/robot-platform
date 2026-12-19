"""Lesson: latency is benchmarked on the target host before rollout (A10). No result for this host and this artifact,
or a p99 above half the control period, and the loop refuses the checkpoint."""

import pytest
from a10_kit import RATE, loop_rig

from rplat.improve import latency as lat
from rplat.improve.checkpoint import open_checkpoint
from rplat.schema import Checkpoint
from rplat.station.executor import LoadRefused


def test_no_result_no_start_then_a_result_on_this_host_lets_it_start(trained, tmp_path):
    op = open_checkpoint(trained.platform.meta, trained.platform.blob, trained.outcome.checkpoint.id)
    with pytest.raises(LoadRefused, match="no latency result for this host"):
        loop_rig(tmp_path, op.policy, op.checkpoint)
    r = lat.benchmark(op.policy, artifact_sha256=trained.outcome.artifact_sha256, calls=lat.MIN_CALLS, warmup=5)
    assert r.p99_ms < 500.0 / RATE  # this tiny MLP is far inside half a 30 Hz period
    lat.record(trained.platform.meta, op.checkpoint.id, r)
    loop_rig(tmp_path, op.policy, trained.platform.meta.get(Checkpoint, op.checkpoint.id))


def test_a_slow_host_result_is_refused(trained, tmp_path):
    op = open_checkpoint(trained.platform.meta, trained.platform.blob, trained.outcome.checkpoint.id)
    slow = lat.LatencyResult(
        host=lat.host_id(),
        artifact_sha256=trained.outcome.artifact_sha256,
        calls=1000,
        p50_ms=10.0,
        p99_ms=20.0,
        max_ms=30.0,
        load1=1.0,
        measured_at=0.0,
    )
    lat.record(trained.platform.meta, op.checkpoint.id, slow)
    with pytest.raises(LoadRefused, match="above half the control period"):
        loop_rig(tmp_path, op.policy, trained.platform.meta.get(Checkpoint, op.checkpoint.id))
