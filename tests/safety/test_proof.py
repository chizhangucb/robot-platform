"""The F08 live and perf proofs, sized for CI. Full runs: ``uv run python -m rplat.safety.proof live|perf``."""

from rplat.safety.proof import PERF_BUDGET_US, live, perf


def test_live_100hz_out_of_range_then_hang():
    r = live(hz=100.0, ticks=60, watchdog_s=0.1)
    assert r["out_of_range_targets"] > 0
    assert r["sent_equals_applied"] and r["inside_joint_limits"] and r["inside_step_limit"] and r["inside_speed_limit"]
    assert r["hold_reason"].startswith("watchdog") and 0.1 <= r["hold_after_s"] < 0.2  # loose: shared CI runners
    assert r["sent_after_hold"] == 0 and r["latch_set"] and r["refused_after_hold"]


def test_perf_added_time_per_command():
    r = perf(n=20_000)
    assert r["added_median_us"] < PERF_BUDGET_US, r
