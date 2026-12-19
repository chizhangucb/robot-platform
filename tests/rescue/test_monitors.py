"""The three monitors on synthetic ticks: a stuck arm is caught within its time bound and not before, a finished
task holding still is not stuck, the failing share and the drift alarm fire once per bout, and anything a monitor
cannot read becomes a named monitor_fault alert instead of an exception in the loop."""
import numpy as np
import pytest

from rplat.rescue.monitors import (
    DriftAlarm,
    DriftBaseline,
    FailingMonitor,
    MonitorTap,
    StuckMonitor,
    Tick,
    default_monitors,
)

PERIOD = 20_000_000  # 50 Hz, ns
T0 = 1_000_000_000


def tick(k, q, *, source="policy", phase="autonomous", flags=(), applied=None):
    q = np.asarray(q, dtype=float)
    return Tick(T0 + k * PERIOD, q, q.copy(), q.copy() if applied is None else np.asarray(applied, dtype=float),
                source, phase, tuple(flags))


def run(mon, ticks):
    out = []
    for t in ticks:
        a = mon.on_tick(t)
        if a is not None:
            out.append((t.t_ns, a))
    return out


def moving_then_still(n_move, n_still, step=0.02):
    q = np.zeros(6)
    for k in range(n_move):
        q = q + step
        yield k, q.copy()
    for k in range(n_move, n_move + n_still):
        yield k, q.copy()


# ---------------------------------------------------------------- stuck


def test_a_seeded_stuck_arm_is_caught_within_its_time_bound():
    window_s = 2.0
    mon = StuckMonitor(window_s=window_s, min_motion=0.01)
    seen = run(mon, [tick(k, q) for k, q in moving_then_still(50, 300)])
    assert len(seen) == 1
    t, a = seen[0]
    stopped_at = T0 + 49 * PERIOD  # the last tick it moved
    assert a.monitor == "stuck" and a.severity == "error"
    assert window_s * 1e9 <= t - stopped_at <= window_s * 1e9 + PERIOD, (t - stopped_at) / 1e9
    assert "2.00 s" in a.cause and a.detail["still_s"] == pytest.approx(2.0)


def test_slow_steady_motion_is_not_stuck_and_a_tiny_wobble_is():
    slow = StuckMonitor(window_s=1.0, min_motion=0.01)
    q = np.zeros(6)
    ticks = []
    for k in range(400):
        q = q + 0.0006  # 0.03 rad/s: past min_motion every 17 ticks
        ticks.append(tick(k, q))
    assert run(slow, ticks) == []
    wobble = StuckMonitor(window_s=1.0, min_motion=0.01)
    rng = np.random.default_rng(0)
    seen = run(wobble, [tick(k, rng.uniform(-0.004, 0.004, 6)) for k in range(200)])
    assert len(seen) == 1


def test_a_finished_task_holding_still_is_not_stuck_but_a_failing_check_is():
    done = StuckMonitor(window_s=1.0, done=lambda: True)
    assert run(done, [tick(k, q) for k, q in moving_then_still(10, 200)]) == []

    def broken():
        raise RuntimeError("sim gone")

    bad = StuckMonitor(window_s=1.0, done=broken)
    (_, a), = run(bad, [tick(k, q) for k, q in moving_then_still(10, 200)])
    assert "task check failed" in a.cause and "sim gone" in a.cause
    notdone = StuckMonitor(window_s=1.0, done=lambda: None)  # not a clear True: not done
    assert len(run(notdone, [tick(k, q) for k, q in moving_then_still(10, 200)])) == 1


def test_only_policy_ticks_count_and_others_start_the_window_over():
    mon = StuckMonitor(window_s=1.0)
    still = np.zeros(6)
    ticks = [tick(k, still, source="human", phase="correcting") for k in range(200)]
    assert run(mon, ticks) == []
    ticks = [tick(k, still) for k in range(200, 240)] + [tick(240, still, phase="blend", source="policy")] + \
            [tick(k, still) for k in range(241, 280)]
    assert run(mon, ticks) == []  # 40 + 39 ticks still, each under 1 s, split by a blend tick
    assert len(run(mon, [tick(k, still) for k in range(280, 340)])) == 1


def test_it_fires_once_per_still_spell_and_again_after_moving():
    mon = StuckMonitor(window_s=0.5)
    q = np.zeros(6)
    ticks = [tick(k, q) for k in range(100)]
    ticks += [tick(100, q + 0.5)] + [tick(k, q + 0.5) for k in range(101, 200)]
    assert len(run(mon, ticks)) == 2


@pytest.mark.parametrize("kw", [{"window_s": 0}, {"window_s": float("nan")}, {"min_motion": -1}, {"window_s": True}])
def test_bad_settings_are_refused(kw):
    with pytest.raises(ValueError):
        StuckMonitor(**kw)


# ---------------------------------------------------------------- failing


def test_failing_fires_when_system0_keeps_changing_the_rows_and_rearms_after():
    mon = FailingMonitor(window_s=1.0, max_fraction=0.3, min_ticks=10)
    q = np.zeros(6)
    clean = [tick(k, q) for k in range(60)]
    assert run(mon, clean) == []
    bad = [tick(k, q, flags=("clamped",) if k % 2 else ()) for k in range(60, 120)]
    seen = run(mon, bad)
    assert len(seen) == 1 and "System 0" in seen[0][1].cause
    assert run(mon, [tick(k, q, flags=("stale",)) for k in range(120, 160)]) == []  # same bout: once
    assert run(mon, [tick(k, q) for k in range(160, 260)]) == []
    assert len(run(mon, [tick(k, q, flags=("clamped",)) for k in range(260, 300)])) == 1  # a new bout


def test_failing_ignores_late_rows_and_ticks_the_policy_does_not_drive():
    mon = FailingMonitor(window_s=1.0, max_fraction=0.3, min_ticks=10)
    q = np.zeros(6)
    assert run(mon, [tick(k, q, flags=("late",)) for k in range(100)]) == []
    assert run(mon, [tick(k, q, flags=("clamped",), source="human", phase="correcting")
                     for k in range(100, 200)]) == []


# ---------------------------------------------------------------- drift


def drifting(k0, n, err):
    for k in range(k0, k0 + n):
        cmd = np.full(6, 0.01 * k)
        yield Tick(T0 + k * PERIOD, cmd - 0.01 + err(k), cmd, cmd, "policy", "autonomous", ())


def test_drift_alarm_learns_a_baseline_then_warns_on_a_sustained_rise():
    rng = np.random.default_rng(1)
    mon = DriftAlarm(learn_ticks=100, z=4.0, hold_s=0.5)
    assert run(mon, drifting(0, 300, lambda k: rng.normal(0, 0.001, 6))) == []
    assert mon.baseline is not None and mon.baseline.n == 100
    seen = run(mon, drifting(300, 300, lambda k: 0.05 + rng.normal(0, 0.001, 6)))
    assert len(seen) == 1
    _, a = seen[0]
    assert a.monitor == "drift" and a.severity == "warn" and a.detail["ewma"] > a.detail["bar"]


def test_drift_alarm_with_a_given_baseline_and_none_is_refused():
    mon = DriftAlarm(baseline=DriftBaseline(0.0, 0.001, 500), hold_s=0.0)
    assert len(run(mon, drifting(0, 200, lambda k: 0.2))) == 1
    with pytest.raises(ValueError, match="exactly one"):
        DriftAlarm()
    with pytest.raises(ValueError, match="exactly one"):
        DriftAlarm(baseline=DriftBaseline(0.0, 0.001, 5), learn_ticks=10)
    with pytest.raises(ValueError):
        DriftBaseline(float("nan"), 0.1, 10)


# ---------------------------------------------------------------- the tap


class Raw:
    """A writer that records the calls it got and returns a sequence number."""

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*a, **kw):
            self.calls.append((name, a, kw))
            return len(self.calls)
        return call


def feed(tap, k, q, *, phase="autonomous", source="policy", flags=()):
    tap.action_commanded("follower", T0 + k * PERIOD, list(q))
    tap.action_applied("follower", T0 + k * PERIOD, list(q))
    tap.control_step("follower", T0 + k * PERIOD, k, control_source=source, takeover_phase=phase, flags=flags)
    tap.joint_states("follower", T0 + k * PERIOD + 1, list(q))


def test_the_tap_passes_every_call_through_and_feeds_the_monitors():
    raw, got = Raw(), []
    tap = MonitorTap(raw, [StuckMonitor(window_s=0.5)], "follower", got.append)
    assert tap.begin_episode("ep_0000000000000001", source="sim") == 1
    for k in range(60):
        feed(tap, k, [0.1] * 6)
    feed(tap, 60, [0.1] * 6)
    assert tap.event("x", {}) == len(raw.calls)  # anything else goes straight through
    assert [c[0] for c in raw.calls[:5]] == ["begin_episode", "action_commanded", "action_applied", "control_step",
                                             "joint_states"]
    assert [a.monitor for a in got] == ["stuck"] and got[0].episode_id == "ep_0000000000000001"
    assert len(tap.costs_ns) == 61


def test_an_unreadable_tick_is_a_fault_alert_never_an_exception_in_the_loop():
    raw, got = Raw(), []
    tap = MonitorTap(raw, default_monitors(), "follower", got.append)
    tap.begin_episode("ep_0000000000000001", source="sim")
    feed(tap, 0, [0.0] * 6)
    feed(tap, 1, [float("nan")] * 6)
    feed(tap, 2, [float("nan")] * 6)  # the same fault again: reported once
    assert [a.monitor for a in got] == ["monitor_fault"] and got[0].severity == "error"
    assert "finite" in got[0].cause
    assert sum(1 for c in raw.calls if c[0] == "control_step") == 3  # every record still went through


def test_a_monitor_that_raises_or_a_clock_that_goes_back_is_a_named_fault():
    raw, got = Raw(), []

    class Boom(StuckMonitor):
        def on_tick(self, t):
            raise KeyError("boom")

    tap = MonitorTap(raw, [Boom(), FailingMonitor()], "follower", got.append)
    feed(tap, 5, [0.0] * 6)
    feed(tap, 4, [0.0] * 6)
    assert {a.cause.split(":")[0] for a in got} == {"monitor stuck could not read a tick", "monitor failing could "
                                                                                            "not read a tick"}


def test_the_tap_refuses_a_bad_monitor_list():
    with pytest.raises(ValueError):
        MonitorTap(Raw(), [], "follower", print)
    with pytest.raises(ValueError):
        MonitorTap(Raw(), [StuckMonitor(), StuckMonitor()], "follower", print)


# ---------------------------------------------------------------- found in the self-check (Grok pass)


def test_failing_rearms_once_someone_else_drove_so_a_new_bout_after_a_takeover_fires():
    mon = FailingMonitor(window_s=1.0, max_fraction=0.3, min_ticks=10)
    q = np.zeros(6)
    assert len(run(mon, [tick(k, q, flags=("clamped",)) for k in range(0, 40)])) == 1
    run(mon, [tick(k, q, source="leader", phase="correcting") for k in range(40, 60)])  # a takeover
    again = run(mon, [tick(k, q, flags=("clamped",)) for k in range(60, 100)])
    assert len(again) == 1, again


def test_a_done_check_true_once_does_not_silence_the_stuck_monitor_for_the_spell():
    answers = iter([True])
    mon = StuckMonitor(window_s=2.0, min_motion=0.01, done=lambda: next(answers, False))
    seen = run(mon, [tick(k, q) for k, q in moving_then_still(10, 400)])
    assert len(seen) == 1, seen  # true at 2 s, then false: asked again a window later and it fires
    assert "task is not done" in seen[0][1].cause
