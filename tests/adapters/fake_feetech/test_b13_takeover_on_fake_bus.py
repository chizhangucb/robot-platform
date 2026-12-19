"""The live substitute for B13: the full takeover flow with the fake Feetech bus as both follower and leader, the
real-flagged SO-101 adapters on it, on a real clock. It completes; every follower write is a System 0 command and
moves no joint further than System 0's step limit at the wire; leader auto-sync obeys the same bound; leader torque
goes on for the sync, off at release and on again at the handback, nothing else."""

import numpy as np
import pytest
from b13_kit import FULL, EveryStation, rad_per_tick, run_takeover

from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION
from rplat.adapters.robot._feetech import ADDR_GOAL, ADDR_TORQUE, SYNC_WRITE, parse_calibration


def sync_goals(bus):
    out = []
    for inst, p, _ in bus.log:
        if inst == SYNC_WRITE and p[0] == ADDR_GOAL:
            out.append({p[k]: p[k + 1] | (p[k + 2] << 8) for k in range(2, len(p), 3)})
    return out


CAL = {j.servo: j for j in parse_calibration(FAKE_CALIBRATION)}
TOL = rad_per_tick()  # one tick of rounding (the gripper's tick is smaller in its own units)


def worst_step(goals):
    """The largest move of any joint between two goal writes next to each other, in the joint's own units."""
    worst = 0.0
    for a, b in zip(goals, goals[1:]):
        worst = max(worst, max(abs(CAL[s].to_units(b[s]) - CAL[s].to_units(a[s])) for s in a))
    return worst


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT, reset_stations

    reset_stations()
    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    mp.setattr(SPENT, "_stations", EveryStation(store.key))
    try:
        yield run_takeover(tmp_path_factory.mktemp("b13"))
    finally:
        mp.undo()
        reset_stations()


def test_the_takeover_completes_through_every_state(run):
    assert run["result"].end_reason == "finished"
    assert [e["to"] for e in run["machine"].log] == FULL
    assert run["s0"].real and len(run["tokens"]) == 1  # a real rig: it started on a person's token
    assert not run["s0"].latched and run["s0"].holds == []


def test_every_follower_write_is_a_system_0_command_within_its_step_limit(run):
    goals = sync_goals(run["follower_bus"])
    assert len(goals) == run["s0"].arm_writes > 100
    step = float(np.max(run["limits"].max_step))
    assert worst_step(goals) <= step + TOL
    assert run["follower_bus"].writes(ADDR_TORQUE) == 6  # torque on once, at the start, through System 0


def test_leader_auto_sync_obeys_the_follower_bounds_and_torque_is_off_only_in_the_persons_hand(run):
    goals = sync_goals(run["leader_bus"])
    assert goals, "the leader was driven to the follower"
    assert worst_step(goals) <= float(np.max(run["limits"].max_step)) + TOL
    torque = [e["on"] for e in run["leader"].events if e["type"] == "torque"]
    assert torque == [True, False, True]
    assert run["leader_bus"].writes(ADDR_TORQUE) == 18
    assert [s.regs[ADDR_TORQUE] for s in run["leader_bus"].servos.values()] == [1] * 6  # held after the handback


def test_the_recording_shows_no_jump_at_any_handover(run):
    frac = run["report"]["arms"]["follower"]["max_step_fraction"]
    assert frac["commanded"] <= 1.0 + 1e-9 and frac["applied"] <= 1.0 + 1e-9


def _cancel_in_blend_in(machine, leader):
    real = leader.read

    def read():
        if machine.state == "blend_in":
            machine.request_handback()
        return real()

    leader.read = read


def _let_go(state):
    def script(machine, leader):
        leader.pedal = lambda: machine.state != state  # the person's pedal comes up in ``state``

    return script


@pytest.mark.parametrize(
    "script,out",
    [
        (_cancel_in_blend_in, "wait_policy"),
        (_let_go("blend_in"), "wait_policy"),
        (_let_go("correcting"), "handback"),
    ],
    ids=["cancel_in_blend_in", "let_go_in_blend_in", "let_go_in_correcting"],
)
def test_a_cancel_or_a_let_go_after_release_leaves_the_leader_held_on_the_bus(tmp_path, script, out):
    from rplat.adapters.meta.fake import FakeMetaStore
    from rplat.safety import SPENT, reset_stations

    mp = pytest.MonkeyPatch()
    reset_stations()
    store = FakeMetaStore().spent_tokens()
    SPENT.bind(store)
    mp.setattr(SPENT, "_stations", EveryStation(store.key))
    try:
        run = run_takeover(tmp_path, operator=(1.0, 99.0), episode_s=4.0, script=script)
    finally:
        mp.undo()
        reset_stations()
    assert run["result"].end_reason == "finished" and not run["s0"].latched
    log = run["machine"].log
    s = [e["to"] for e in log]
    assert s[-1] == "autonomous" and s[s.index("blend_in") + (3 if out == "handback" else 1)] == out
    assert next(e for e in log if e["to"] == "blend_in")["leader_torque"] == "off"  # released into the hand
    assert next(e for e in log if e["to"] == out)["leader_torque"] == "on"
    assert [e["on"] for e in run["leader"].events if e["type"] == "torque"] == [True, False, True]
    assert [s.regs[ADDR_TORQUE] for s in run["leader_bus"].servos.values()] == [1] * 6  # the bus says held
