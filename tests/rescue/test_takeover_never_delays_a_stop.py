"""Nothing in a takeover can make a stop or a hold wait. Every leader call the takeover makes through System 0 (the
torque on at the start, the leader read of the first sync, every sync write, the torque off at release) is stalled
here while another thread holds System 0: the hold returns at once and the latch is set at once, and no leader or arm
write starts after it but torque on (the safe direction, taken latched: ADR 0022), which the stalled torque off at
release then gets, so the leader is never left limp. Before the fix each of these held System 0's lock across the
leader I/O, and the hold waited a quarter of the watchdog time for it."""

import threading
import time

import pytest
from takeover_kit import ScriptedOperator, rig

from rplat.station.loop import Stopped

SITES = {
    # site: (device method, when it is the call to stall)
    "torque_on": ("torque_leader", lambda m, a: a == (True,)),
    "first_sync_read": ("read", lambda m, a: m.state == "sync"),  # System 0's: sync_leader reads before the machine
    "sync_write": ("sync_to", lambda m, a: m.state == "sync"),
    "cue_write": ("sync_to", lambda m, a: m.state == "cued"),
    "torque_off": ("torque_leader", lambda m, a: a == (False,)),
}


@pytest.mark.parametrize("site", list(SITES))
def test_a_stalled_leader_call_never_delays_a_hold(tmp_path, site):
    r = rig(tmp_path, operator=ScriptedOperator(0.5, 1.0), episode_s=6.0)
    name, when = SITES[site]
    real = getattr(r.device, name)
    seen: dict = {}
    calls: list = []

    def hold():
        t0 = time.monotonic()
        r.s0.hold("operator stop while the leader is stalled")
        seen["hold_s"] = time.monotonic() - t0

    def stalled(*a):
        if name != "read":
            calls.append((name, a, r.s0.latched))
        if not seen and when(r.machine, a):
            seen["writes"] = r.s0.arm_writes
            th = threading.Thread(target=hold)
            th.start()
            th.join(2.0)  # the leader call stalls until the hold is done (2 s at most)
            seen["latched_in_stall"] = r.s0.latched
        return real(*a)

    setattr(r.device, name, stalled)
    with pytest.raises(Stopped):
        r.run()
    assert seen, f"the {site} call never came"
    assert seen["latched_in_stall"] is True  # latched while the leader call was still stalled
    assert seen["hold_s"] < r.limits.watchdog_s / 8, seen  # never the quarter watchdog wait on System 0's lock
    assert r.s0.arm_writes == seen["writes"]  # no arm write after the hold
    after = [c[:2] for c in calls if c[2]]
    on_after = [("torque_leader", (True,))] if site == "torque_off" else []  # off went out: on again after the stop
    assert after == on_after, f"leader writes started after the latch: {after}"
    if site == "torque_off":
        assert r.device.torque is True
