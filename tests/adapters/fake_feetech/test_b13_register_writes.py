"""Register writes are transactional and read back; a failed or mismatched read-back rolls back and refuses by name.
Torque writes are explicit (connect and disconnect write nothing) and logged with what they read back."""

import pytest

from rplat.adapters.robot._fake_feetech import FAKE_CALIBRATION, FakeFeetechBus
from rplat.adapters.robot._feetech import (
    ADDR_GOAL,
    ADDR_TORQUE,
    READ,
    WRITE,
    FeetechBus,
    RegisterWriteRefused,
    RegWrite,
    parse_calibration,
    unword,
    word,
)
from rplat.adapters.robot.so101 import SO101FakeBus
from rplat.adapters.teleop.so101_leader import SO101LeaderFakeBus


def regs(fake, servo, addr, n=2):
    return bytes(fake.servos[servo].regs[addr : addr + n])


def test_a_mismatched_read_back_rolls_every_register_back_and_refuses_by_name():
    fake = FakeFeetechBus.so101()
    b = FeetechBus(fake)
    fake.stick(3, ADDR_GOAL)
    before = {s: regs(fake, s, ADDR_GOAL) for s in (1, 2, 3)}
    with pytest.raises(RegisterWriteRefused, match="servo 3 register 42 reads back .* rolled back") as e:
        b.transact([RegWrite(s, ADDR_GOAL, word(2500)) for s in (1, 2, 3)], what="test")
    assert e.value.rolled_back is True
    assert {s: regs(fake, s, ADDR_GOAL) for s in (1, 2, 3)} == before


def goal_writes(fake, servo):
    return sum(1 for i, p, s in fake.log if i == WRITE and s == servo and p[0] == ADDR_GOAL)


def test_a_read_back_that_never_comes_rolls_back_and_refuses():
    fake = FakeFeetechBus.so101()
    seen = []
    b = FeetechBus(fake, on_event=seen.append)

    def before_(servo, inst, params):  # the first read-back of servo 2's goal is lost
        if servo == 2 and inst == READ and params[0] == ADDR_GOAL and goal_writes(fake, 2) == 1:
            fake.mute(1)

    fake.before = before_
    before = regs(fake, 1, ADDR_GOAL)
    with pytest.raises(RegisterWriteRefused, match="BusTimeout") as e:
        b.transact([RegWrite(s, ADDR_GOAL, word(2500)) for s in (1, 2)], what="test")
    assert e.value.rolled_back is True, str(e.value)
    assert regs(fake, 1, ADDR_GOAL) == before and regs(fake, 2, ADDR_GOAL) == before
    assert [x["type"] for x in seen].count("rollback") == 2 and "bus_fault" in [x["type"] for x in seen]


def test_a_rollback_that_cannot_land_says_the_state_is_unknown():
    fake = FakeFeetechBus.so101()
    b = FeetechBus(fake)
    fake.stick(2, ADDR_GOAL)

    def before_(servo, inst, params):  # the rollback's write to servo 2 finds the port gone
        if servo == 2 and inst == WRITE and params[0] == ADDR_GOAL and goal_writes(fake, 2) == 1:
            fake.lose()

    fake.before = before_
    with pytest.raises(RegisterWriteRefused, match="ROLLBACK FAILED") as e:
        b.transact([RegWrite(s, ADDR_GOAL, word(2500)) for s in (1, 2)], what="test")
    assert e.value.rolled_back is False


def test_connect_and_disconnect_write_nothing():
    r = SO101FakeBus()
    r.connect()
    r.observe()
    r.disconnect()
    assert [i for i, _, _ in r.fake_bus.log if i not in (0x01, 0x02, 0x82)] == []  # ping, read, sync read only
    assert [e["type"] for e in r.events] == ["connected", "disconnected"]


def test_torque_writes_are_read_back_and_logged():
    r = SO101FakeBus(FakeFeetechBus.so101(torque=False))
    log = []
    r._arm._user = log.append
    r.connect()
    assert r.torque == "off"
    r._arm.write_torque(True)  # in use only System 0 calls this, through the robot's torque method
    writes = [e for e in r.events if e["type"] == "torque_write"]
    assert [(e["servo"], e["value"], e["read_back"], e["ok"]) for e in writes] == [
        (s, "01", "01", True) for s in range(1, 7)
    ]
    assert r.torque == "on" and log[-1] == {"type": "torque", "on": True, "arm": "so101 follower"}


def test_torque_on_sets_each_goal_to_where_the_servo_is_first():
    fake = FakeFeetechBus.so101(torque=False)
    fake.servos[2].regs[ADDR_GOAL : ADDR_GOAL + 2] = word(3000)  # a stale goal from an earlier run
    r = SO101FakeBus(fake)
    r.connect()
    r._arm.write_torque(True)
    assert fake.ticks()[2] == 2048  # it did not jump to the stale goal
    assert unword(regs(fake, 2, ADDR_GOAL)) == 2048


def test_torque_off_counts_only_an_exact_zero():
    fake = FakeFeetechBus.so101(torque=True)
    r = SO101FakeBus(fake)
    r.connect()
    fake.servos[4].regs[ADDR_TORQUE] = 2  # damping, and it stays there
    fake.stick(4, ADDR_TORQUE)
    with pytest.raises(RegisterWriteRefused, match="servo 4 register 40 reads back 02"):
        r._arm.write_torque(False)
    assert r.torque == "unknown"
    assert all(fake.servos[s].regs[ADDR_TORQUE] == 1 for s in (1, 2, 3, 5, 6))  # rolled back: still holding


def test_a_goal_that_does_not_read_back_rolls_back_to_the_last_verified_goal():
    fake = FakeFeetechBus.so101(torque=True)
    r = SO101FakeBus(fake)
    r.connect()
    goal = r._arm.goal_ticks([0.1, 0.0, 0.0, 0.0, 0.0, 0.2])
    r._arm.write_goal(goal)
    fake.stick(5, ADDR_GOAL)
    with pytest.raises(RegisterWriteRefused, match="servo 5 goal reads back .* rolled back to the last verified"):
        r._arm.write_goal(r._arm.goal_ticks([0.2, 0.0, 0.0, 0.0, 0.3, 0.2]))
    assert {s: unword(regs(fake, s, ADDR_GOAL)) for s in range(1, 7)} == goal


def test_a_reconnect_reads_the_torque_state_the_servos_hold():
    fake = FakeFeetechBus.so101(torque=True)
    fake.servos[3].regs[ADDR_TORQUE] = 0
    r = SO101FakeBus(fake)
    r.connect()
    assert r.torque == "mixed"
    with pytest.raises(RuntimeError, match="torque is mixed"):
        r._arm.write_goal(r._arm.goal_ticks([0.0] * 6))


def test_connect_refuses_a_servo_with_another_model_number():
    fake = FakeFeetechBus.so101()
    fake.servos[2].regs[3:5] = word(1540)
    with pytest.raises(Exception, match="servo 2 reads model number 1540, expected 777"):
        SO101FakeBus(fake).connect()
    assert fake.closed


@pytest.mark.parametrize(
    "change,word_",
    [
        (lambda c: c["joints"].pop(), "names joints"),
        (lambda c: c["joints"][1].update(id=1), "repeats a servo id"),
        (lambda c: c["joints"][0].update(lo=3000, hi=1000), "below hi"),
        (lambda c: c["joints"][0].update(zero=4096), "0..4095"),
        (lambda c: c["joints"][0].update(sign=True), "sign must be 1 or -1"),
        (lambda c: c["joints"][0].pop("zero"), "missing \\['zero'\\]"),
        (lambda c: c["joints"][0].update(offset=1), "unknown \\['offset'\\]"),
    ],
)
def test_a_calibration_that_is_missing_or_ambiguous_is_refused(change, word_):
    import copy

    cal = copy.deepcopy(FAKE_CALIBRATION)
    change(cal)
    with pytest.raises(ValueError, match=word_):
        parse_calibration(cal)


def test_a_target_outside_the_calibrated_range_is_refused_not_clipped():
    r = SO101FakeBus()
    r.connect()
    with pytest.raises(ValueError, match="shoulder_pan.*outside its calibrated range"):
        r._arm.goal_ticks([2.0, 0, 0, 0, 0, 0.5])


def test_the_fake_bus_adapters_take_only_the_fake_bus():
    class NotTheFake(FakeFeetechBus):
        pass

    with pytest.raises(TypeError):
        SO101FakeBus(NotTheFake.so101())
    with pytest.raises(TypeError):
        SO101LeaderFakeBus(object())


def test_a_torque_write_waits_for_a_goal_write_already_past_its_torque_check():
    """Check then act: a goal write that saw torque on finishes (written and read back) before a torque write on the
    same arm starts. Deterministic: the goal write is held between its write and its read back."""
    import threading

    from rplat.adapters.robot._feetech import SYNC_READ, SYNC_WRITE

    r = SO101FakeBus()
    r.connect()
    arm, fake = r._arm, r.fake_bus
    goal = arm.goal_ticks([0.02, 0, 0, 0, 0, 0.2])
    wrote, go, b_done = threading.Event(), threading.Event(), threading.Event()
    real_sync_write = arm.bus.sync_write

    def held_sync_write(addr, values, **kw):
        real_sync_write(addr, values, **kw)
        if threading.current_thread().name == "goal":
            wrote.set()
            go.wait(5)

    arm.bus.sync_write = held_sync_write
    a = threading.Thread(target=arm.write_goal, args=(goal,), name="goal")
    a.start()
    assert wrote.wait(5)
    b = threading.Thread(target=lambda: (arm.write_torque(False), b_done.set()), name="torque")
    b.start()
    finished_early = b_done.wait(0.3)
    go.set()
    a.join(5)
    b.join(5)
    assert not finished_early, "the torque write ran between the goal write and its read back"
    order = [
        (i, p[0] if p else None)
        for i, p, _ in fake.log
        if i in (SYNC_WRITE, SYNC_READ) or (i == WRITE and p[0] == ADDR_TORQUE)
    ]
    goal_read_back = order.index((SYNC_READ, ADDR_GOAL), order.index((SYNC_WRITE, ADDR_GOAL)))
    first_torque_write = order.index((WRITE, ADDR_TORQUE))
    assert goal_read_back < first_torque_write
    assert arm.torque == "off" and arm.last_goal == goal


@pytest.mark.parametrize("change", ["drop", "extra"])
def test_a_goal_for_other_servos_is_refused_before_anything_is_sent(change):
    r = SO101FakeBus()
    r.connect()
    goal = r._arm.goal_ticks([0.02, 0, 0, 0, 0, 0.2])
    if change == "drop":
        goal.pop(6)
    else:
        goal[9] = 2048
    sent = len(r.fake_bus.log)
    with pytest.raises(ValueError, match="goal names servos"):
        r._arm.write_goal(goal)
    assert len(r.fake_bus.log) == sent


def test_a_second_transaction_waits_so_a_rollback_never_undoes_a_committed_write():
    """Grok self-check finding: the snapshot and the rollback ran outside the bus lock, so a transaction that
    committed in between was undone by the first one's stale rollback. Deterministic: the first transaction is held
    after its snapshot reads, before its first write."""
    import threading

    fake = FakeFeetechBus.so101()
    bus = FeetechBus(fake)
    held, go, b_done = threading.Event(), threading.Event(), threading.Event()

    def before(servo, inst, params):
        if threading.current_thread().name == "stale" and inst == WRITE and not held.is_set():
            held.set()
            go.wait(5)
            fake.stick(2, ADDR_GOAL)  # the stale transaction fails on servo 2 and rolls back

    fake.before = before
    errors = []

    def stale():
        try:
            bus.transact([RegWrite(s, ADDR_GOAL, word(2500)) for s in (1, 2)], what="stale")
        except RegisterWriteRefused as e:
            errors.append(e)

    a = threading.Thread(target=stale, name="stale")
    a.start()
    assert held.wait(5)
    b = threading.Thread(
        target=lambda: (bus.transact([RegWrite(1, ADDR_GOAL, word(3000))], what="committed"), b_done.set()),
        name="committed",
    )
    b.start()
    finished_early = b_done.wait(0.3)
    go.set()
    a.join(5)
    b.join(5)
    assert not finished_early, "a second transaction ran inside the first"
    assert errors and errors[0].rolled_back
    assert regs(fake, 1, ADDR_GOAL) == word(3000)  # the committed write stands


# ---- B13 round 1: write_goal refuses ticks outside the calibration, and holds the bus across write and read back


@pytest.mark.parametrize("bad", [4095, 1023, 3073, 2048.0, True, -1])
def test_a_goal_tick_outside_the_calibrated_range_is_refused_before_anything_is_sent(bad):
    fake = FakeFeetechBus.so101(torque=True)
    r = SO101FakeBus(fake)
    r.connect()
    goal = r._arm.goal_ticks([0.0] * 6) | {1: bad}
    sent = len(fake.log)
    with pytest.raises(ValueError, match="outside the calibrated range"):
        r._arm.write_goal(goal)
    assert len(fake.log) == sent


def test_another_bus_user_waits_until_the_goal_read_back_is_done():
    """Deterministic: right after the goal sync write returns, a second thread asks the bus for a register and
    gets 0.3 s to finish. Before the fix it ran between the write and its read back."""
    import threading

    from rplat.adapters.robot._feetech import SYNC_READ, SYNC_WRITE

    fake = FakeFeetechBus.so101(torque=True)
    r = SO101FakeBus(fake)
    r.connect()
    bus = r._arm.bus
    sync_write, done = bus.sync_write, []

    def write_then_let_another_in(*a, **k):
        sync_write(*a, **k)
        t = threading.Thread(target=lambda: done.append(bus.read(1, ADDR_TORQUE, 1)))
        t.start()
        t.join(0.3)
        done.append("joined" if t.is_alive() is False else "waiting")

    bus.sync_write = write_then_let_another_in
    r._arm.write_goal(r._arm.goal_ticks([0.1, 0.0, 0.0, 0.0, 0.0, 0.2]))
    for _ in range(100):
        if len(done) == 2:
            break
        threading.Event().wait(0.01)
    assert done[0] == "waiting"
    tail = [i for i, p, s in fake.log[-3:]]
    assert tail == [SYNC_WRITE, SYNC_READ, READ]


class Shifty(dict):
    """A goal map whose items change on the second walk (Grok self-check)."""

    def __init__(self, first, later):
        super().__init__(first)
        self.later, self.walks = later, 0

    def items(self):
        self.walks += 1
        return dict.items(self) if self.walks == 1 else dict(self.later).items()


def test_the_goal_sent_is_the_goal_checked():
    fake = FakeFeetechBus.so101(torque=True)
    r = SO101FakeBus(fake)
    r.connect()
    ok = r._arm.goal_ticks([0.0] * 6)
    r._arm.write_goal(Shifty(ok, ok | {1: 4095}))
    assert fake.goals()[-1] == ok and r._arm.last_goal == ok


def test_two_bus_wrappers_on_one_transport_share_one_lock():
    fake = FakeFeetechBus.so101(torque=True)
    assert FeetechBus(fake)._lock is FeetechBus(fake)._lock
    assert FeetechBus(fake)._lock is not FeetechBus(FakeFeetechBus.so101())._lock
