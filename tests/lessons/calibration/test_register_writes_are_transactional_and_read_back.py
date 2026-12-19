"""Lesson: a register write that did not land, or landed half, leaves an arm in a state nobody wrote down. Every
register write reads back; a mismatch or a lost reply rolls back what was written and refuses, naming the servo."""

import pytest

from rplat.adapters.robot._fake_feetech import FakeFeetechBus
from rplat.adapters.robot._feetech import ADDR_GOAL, ADDR_TORQUE, FeetechBus, RegisterWriteRefused, RegWrite, word


def test_a_write_that_does_not_read_back_is_rolled_back_and_refused_by_name():
    fake = FakeFeetechBus.so101()
    fake.stick(4, ADDR_GOAL)
    before = {s: bytes(fake.servos[s].regs[ADDR_GOAL : ADDR_GOAL + 2]) for s in range(1, 7)}
    with pytest.raises(RegisterWriteRefused, match="servo 4 register 42") as e:
        FeetechBus(fake).transact([RegWrite(s, ADDR_GOAL, word(2300)) for s in range(1, 7)], what="lesson")
    assert e.value.rolled_back
    assert {s: bytes(fake.servos[s].regs[ADDR_GOAL : ADDR_GOAL + 2]) for s in range(1, 7)} == before


def test_torque_off_is_off_only_when_it_reads_back_zero():
    fake = FakeFeetechBus.so101(torque=True)
    fake.servos[2].regs[ADDR_TORQUE] = 2  # damping is not off
    fake.stick(2, ADDR_TORQUE)
    with pytest.raises(RegisterWriteRefused, match="servo 2 register 40 reads back 02"):
        FeetechBus(fake).transact([RegWrite(s, ADDR_TORQUE, b"\x00") for s in range(1, 7)], what="torque off")
