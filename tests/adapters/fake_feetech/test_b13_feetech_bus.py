"""The Feetech protocol layer and the fake bus: packets as F04 states them, and every fault fails closed, by name."""

import pytest

from rplat.adapters.robot._fake_feetech import FakeFeetechBus, FakeServo
from rplat.adapters.robot._feetech import (
    ADDR_GOAL,
    ADDR_PRESENT,
    PING,
    READ,
    BusFault,
    BusLost,
    BusTimeout,
    FeetechBus,
    GarbledPacket,
    ServoFault,
    instruction,
    position,
    status,
    word,
)


def test_packets_match_the_examples_in_f04():
    assert instruction(1, PING).hex() == "ffff010201fb"
    assert status(1, 0).hex() == "ffff010200fc"
    assert instruction(1, READ, bytes([0x38, 2])).hex() == "ffff0104023802be"


def test_position_reads_bit_15_as_the_direction():
    assert position(word(2048)) == 2048
    assert position(word(0x8000 | 5)) == -5


def bus(**kw):
    fake = FakeFeetechBus.so101(**kw)
    return fake, FeetechBus(fake)


def test_read_write_and_sync_round_trip():
    fake, b = bus(torque=True)
    b.ping(3)
    b.write(3, ADDR_GOAL, word(2100))
    assert fake.ticks()[3] == 2100  # torque on: at the goal at once
    b.sync_write(ADDR_GOAL, {1: word(1900), 2: word(2200)})
    got = b.sync_read([1, 2, 3], ADDR_PRESENT, 2)
    assert {k: position(v) for k, v in got.items()} == {1: 1900, 2: 2200, 3: 2100}


@pytest.mark.parametrize(
    "fault,err,word_",
    [
        ("mute", BusTimeout, "did not answer"),
        ("garble", GarbledPacket, "checksum"),
        ("lose", BusLost, "port"),
    ],
)
def test_a_fault_raises_by_name_and_latches_the_bus(fault, err, word_):
    fake, b = bus()
    getattr(fake, fault)()
    with pytest.raises(err, match=word_):
        b.read(1, ADDR_PRESENT, 2)
    assert err.__name__ in b.fault
    fake.mute(0)
    fake._garble = 0
    fake.lost = False  # the fault is gone, the bus still refuses until it is connected again
    with pytest.raises(BusFault, match="faulted earlier"):
        b.read(1, ADDR_PRESENT, 2)  # nothing more is sent: a faulted bus is not trusted


def test_a_reply_from_the_wrong_servo_is_garbled():
    fake = FakeFeetechBus([FakeServo(1), FakeServo(2)])
    b = FeetechBus(fake)
    fake._rx += status(2, 0, word(7))  # a stray reply in the buffer
    with pytest.raises(GarbledPacket, match="from id 2 while servo 1"):
        b.read(1, ADDR_PRESENT, 2)


def test_servo_error_bits_are_named():
    fake, b = bus()
    fake.error(2, 0b100100)
    with pytest.raises(ServoFault, match="overheat, overload"):
        b.ping(2)


def test_a_missing_servo_in_a_sync_read_times_out_naming_it():
    fake = FakeFeetechBus([FakeServo(1), FakeServo(2)])
    with pytest.raises(BusFault, match="servo 9"):  # silent, or the next reply lands in its slot
        FeetechBus(fake).sync_read([1, 9, 2], ADDR_PRESENT, 2)


def test_the_fake_bus_ignores_a_packet_with_a_bad_checksum():
    fake, b = bus()
    pkt = bytearray(instruction(1, PING))
    pkt[-1] ^= 1
    fake.write(bytes(pkt))
    assert fake.log == [] and fake.read(10, 0) == b""
