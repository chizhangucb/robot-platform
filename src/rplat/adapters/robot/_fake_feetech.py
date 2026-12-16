"""An in-memory Feetech bus that speaks the protocol: the stand-in for an SO-101 in tests and the sim takeover proof.

``FakeFeetechBus`` is a ``Transport``: it parses every instruction packet the adapter sends (header, length,
checksum), runs it against each servo's control table, and queues the status packets a real servo would send back.
A servo with torque on is at its goal at once; with torque off it stays put, or follows a scripted hand
(``hand_to``), as a person moves a released leader. Faults on demand: ``lose`` (the port is gone), ``mute``
(replies never come), ``garble`` (bad checksums), ``stick`` (a register ignores writes) and ``error`` (status error
bits). Every packet it accepted is kept in ``log`` as ``(instruction, params, servo id)``, so tests can count
writes.

Moves no hardware and opens nothing.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from rplat.adapters.robot._feetech import (
    ADDR_GOAL,
    ADDR_ID,
    ADDR_MODEL,
    ADDR_PRESENT,
    ADDR_TORQUE,
    BROADCAST,
    JOINTS,
    PING,
    READ,
    STS3215_MODEL,
    SYNC_READ,
    SYNC_WRITE,
    WRITE,
    checksum,
    position,
    status,
    unword,
    word,
)

TABLE_SIZE = 128


@dataclass
class FakeServo:
    servo: int
    pos: int = 2048
    model: int = STS3215_MODEL
    torque: int = 0
    regs: bytearray = field(default_factory=lambda: bytearray(TABLE_SIZE))

    def __post_init__(self) -> None:
        self.regs[ADDR_MODEL:ADDR_MODEL + 2] = word(self.model)
        self.regs[ADDR_ID] = self.servo
        self.regs[ADDR_TORQUE] = self.torque
        self.regs[ADDR_GOAL:ADDR_GOAL + 2] = word(self.pos)
        self.regs[ADDR_PRESENT:ADDR_PRESENT + 2] = word(self.pos)


#: a calibration for the fake SO-101: each arm joint 1024 ticks either side of 2048 (about +-1.57 rad), the gripper
#: normalized over 2048..3072. Servo ids 1..6
FAKE_CALIBRATION = {"joints": [
    *({"name": n, "id": i + 1, "zero": 2048, "sign": 1, "lo": 1024, "hi": 3072} for i, n in enumerate(JOINTS[:5])),
    {"name": "gripper", "id": 6, "zero": 2048, "sign": 1, "lo": 2048, "hi": 3072},
]}


class FakeFeetechBus:
    """Servos on an in-memory bus, behind a USB adapter with serial number ``usb_serial``."""

    def __init__(self, servos: Sequence[FakeServo], *, usb_serial: str = "FAKE-FEETECH-0001",
                 clock: Callable[[], float] = time.monotonic):
        self.servos = {s.servo: s for s in servos}
        self.usb_serial = usb_serial
        self._clock = clock
        self._rx = bytearray()
        self.log: list[tuple[int, bytes, int]] = []
        self.closed = False
        self.lost = False
        self._mute = 0
        self._garble = 0
        self.stuck: set[tuple[int, int]] = set()
        self.errors: dict[int, int] = {}
        self._hand: dict[int, int] = {}
        self._hand_speed = 0.0
        self._hand_t: float | None = None
        #: called with (servo id, instruction, params) for every packet that parses, before it runs
        self.before: Callable[[int, int, bytes], None] | None = None

    @classmethod
    def so101(cls, *, torque: bool = False, ticks: Mapping[int, int] | None = None, **kw) -> "FakeFeetechBus":
        """Six STS3215 servos, ids 1..6, at ``ticks`` (default 2048, the gripper at 2100: just off its limit)."""
        at = {i: 2048 for i in range(1, 6)} | {6: 2100} | dict(ticks or {})
        return cls([FakeServo(i, pos=at[i], torque=int(torque)) for i in range(1, 7)], **kw)

    # ------------------------------------------------------------ faults and the hand, for tests

    def lose(self) -> None:
        """The port is gone (a pulled cable): every read and write raises OSError."""
        self.lost = True

    def mute(self, replies: int = 1_000_000) -> None:
        """The next ``replies`` status packets never come (a timeout)."""
        self._mute = replies

    def garble(self, replies: int = 1) -> None:
        """The next ``replies`` status packets carry a wrong checksum."""
        self._garble = replies

    def stick(self, servo: int, addr: int) -> None:
        """Writes to this register are ignored (it keeps its value), so its read-back does not match."""
        self.stuck.add((servo, addr))

    def error(self, servo: int, bits: int) -> None:
        self.errors[servo] = bits

    def hand_to(self, ticks: Mapping[int, int], speed_ticks_s: float) -> None:
        """A person's hand moves every servo with torque off toward ``ticks`` at ``speed_ticks_s``."""
        self._hand = dict(ticks)
        self._hand_speed = float(speed_ticks_s)
        self._hand_t = self._clock()

    def ticks(self) -> dict[int, int]:
        self._settle()
        return {i: position(s.regs[ADDR_PRESENT:ADDR_PRESENT + 2]) for i, s in self.servos.items()}

    def goals(self) -> list[dict[int, int]]:
        """Every goal position written, in order: one dict per write (a sync write to several servos is one)."""
        out = []
        for inst, p, servo in self.log:
            if inst == SYNC_WRITE and p[0] == ADDR_GOAL:
                n = p[1]
                out.append({p[k]: unword(p[k + 1:k + 1 + n]) for k in range(2, len(p), n + 1)})
            elif inst == WRITE and p[0] == ADDR_GOAL:
                out.append({servo: unword(p[1:3])})
        return out

    def writes(self, addr: int) -> int:
        """How many write packets (single or sync) touched ``addr``."""
        return sum(1 for inst, p, _ in self.log if inst in (WRITE, SYNC_WRITE) and p[0] == addr)

    # ------------------------------------------------------------ the servo model

    def _settle(self) -> None:
        now = self._clock()
        dt = 0.0 if self._hand_t is None else max(0.0, now - self._hand_t)
        self._hand_t = now if self._hand_t is not None else None
        for s in self.servos.values():
            if s.regs[ADDR_TORQUE] == 1:
                s.regs[ADDR_PRESENT:ADDR_PRESENT + 2] = s.regs[ADDR_GOAL:ADDR_GOAL + 2]
            elif s.servo in self._hand:
                p = position(s.regs[ADDR_PRESENT:ADDR_PRESENT + 2])
                step = self._hand_speed * dt
                goal = self._hand[s.servo]
                p = goal if abs(goal - p) <= step else p + (step if goal > p else -step)
                s.regs[ADDR_PRESENT:ADDR_PRESENT + 2] = word(int(round(p)))

    def _store(self, servo: int, addr: int, data: bytes) -> None:
        s = self.servos.get(servo)
        if s is None:
            return
        for k, b in enumerate(data):
            if (servo, addr + k) in self.stuck or (servo, addr) in self.stuck:
                continue
            s.regs[addr + k] = b

    def _answer(self, servo: int, params: bytes = b"") -> None:
        if self._mute > 0:
            self._mute -= 1
            return
        pkt = bytearray(status(servo, self.errors.get(servo, 0), params))
        if self._garble > 0:
            self._garble -= 1
            pkt[-1] ^= 0x5A
        self._rx += pkt

    # ------------------------------------------------------------ the transport

    def write(self, data: bytes) -> None:
        if self.closed or self.lost:
            raise OSError("device not configured")
        if len(data) < 6 or data[0] != 0xFF or data[1] != 0xFF or data[3] != len(data) - 4:
            return  # a servo ignores what does not parse: no reply
        body = data[2:-1]
        if checksum(body) != data[-1]:
            return
        servo, inst, params = data[2], data[4], bytes(data[5:-1])
        if self.before is not None:
            self.before(servo, inst, params)  # a test's hook: may lose the port or mute the reply from here on
            if self.lost:
                raise OSError("device not configured")
        self.log.append((inst, params, servo))
        self._settle()
        if inst == SYNC_WRITE and servo == BROADCAST:
            addr, n = params[0], params[1]
            for k in range(2, len(params), n + 1):
                self._store(params[k], addr, params[k + 1:k + 1 + n])
            self._settle()
            return
        if inst == SYNC_READ and servo == BROADCAST:
            addr, n = params[0], params[1]
            for sid in params[2:]:
                s = self.servos.get(sid)
                if s is not None:
                    self._answer(sid, bytes(s.regs[addr:addr + n]))
            return
        s = self.servos.get(servo)
        if s is None:
            return  # nobody answers to that id
        if inst == PING:
            self._answer(servo)
        elif inst == READ:
            self._answer(servo, bytes(s.regs[params[0]:params[0] + params[1]]))
        elif inst == WRITE:
            self._store(servo, params[0], params[1:])
            self._settle()
            self._answer(servo)

    def read(self, n: int, deadline: float) -> bytes:
        if self.closed or self.lost:
            raise OSError("device not configured")
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def flush_input(self) -> None:
        self._rx.clear()

    def close(self) -> None:
        self.closed = True

    def reopen(self) -> "FakeFeetechBus":
        """The same servos, plugged in again (a new connect opens it)."""
        self.closed = False
        self._rx.clear()
        return self
