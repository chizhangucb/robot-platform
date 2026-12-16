"""Feetech STS3215 serial bus: packets, a bus with fail-closed faults, transactional register writes, and one arm.

Protocol per docs/research/03-feetech-sts3215.md: an instruction packet is ``FF FF id len inst params.. checksum``,
a status packet swaps ``inst`` for an error byte, ``len`` is the params plus 2, the checksum is the inverted low
byte of the sum from ``id`` on, words are little-endian (ST series). The bus asks, one servo answers.

Faults. A lost port (``BusLost``), a reply that does not come by its deadline (``BusTimeout``), a reply that does
not parse (``GarbledPacket``) or a servo that reports an error bit (``ServoFault``) are all ``BusFault``, a
``RuntimeError``. The first fault latches the bus: every later call raises naming it, until a new connect. Nothing
retries: a write whose reply is lost may or may not have landed, and that is never guessed.

Register writes. ``FeetechBus.transact`` reads each register first, writes it, reads it back, and on any mismatch
or fault writes the old values back (and reads those back too) before raising ``RegisterWriteRefused``, which says
whether the rollback held. ``FeetechArm.write_goal`` does the same per control step for the goal positions, with
one sync write and one sync read back, the bus held across both. Torque writes are explicit (connect and
disconnect never write) and every one is logged with what it read back. Torque off counts only when every servo
reads back exactly 0 (2 is damping).

Nothing here opens a port on import. ``SerialTransport`` imports pyserial only when it opens, and binds the USB
adapter by its serial number, never by an OS index or a port name.
"""
from __future__ import annotations

import logging
import math
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

log = logging.getLogger("rplat.adapters.feetech")

# instructions (F04)
PING, READ, WRITE, SYNC_READ, SYNC_WRITE = 0x01, 0x02, 0x03, 0x82, 0x83
BROADCAST = 0xFE

# STS3215 control table (F04, from the vendor SDK constants and the Waveshare ST memory table)
ADDR_MODEL = 3  # 2 bytes
ADDR_ID = 5
ADDR_TORQUE = 40  # 0 off, 1 on, 2 damping, 128 sets the current position as 2048
ADDR_GOAL = 42  # 2 bytes
ADDR_LOCK = 55
ADDR_PRESENT = 56  # 2 bytes, bit 15 is the direction
ADDR_STATUS = 65

TICKS_PER_TURN = 4096
MAX_TICK = TICKS_PER_TURN - 1
#: STS3215 per LeRobot's motor table. Not confirmed by F04: the read-only bench run checks it (runbook step 3)
STS3215_MODEL = 777
#: a status reply that does not come in this long is lost (LeRobot's default, longer than a USB adapter's 16 ms)
DEFAULT_TIMEOUT_S = 0.05
DEFAULT_BAUD = 1_000_000

#: status error bits (Waveshare memory table); an unnamed bit is reported by number
ERROR_BITS = {0: "voltage", 1: "angle sensor", 2: "overheat", 3: "overcurrent", 5: "overload"}


class BusFault(RuntimeError):
    """The bus or a servo failed. Whatever was in flight may or may not have reached the servos."""


class BusLost(BusFault):
    """The port is gone or cannot be opened."""


class BusTimeout(BusFault):
    """A servo did not answer by the deadline."""


class GarbledPacket(BusFault):
    """A reply did not parse: wrong header, id, length or checksum."""


class ServoFault(BusFault):
    """A servo answered with error bits set."""


class RegisterWriteRefused(BusFault):
    """A register write did not read back as written, or the bus failed during it. ``rolled_back`` is True only
    when every register touched reads back its old value again."""

    def __init__(self, message: str, *, rolled_back: bool):
        super().__init__(message)
        self.rolled_back = rolled_back


# ---------------------------------------------------------------- packets


def checksum(body: bytes | bytearray) -> int:
    """``~(id + len + inst + params)``, lowest byte (F04)."""
    return (~sum(body)) & 0xFF


def instruction(servo_id: int, inst: int, params: bytes | bytearray = b"") -> bytes:
    body = bytes([servo_id, len(params) + 2, inst]) + bytes(params)
    return b"\xff\xff" + body + bytes([checksum(body)])


def status(servo_id: int, error: int, params: bytes | bytearray = b"") -> bytes:
    """A status packet, as a servo sends it (the fake bus builds its replies with this)."""
    return instruction(servo_id, error, params)


def word(v: int) -> bytes:
    """A 16 bit little-endian word (ST series byte order)."""
    if not 0 <= v <= 0xFFFF:
        raise ValueError(f"{v} does not fit a register word")
    return bytes([v & 0xFF, (v >> 8) & 0xFF])


def unword(b: bytes) -> int:
    return b[0] | (b[1] << 8)


def position(b: bytes) -> int:
    """A position word: bit 15 is the direction (sign and magnitude, F04)."""
    v = unword(b)
    return -(v & 0x7FFF) if v & 0x8000 else v


def error_names(err: int) -> list[str]:
    return [ERROR_BITS.get(i, f"bit {i}") for i in range(8) if err & (1 << i)]


# ---------------------------------------------------------------- transports


class Transport(Protocol):
    """Bytes to and from the bus. ``read`` returns what came by ``deadline`` (``time.monotonic`` seconds), up to
    ``n`` bytes, fewer when it timed out. A lost device raises ``OSError``."""

    def write(self, data: bytes) -> None: ...
    def read(self, n: int, deadline: float) -> bytes: ...
    def flush_input(self) -> None: ...
    def close(self) -> None: ...


class SerialTransport:
    """A USB serial adapter, chosen by its USB serial number (never an OS index or a port name). Needs pyserial."""

    def __init__(self, port: Any, device: str):
        self._s, self.device = port, device

    @classmethod
    def open_by_serial(cls, usb_serial: str, baud: int = DEFAULT_BAUD) -> "SerialTransport":
        if not isinstance(usb_serial, str) or not usb_serial.strip():
            raise BusLost("no USB serial number to bind the bus by")
        try:
            import serial
            from serial.tools import list_ports
        except ImportError as e:
            raise BusLost(f"pyserial is not installed ({e}): the SO-101 bus needs package serial") from None
        found = list(list_ports.comports())
        hits = [p for p in found if (p.serial_number or "") == usb_serial]
        if not hits:
            seen = sorted(p.serial_number for p in found if p.serial_number)
            raise BusLost(f"no USB serial adapter with serial number {usb_serial!r} is plugged in (seen: {seen})")
        if len(hits) > 1:
            raise BusLost(f"{len(hits)} ports report serial number {usb_serial!r} ({[p.device for p in hits]}): "
                          "ambiguous, nothing opened")
        try:
            port = serial.Serial(hits[0].device, baudrate=baud, timeout=0, write_timeout=DEFAULT_TIMEOUT_S)
        except (OSError, ValueError) as e:
            raise BusLost(f"cannot open {hits[0].device} for {usb_serial!r}: {e}") from None
        return cls(port, hits[0].device)

    def write(self, data: bytes) -> None:
        self._s.write(data)
        self._s.flush()

    def read(self, n: int, deadline: float) -> bytes:
        out = bytearray()
        while len(out) < n:
            chunk = self._s.read(n - len(out))
            if chunk:
                out += chunk
            elif time.monotonic() >= deadline:
                break
            else:
                time.sleep(0.0002)
        return bytes(out)

    def flush_input(self) -> None:
        self._s.reset_input_buffer()

    def close(self) -> None:
        self._s.close()


# ---------------------------------------------------------------- the bus


_TRANSPORT_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_TRANSPORT_LOCKS_GUARD = threading.Lock()


def _transport_lock(transport: Any) -> threading.RLock:
    """The one lock every ``FeetechBus`` on ``transport`` shares (a fresh one for a transport that cannot be held
    weakly)."""
    with _TRANSPORT_LOCKS_GUARD:
        try:
            lock = _TRANSPORT_LOCKS.get(transport)
            if lock is None:
                lock = _TRANSPORT_LOCKS[transport] = threading.RLock()
        except TypeError:
            lock = threading.RLock()
        return lock


@dataclass(frozen=True)
class RegWrite:
    servo: int
    addr: int
    data: bytes


class FeetechBus:
    """One Feetech bus over a ``Transport``. One transaction at a time (a lock). The first fault latches it.

    ``on_event`` gets every logged write (``register_write``, ``torque_write``, ``rollback``) and every fault."""

    def __init__(self, transport: Transport, *, timeout_s: float = DEFAULT_TIMEOUT_S,
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        if not (isinstance(timeout_s, (int, float)) and math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        self.t = transport
        self.timeout_s = float(timeout_s)
        self._on_event = on_event or (lambda e: None)
        #: one packet and its reply at a time; a transaction holds it from its first read to its last rollback. One
        #: lock per transport, so two wrappers on one port (a reconnect, a second opener) still take turns
        self._lock = _transport_lock(transport)
        self.fault: str | None = None
        self.closed = False

    # ------------------------------------------------------------ events and faults

    def event(self, e: dict[str, Any]) -> None:
        e = {"t_ns": time.monotonic_ns(), **e}
        log.info("feetech %s", e)
        self._on_event(e)

    def _fail(self, err: BusFault) -> BusFault:
        if self.fault is None:
            self.fault = f"{type(err).__name__}: {err}"
            self.event({"type": "bus_fault", "fault": self.fault})
        try:
            self.t.flush_input()
        except Exception:  # noqa: BLE001 (the bus is latched faulted either way)
            pass
        return err

    def _usable(self) -> None:
        if self.closed:
            raise BusLost("the bus is closed")
        if self.fault is not None:
            raise BusFault(f"the bus faulted earlier ({self.fault}); nothing more is sent until it is connected again")

    # ------------------------------------------------------------ raw I/O

    def _send(self, pkt: bytes) -> None:
        try:
            self.t.write(pkt)
        except OSError as e:
            raise self._fail(BusLost(f"port write failed: {e}")) from None

    def _reply(self, servo: int, n: int) -> bytes:
        """The status packet of ``servo`` carrying ``n`` param bytes: its params. Fault on anything else."""
        deadline = time.monotonic() + self.timeout_s
        try:
            head = self.t.read(4, deadline)
            if len(head) < 4:
                raise self._fail(BusTimeout(f"servo {servo} did not answer in {self.timeout_s * 1e3:.0f} ms"))
            if head[0] != 0xFF or head[1] != 0xFF:
                raise self._fail(GarbledPacket(f"servo {servo}: reply header {head[:2].hex()} is not ffff"))
            if head[2] != servo:
                raise self._fail(GarbledPacket(f"reply from id {head[2]} while servo {servo} was asked"))
            length = head[3]
            if length != n + 2:
                raise self._fail(GarbledPacket(f"servo {servo}: reply length {length}, expected {n + 2}"))
            rest = self.t.read(length, deadline)
        except OSError as e:
            raise self._fail(BusLost(f"port read failed: {e}")) from None
        if len(rest) < length:
            raise self._fail(BusTimeout(f"servo {servo}: reply cut off after {len(rest)} of {length} bytes"))
        body = head[2:] + rest[:-1]
        if checksum(body) != rest[-1]:
            raise self._fail(GarbledPacket(f"servo {servo}: reply checksum {rest[-1]:#04x}, expected "
                                           f"{checksum(body):#04x}"))
        err = rest[0]
        if err:
            raise self._fail(ServoFault(f"servo {servo} reports {', '.join(error_names(err))} (error {err:#04x})"))
        return bytes(rest[1:-1])

    def _ask(self, servo: int, inst: int, params: bytes, n: int, *, force: bool = False) -> bytes:
        with self._lock:
            if not force:
                self._usable()
            self._send(instruction(servo, inst, params))
            return self._reply(servo, n)

    # ------------------------------------------------------------ transactions

    def ping(self, servo: int) -> None:
        self._ask(servo, PING, b"", 0)

    def read(self, servo: int, addr: int, n: int, *, force: bool = False) -> bytes:
        return self._ask(servo, READ, bytes([addr, n]), n, force=force)

    def write(self, servo: int, addr: int, data: bytes, *, force: bool = False) -> None:
        self._ask(servo, WRITE, bytes([addr]) + bytes(data), 0, force=force)

    def sync_read(self, servos: Sequence[int], addr: int, n: int, *, force: bool = False) -> dict[int, bytes]:
        """One SYNC READ; replies come in the listed order (F04)."""
        with self._lock:
            if not force:
                self._usable()
            self._send(instruction(BROADCAST, SYNC_READ, bytes([addr, n, *servos])))
            return {s: self._reply(s, n) for s in servos}

    def sync_write(self, addr: int, values: Mapping[int, bytes], *, force: bool = False) -> None:
        """One SYNC WRITE (broadcast, no reply). Every value is the same length."""
        lens = {len(v) for v in values.values()}
        if len(lens) != 1:
            raise ValueError("a sync write sends the same number of bytes to every servo")
        params = bytes([addr, lens.pop()]) + b"".join(bytes([s]) + bytes(v) for s, v in values.items())
        with self._lock:
            if not force:
                self._usable()
            self._send(instruction(BROADCAST, SYNC_WRITE, params))

    def transact(self, writes: Sequence[RegWrite], *, what: str, kind: str = "register_write") -> None:
        """Write every register and read each back; any mismatch or fault rolls all of them back to what they read
        before, then raises ``RegisterWriteRefused`` naming the first problem and whether the rollback held. Holds
        the bus for the whole transaction, so no other write lands between its snapshot and its rollback."""
        with self._lock:
            self._transact(writes, what, kind)

    def _transact(self, writes: Sequence[RegWrite], what: str, kind: str) -> None:
        before = {(w.servo, w.addr): self.read(w.servo, w.addr, len(w.data)) for w in writes}  # nothing written yet
        done: list[RegWrite] = []
        try:
            for w in writes:
                done.append(w)  # before the write: one that raised may still have landed
                self.write(w.servo, w.addr, w.data)
                got = self.read(w.servo, w.addr, len(w.data))
                self.event({"type": kind, "what": what, "servo": w.servo, "addr": w.addr, "value": w.data.hex(),
                            "read_back": got.hex(), "ok": got == w.data})
                if got != w.data:
                    raise RegisterWriteRefused(f"{what}: servo {w.servo} register {w.addr} reads back {got.hex()} "
                                               f"after writing {w.data.hex()}", rolled_back=False)
        except BusFault as e:
            ok, problems = self._rollback([RegWrite(w.servo, w.addr, before[(w.servo, w.addr)]) for w in done], what)
            first = str(e) if isinstance(e, RegisterWriteRefused) else f"{what}: {type(e).__name__}: {e}"
            tail = "rolled back" if ok else f"ROLLBACK FAILED ({'; '.join(problems)}): register state unknown"
            raise RegisterWriteRefused(f"{first}; {tail}", rolled_back=ok) from e

    def _rollback(self, olds: Sequence[RegWrite], what: str) -> tuple[bool, list[str]]:
        """Write the old values back, newest first, and read each back. Tried even on a faulted bus."""
        problems = []
        for w in reversed(olds):
            try:
                self.write(w.servo, w.addr, w.data, force=True)
                got = self.read(w.servo, w.addr, len(w.data), force=True)
            except BusFault as e:
                problems.append(f"servo {w.servo} register {w.addr}: {type(e).__name__}: {e}")
                continue
            if got != w.data:
                problems.append(f"servo {w.servo} register {w.addr} reads {got.hex()}, old value {w.data.hex()}")
            self.event({"type": "rollback", "what": what, "servo": w.servo, "addr": w.addr, "value": w.data.hex(),
                        "read_back": got.hex(), "ok": got == w.data})
        return not problems, problems

    def close(self) -> None:
        self.closed = True
        try:
            self.t.close()
        except OSError:
            pass


# ---------------------------------------------------------------- calibration and one arm


#: the six SO-101 joints, in the order every SO-101 adapter reads and writes them
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _tick(v: Any, what: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= MAX_TICK:
        raise ValueError(f"{what} must be a whole number of ticks in 0..{MAX_TICK}, got {v!r}")
    return v


@dataclass(frozen=True)
class JointCal:
    """One joint: its servo id and where its range sits in servo ticks. ``rad`` joints read
    ``sign * (tick - zero) * 2 pi / 4096``; a ``normalized`` joint (the gripper) reads 0 at ``lo`` (``sign`` 1) or
    at ``hi`` (``sign`` -1) and 1 at the other end. The range never crosses the 4095 to 0 wrap."""

    name: str
    servo: int
    zero: int
    sign: int
    lo: int
    hi: int
    units: str = "rad"

    def __post_init__(self) -> None:
        if isinstance(self.servo, bool) or not isinstance(self.servo, int) or not 0 <= self.servo < BROADCAST:
            raise ValueError(f"joint {self.name!r}: servo id must be a whole number in 0..253, got {self.servo!r}")
        for what in ("zero", "lo", "hi"):
            _tick(getattr(self, what), f"joint {self.name!r} {what}")
        if self.sign not in (1, -1) or isinstance(self.sign, bool):
            raise ValueError(f"joint {self.name!r}: sign must be 1 or -1, got {self.sign!r}")
        if not self.lo < self.hi:
            raise ValueError(f"joint {self.name!r}: lo {self.lo} must be below hi {self.hi} (no wrap)")
        if self.units not in ("rad", "normalized"):
            raise ValueError(f"joint {self.name!r}: units must be rad or normalized, got {self.units!r}")
        if self.units == "rad" and not self.lo <= self.zero <= self.hi:
            raise ValueError(f"joint {self.name!r}: zero {self.zero} is outside [{self.lo}, {self.hi}]")

    def to_units(self, tick: int) -> float:
        if self.units == "normalized":
            f = (tick - self.lo) / (self.hi - self.lo)
            return f if self.sign == 1 else 1.0 - f
        return self.sign * (tick - self.zero) * 2 * math.pi / TICKS_PER_TURN

    def limits(self) -> tuple[float, float]:
        a, b = self.to_units(self.lo), self.to_units(self.hi)
        return min(a, b), max(a, b)

    def to_tick(self, value: float) -> int:
        """The tick for ``value``. Refused (ValueError) outside the range, beyond half a tick of rounding."""
        if self.units == "normalized":
            f = value if self.sign == 1 else 1.0 - value
            t = self.lo + f * (self.hi - self.lo)
        else:
            t = self.zero + self.sign * value * TICKS_PER_TURN / (2 * math.pi)
        if not (math.isfinite(t) and self.lo - 0.5 <= t <= self.hi + 0.5):
            lo, hi = self.limits()
            raise ValueError(f"joint {self.name!r}: {value} is outside its calibrated range [{lo:.4f}, {hi:.4f}]")
        return min(max(int(round(t)), self.lo), self.hi)


def parse_calibration(cal: Any) -> tuple[JointCal, ...]:
    """``{"joints": [{"name", "id", "zero", "sign", "lo", "hi", "units"?}, ...]}`` with exactly the SO-101 joints
    in order and distinct servo ids. Anything missing, extra or ambiguous is refused, naming it."""
    if not isinstance(cal, Mapping) or not isinstance(cal.get("joints"), (list, tuple)):
        raise ValueError("calibration must be a mapping with a 'joints' list (one entry per SO-101 joint)")
    keys = {"name", "id", "zero", "sign", "lo", "hi"}
    out = []
    for i, j in enumerate(cal["joints"]):
        if not isinstance(j, Mapping):
            raise ValueError(f"calibration joint {i} is not a mapping")
        missing, extra = sorted(keys - set(j)), sorted(set(j) - keys - {"units"})
        if missing or extra:
            raise ValueError(f"calibration joint {i}: missing {missing}, unknown {extra}")
        out.append(JointCal(j["name"], j["id"], j["zero"], j["sign"], j["lo"], j["hi"],
                            j.get("units", "normalized" if j["name"] == "gripper" else "rad")))
    names = tuple(j.name for j in out)
    if names != JOINTS:
        raise ValueError(f"calibration names joints {list(names)}; an SO-101 has {list(JOINTS)} in that order")
    ids = [j.servo for j in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"calibration repeats a servo id: {ids}")
    if out[-1].units != "normalized" or any(j.units != "rad" for j in out[:-1]):
        raise ValueError("the five arm joints are rad and the gripper is normalized")
    return tuple(out)


class FeetechArm:
    """The servos of one SO-101 (follower or leader) on one bus, in joint units. Shared by the robot and the leader.

    ``open_bus`` makes a connected ``FeetechBus`` (a serial port for a real arm, the fake bus in tests). Connect
    reads only: every servo answers a ping and reads the expected model number, and the torque state is read, never
    written. ``torque`` is ``on``, ``off``, ``mixed`` or ``unknown`` (not connected, or a torque write failed)."""

    def __init__(self, joints: tuple[JointCal, ...], open_bus: Callable[[Callable[[dict], None]], FeetechBus], *,
                 model_number: int = STS3215_MODEL, who: str = "arm",
                 on_event: Callable[[dict[str, Any]], None] | None = None):
        if isinstance(model_number, bool) or not isinstance(model_number, int) or not 0 <= model_number <= 0xFFFF:
            raise ValueError(f"model_number must be a whole number, got {model_number!r}")
        self.joints = joints
        self.ids = [j.servo for j in joints]
        self.model_number = model_number
        self.who = who
        self._open_bus = open_bus
        self._user = on_event or (lambda e: None)
        self.events: list[dict[str, Any]] = []
        self.bus: FeetechBus | None = None
        self.torque = "unknown"
        self.last_goal: dict[int, int] | None = None  # the goal ticks last verified on the servos
        #: held for each connect, disconnect, torque write and goal write, so a check of ``torque`` and the writes
        #: that rely on it happen as one step
        self._lock = threading.RLock()

    def _event(self, e: dict[str, Any]) -> None:
        e = {**e, "arm": self.who}
        self.events.append(e)
        self._user(e)

    @property
    def connected(self) -> bool:
        return self.bus is not None and not self.bus.closed

    def need(self) -> FeetechBus:
        if not self.connected:
            raise RuntimeError(f"{self.who} is not connected")
        return self.bus

    def connect(self) -> None:
        with self._lock:
            self._connect()

    def _connect(self) -> None:
        if self.connected:
            return
        bus = self._open_bus(self._event)
        try:
            for s in self.ids:
                bus.ping(s)
                model = unword(bus.read(s, ADDR_MODEL, 2))
                if model != self.model_number:
                    raise BusFault(f"{self.who}: servo {s} reads model number {model}, expected {self.model_number}")
            states = {s: bus.read(s, ADDR_TORQUE, 1)[0] for s in self.ids}
            goals = bus.sync_read(self.ids, ADDR_GOAL, 2)
        except BaseException:
            bus.close()
            raise
        self.bus = bus
        self.torque = self._torque_word(states)
        self.last_goal = {s: unword(g) for s, g in goals.items()}
        self._event({"type": "connected", "torque": self.torque, "torque_registers": states})

    @staticmethod
    def _torque_word(states: Mapping[int, int]) -> str:
        vals = set(states.values())
        return "on" if vals == {1} else "off" if vals == {0} else "mixed"

    def disconnect(self) -> None:
        """Close the port. Writes nothing: torque and the pose stay as they are."""
        with self._lock:
            if self.bus is not None:
                self.bus.close()
                self._event({"type": "disconnected", "torque": self.torque})
            self.bus = None
            self.torque = "unknown"

    def ticks(self) -> dict[int, int]:
        raw = self.need().sync_read(self.ids, ADDR_PRESENT, 2)
        return {s: position(b) for s, b in raw.items()}

    def read(self) -> list[float]:
        t = self.ticks()
        return [j.to_units(t[j.servo]) for j in self.joints]

    def write_torque(self, on: bool) -> None:
        """Explicit torque write to every servo, read back and logged. On: each goal is set to where the servo is
        first (a servo drives to its goal the moment torque comes on), then torque 1. Off: torque 0, and only an
        exact 0 read back counts. Any failure leaves ``torque`` unknown and raises."""
        if not isinstance(on, bool):
            raise ValueError(f"torque is True or False, got {on!r}")
        with self._lock:
            self._write_torque(on)

    def _write_torque(self, on: bool) -> None:
        bus = self.need()
        self.torque = "unknown"  # until every servo reads it back
        try:
            if on:
                here = bus.sync_read(self.ids, ADDR_PRESENT, 2)
                bus.transact([RegWrite(s, ADDR_GOAL, here[s]) for s in self.ids], what=f"{self.who} goal to pose "
                             "before torque on")
                self.last_goal = {s: unword(here[s]) for s in self.ids}
            bus.transact([RegWrite(s, ADDR_TORQUE, bytes([1 if on else 0])) for s in self.ids],
                         what=f"{self.who} torque {'on' if on else 'off'}", kind="torque_write")
        except BaseException as e:
            self._event({"type": "torque_write_failed", "on": on, "error": f"{type(e).__name__}: {e}"})
            raise
        self.torque = "on" if on else "off"
        self._event({"type": "torque", "on": on})

    def goal_ticks(self, values: Sequence[float]) -> dict[int, int]:
        """Joint values to goal ticks. Wrong length, NaN or out of range: ValueError, nothing sent."""
        try:
            vals = [float(v) for v in values]
        except (TypeError, ValueError):
            raise ValueError(f"{self.who} takes {len(self.joints)} numbers") from None
        if len(vals) != len(self.joints):
            raise ValueError(f"{self.who} takes {len(self.joints)} values, got {len(vals)}")
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"{self.who} target holds NaN or infinity")
        return {j.servo: j.to_tick(v) for j, v in zip(self.joints, vals)}

    def write_goal(self, goal: Mapping[int, int]) -> None:
        """One sync write of the goal positions, then one sync read back, with the bus held for both (and for any
        rollback), so no other write lands between them. A mismatch or a fault writes the last verified goals back
        (read back too) and raises ``RegisterWriteRefused``. Needs torque on, a goal for exactly this arm's servos,
        and every tick inside that joint's calibrated range; anything else is refused before anything is sent."""
        with self._lock:
            self._write_goal(goal)

    def _write_goal(self, goal: Mapping[int, int]) -> None:
        goal = dict(goal)  # read once: what is checked is what is sent and what the read back is compared to
        bus = self.need()
        if self.torque != "on":
            raise RuntimeError(f"{self.who} torque is {self.torque}: the arm does not move")
        if sorted(goal) != sorted(self.ids):
            raise ValueError(f"{self.who} goal names servos {sorted(goal)}, this arm has {sorted(self.ids)}")
        cal = {j.servo: j for j in self.joints}
        out = [(cal[s].name, t) for s, t in goal.items()
               if isinstance(t, bool) or not isinstance(t, int) or not cal[s].lo <= t <= cal[s].hi]
        if out:
            raise ValueError(f"{self.who} goal ticks {out} are outside the calibrated range (joint, tick): nothing "
                             "sent")
        with bus._lock:  # the write, its read back and any rollback as one bus transaction
            try:
                bus.sync_write(ADDR_GOAL, {s: word(t) for s, t in goal.items()})
                got = {s: unword(b) for s, b in bus.sync_read(self.ids, ADDR_GOAL, 2).items()}
            except BusFault as e:
                self._goal_rollback(bus, f"goal write: {type(e).__name__}: {e}", e)
            bad = [s for s in self.ids if got[s] != goal[s]]
            if bad:
                s = bad[0]
                self._goal_rollback(bus, f"servo {s} goal reads back {got[s]} after writing {goal[s]}", None)
        self.last_goal = dict(goal)

    def _goal_rollback(self, bus: FeetechBus, why: str, cause: BaseException | None) -> None:
        old = self.last_goal
        if old is None:
            raise RegisterWriteRefused(f"{self.who} {why}; no verified goal to roll back to", rolled_back=False) \
                from cause
        try:
            bus.sync_write(ADDR_GOAL, {s: word(t) for s, t in old.items()}, force=True)
            got = {s: unword(b) for s, b in bus.sync_read(self.ids, ADDR_GOAL, 2, force=True).items()}
            ok = got == old
            detail = "" if ok else f" (reads {got}, old {old})"
        except BusFault as e:
            ok, detail = False, f" ({type(e).__name__}: {e})"
        self._event({"type": "rollback", "what": f"{self.who} goal", "ok": ok, "why": why})
        tail = "rolled back to the last verified goal" if ok else f"ROLLBACK FAILED{detail}: goal state unknown"
        raise RegisterWriteRefused(f"{self.who} {why}; {tail}", rolled_back=ok) from cause
