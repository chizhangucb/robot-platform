"""The dry run of agent-authored motion: a tested contract with I/O tripwires (C08).

A dry run steps the motion's own driver, the very object a run puts where a policy sits in the control loop, against
a virtual arm: a pose the dry run holds in memory, moved to each row as an arm that tracks perfectly would be. No
robot, no System 0, no simulator. It passes only if nothing it ran reached anything outside it and every row is one
System 0 would let through unchanged.

What trips it (``Trip``), each with a named reason, while it is armed:

- ``arm_write``: the write boundary. ``System0.__init__``, ``start`` and ``command``, and on every loaded robot
  and teleop class each method its slot marks as a motor write, and ``connect``, are tripwires for the whole dry
  run.
- ``bus``: a device opened (anything under ``/dev`` but ``/dev/null``), an ``ioctl``, and a line output (every
  marked line write, and ``connect``).
- ``file``: a file written, made, moved, linked or removed outside the dry run's own folder, a write to a bare file
  descriptor or to a relative path (it may be relative to a directory descriptor the audit event does not show), a
  change of working directory, an SQLite database opened outside it.
- ``network``: any socket call, and the standard library's network clients.
- ``process``: a new process or thread, a signal sent, a program run.
- ``native``: a native library loaded (``ctypes``).
- ``import``: a module loaded while armed. The wires sit on the classes loaded when the dry run is armed, so a class
  loaded after it would carry none: an ``import`` statement trips at once, and any module new in ``sys.modules`` at
  the end (``importlib.import_module`` raises no audit event of its own) fails the dry run after.

The file, network, bus, process and native wires are a Python audit hook (``sys.addaudithook``), installed once per
process and inert unless a dry run is armed. A trip is recorded first and then raised into the caller; the dry run
fails on any recorded trip, so code that catches the exception and carries on still fails.

Every row is checked as System 0 would check it, against the station's limits for this arm (from its snapshot's
safety profile): finite, inside the joint limits, and no farther from the last row than ``max_step`` or than
``max_speed`` allows in one step. A row System 0 would clamp fails the dry run: a motion that only runs clamped is
not the motion a person reviewed. The motion must also finish (its driver says every step ended ok) within the
episode's rows.

Every wire watches the thread the dry run steps the motion on; the process's other threads (a server's, a session
writer's) go on as before and are never tripped. A motion's code that starts a thread trips (``process``) before the
thread runs.

Scope, stated so nobody reads more into a pass: the arm here tracks every row exactly; the real arm lags, so a run
can take longer than the dry run said. Writes through a handle opened before the dry run (a file object, the meta
store's connection) raise no audit event, and work handed to a thread that was already running is not watched; the
dry run gives the driver neither. The whole dry run holds System 0's arming lock (``run_if_none_armed``): it never
runs beside armed motion in this process, and nothing in this process arms until it ends.
"""
from __future__ import annotations

import contextlib
import math
import os
import shutil
import sys
import tempfile
import threading
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

TRIP_KINDS = ("arm_write", "bus", "file", "network", "process", "native", "import")
EPS = 1e-9

#: audit events that reach the network, start a process or thread, or load native code: tripped outright
NETWORK_EVENTS = frozenset({"urllib.Request", "http.client.connect", "http.client.send", "ftplib.connect",
                            "ftplib.sendcmd", "smtplib.connect", "smtplib.send", "imaplib.open", "imaplib.send",
                            "poplib.connect", "poplib.putline", "nntplib.connect", "nntplib.putline",
                            "telnetlib.Telnet.open", "telnetlib.Telnet.write", "webbrowser.open"})
PROCESS_EVENTS = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                            "os.forkpty", "os.kill", "os.killpg", "pty.spawn", "os.startfile",
                            "_thread.start_new_thread", "_thread.start_joinable_thread", "signal.pthread_kill"})
NATIVE_EVENTS = frozenset({"ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle"})
BUS_EVENTS = frozenset({"fcntl.ioctl"})
#: audit events that change the file system, with the positions of their path arguments
FILE_EVENTS: dict[str, tuple[int, ...]] = {
    "os.remove": (0,), "os.rename": (0, 1), "os.rmdir": (0,), "os.mkdir": (0,), "os.chmod": (0,),
    "os.chown": (0,), "os.truncate": (0,), "os.symlink": (0, 1), "os.link": (0, 1), "os.utime": (0,),
    "os.chflags": (0,), "os.lchflags": (0,), "os.lchmod": (0,), "os.lchown": (0,), "os.setxattr": (0,),
    "os.removexattr": (0,), "os.mkfifo": (0,), "os.mknod": (0,), "shutil.copyfile": (1,), "shutil.copymode": (1,),
    "shutil.copystat": (1,), "shutil.copytree": (1,), "shutil.rmtree": (0,), "shutil.move": (0, 1),
    "shutil.make_archive": (0,), "shutil.unpack_archive": (1,), "tempfile.mkstemp": (0,), "tempfile.mkdtemp": (0,),
}
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC


class Trip(RuntimeError):
    """Something the dry run reached that it must never reach. ``kind`` is one of ``TRIP_KINDS``."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


@dataclass(frozen=True)
class VirtualArm:
    """What the dry run checks rows against: one arm's joints (as the driver names its columns, ``<arm>/<joint>``),
    their limits from the station's safety profile, where every episode starts, and the loop's timing."""

    names: tuple[str, ...]
    lo: tuple[float, ...]
    hi: tuple[float, ...]
    max_step: tuple[float, ...]
    max_speed: tuple[float, ...]
    start: tuple[float, ...]
    dt: float
    steps_per_call: int
    max_rows: int

    def __post_init__(self) -> None:
        n = len(self.names)
        if n == 0 or len(set(self.names)) != n:
            raise ValueError("the virtual arm names each joint once")
        for what in ("lo", "hi", "max_step", "max_speed", "start"):
            v = getattr(self, what)
            if len(v) != n or not all(isinstance(x, float) and math.isfinite(x) for x in v):
                raise ValueError(f"the virtual arm's {what} is not one finite number per joint")
        if not all(a < b for a, b in zip(self.lo, self.hi)):
            raise ValueError("the virtual arm's limits have lo at or above hi")
        if not all(x > 0 for x in (*self.max_step, *self.max_speed)):
            raise ValueError("the virtual arm's max_step and max_speed must be > 0")
        if not all(a <= q <= b for q, a, b in zip(self.start, self.lo, self.hi)):
            raise ValueError("the virtual arm's start pose is outside its limits")
        if not (math.isfinite(self.dt) and self.dt > 0):
            raise ValueError("the virtual arm's dt must be a finite number > 0")
        for what in ("steps_per_call", "max_rows"):
            v = getattr(self, what)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"the virtual arm's {what} must be a whole number >= 1")


@dataclass(frozen=True)
class DryRun:
    """What one dry run found. ``ok`` only when nothing tripped, nothing failed, no row would be clamped and the
    motion finished."""

    ok: bool
    reason: str | None
    trips: tuple[tuple[str, str], ...] = ()
    calls: int = 0
    rows: int = 0
    finished: bool = False
    end_pose: tuple[float, ...] | None = None
    dt: float | None = None

    @property
    def seconds(self) -> float:
        """How long the motion took on the virtual arm (rows times dt): a lower bound for a real run."""
        return self.rows * self.dt if self.dt else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "reason": self.reason, "trips": [{"kind": k, "detail": d} for k, d in self.trips],
                "calls": self.calls, "rows": self.rows, "finished": self.finished, "seconds": round(self.seconds, 4),
                "end_pose": None if self.end_pose is None else list(self.end_pose)}


@dataclass
class _Armed:
    """The state of the dry run that is armed now."""

    root: str  # the dry run's own folder, real path
    thread: int = field(default_factory=threading.get_ident)  # the thread the dry run steps the motion on
    trips: list[tuple[str, str]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def trip(self, kind: str, detail: str) -> None:
        with self.lock:
            self.trips.append((kind, detail))
        raise Trip(kind, detail)


_ARMED: _Armed | None = None  # the armed dry run, or None: the audit hook does nothing then
_HOOKED = False
_HOOK_LOCK = threading.Lock()
_IN_HOOK = threading.local()


def _inside(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:  # one relative and one absolute, or different drives
        return False


def _real(p: Any) -> str | None:
    """The real path of an absolute path argument, or None: not a path, or a relative one. A relative path may be
    resolved against a directory descriptor (``dir_fd``) that the audit event does not carry, so it is never read as
    being anywhere in particular."""
    if isinstance(p, (str, bytes)) or hasattr(p, "__fspath__"):
        try:
            path = os.fsdecode(p)
        except (TypeError, ValueError):
            return None
        return os.path.realpath(path) if os.path.isabs(path) else None
    return None


def _device(real: str) -> bool:
    return (real == "/dev" or real.startswith("/dev/")) and real != "/dev/null"


def flat_path(p: Any) -> str:
    """A path argument as a short printable form, for a trip's detail."""
    try:
        return repr(os.fsdecode(p))[:120]
    except (TypeError, ValueError):
        return type(p).__name__


def _classify(event: str, args: tuple, root: str) -> tuple[str, str] | None:
    """``(kind, detail)`` when ``event`` reaches past the dry run, else None."""
    if event == "import":
        return "import", f"module {args[0] if args else '?'} loaded during the dry run"
    if event == "open":
        path, mode = (args + (None, None, None))[:2]
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(flags & _WRITE_FLAGS)
        if isinstance(path, int):
            return ("file", f"write to file descriptor {path}") if writing else None
        real = _real(path)
        if real is None:
            return ("file", f"write to {flat_path(path)}, not an absolute path") if writing else None
        if _device(real):
            return "bus", f"open of device {real}"
        if writing and not _inside(real, root):
            return "file", f"write to {real}, outside the dry run"
        return None
    if event.startswith("socket.") or event in NETWORK_EVENTS:
        return "network", event
    if event in PROCESS_EVENTS:
        return "process", event
    if event in NATIVE_EVENTS:
        return "native", event
    if event in BUS_EVENTS:
        return "bus", event
    if event == "os.chdir":
        return "file", "os.chdir during the dry run"
    if event == "sqlite3.connect":
        db = args[0] if args else None
        if db == ":memory:":
            return None
        real = _real(db)
        if real is None or not _inside(real, root):
            return "file", f"sqlite3.connect {real or db!r}, outside the dry run"
        return None
    where = FILE_EVENTS.get(event)
    if where is not None:
        for i in where:
            p = args[i] if i < len(args) else None
            if p is None:
                continue
            real = _real(p)
            if real is None or not _inside(real, root):
                return "file", f"{event} {real or p!r}, outside the dry run"
    return None


def _hook(event: str, args: tuple) -> None:
    armed = _ARMED
    if armed is None or armed.thread != threading.get_ident() or getattr(_IN_HOOK, "on", False):
        return  # another thread of this process (a server's, a writer's) is never the dry run's
    _IN_HOOK.on = True  # what the check itself does (realpath) is never checked again
    try:
        found = _classify(event, args, armed.root)
    finally:
        _IN_HOOK.on = False
    if found is not None:
        armed.trip(*found)


def _install_hook() -> None:
    global _HOOKED
    with _HOOK_LOCK:
        if not _HOOKED:
            sys.addaudithook(_hook)  # for the life of the process; inert unless a dry run is armed
            _HOOKED = True


def _subclasses(cls: type) -> list[type]:
    out, todo = [], [cls]
    while todo:
        c = todo.pop()
        out.append(c)
        todo.extend(c.__subclasses__())
    return list(dict.fromkeys(out))


#: slots whose devices sit behind the write boundary: every marked motor write of theirs, and ``connect``, is wired
WIRED_SLOTS = {"robot": "arm_write", "teleop": "arm_write", "line_io": "bus"}


@contextlib.contextmanager
def _write_boundary(armed: _Armed):
    """Make the write boundary a tripwire for the dry run: System 0's constructor, ``start`` and ``command``, and on
    every loaded class of a robot, teleop or line slot each method its interface marks as a motor write
    (``rplat.slots.base.motor_write_methods``) and ``connect``. A wire trips on the dry run's own thread; any other
    thread of the process goes through to the method as before. An entry that is not a plain function is replaced by
    a wire that trips on every thread: it cannot be passed through safely. Put back exactly as it was on the way out."""
    from rplat import slots
    from rplat.safety.system0 import System0
    from rplat.slots.base import motor_write_methods

    wires: list[tuple[type, tuple[str, ...], str]] = [(System0, ("__init__", "start", "command"), "arm_write")]
    for slot, kind in WIRED_SLOTS.items():
        iface = slots.INTERFACES[slot]
        names = (*motor_write_methods(iface), "connect")
        wires += [(c, names, kind) for c in _subclasses(iface)]
    saved: list[tuple[type, str, Any]] = []

    def wire(cls: type, name: str, kind: str, orig: Any) -> Callable[..., Any]:
        plain = isinstance(orig, types.FunctionType)

        def tripwire(*a: Any, **k: Any) -> Any:
            if not plain or armed.thread == threading.get_ident():
                armed.trip(kind, f"{cls.__name__}.{name}")
            return orig(*a, **k)
        return tripwire

    try:
        for cls, names, kind in wires:
            for name in names:
                if name in cls.__dict__:
                    orig = cls.__dict__[name]
                    saved.append((cls, name, orig))
                    setattr(cls, name, wire(cls, name, kind, orig))
        yield
    finally:
        for cls, name, orig in reversed(saved):
            setattr(cls, name, orig)


def _check_row(arm: VirtualArm, row: Sequence[float], pose: Sequence[float], at: int) -> str | None:
    """Why System 0 would not let ``row`` through unchanged from ``pose``, or None."""
    if len(row) != len(arm.names):
        return f"row {at} has {len(row)} values for {len(arm.names)} joints"
    for j, (x, q) in enumerate(zip(row, pose)):
        name = arm.names[j]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return f"row {at}: {name} is {x!r}, not a finite number"
        if not arm.lo[j] - EPS <= x <= arm.hi[j] + EPS:
            return (f"row {at}: {name} at {x:.4f} is outside the station's limits [{arm.lo[j]:.4f}, "
                    f"{arm.hi[j]:.4f}]: System 0 would clamp it")
        d = abs(x - q)
        if d > arm.max_step[j] + EPS:
            return (f"row {at}: {name} moves {d:.4f} in one step, more than the station's max_step "
                    f"{arm.max_step[j]:.4f}: System 0 would clamp it")
        if d / arm.dt > arm.max_speed[j] + EPS:
            return (f"row {at}: {name} moves at {d / arm.dt:.4f} per second, more than the station's max_speed "
                    f"{arm.max_speed[j]:.4f}: System 0 would clamp it")
    return None


def _step(make_driver: Callable[[], Any], arm: VirtualArm) -> DryRun:
    """Drive the motion on the virtual arm until its driver halts or the episode's rows run out."""
    import numpy as np

    from rplat.slots import PolicyInput

    driver = make_driver()
    obs = [p for p in driver.observation_spec() if p.kind == "joint_state"]
    if len(obs) != 1:
        return DryRun(False, f"the motion reads {len(obs)} joint states; a dry run drives one arm")
    key = obs[0].key
    names = tuple(driver.action_spec().names)
    if names != arm.names:
        return DryRun(False, f"the motion drives {list(names)}, the station's arm is {list(arm.names)}")
    pose, calls, rows = list(arm.start), 0, 0
    while rows < arm.max_rows:
        chunk = driver.infer(PolicyInput(observations={key: np.asarray(pose, dtype=float)},
                                         time_ns=int(round((rows + 1) * arm.dt * 1e9))))  # the loop's clock
        calls += 1
        if driver.halt.reason is not None:  # the plan ended: what came back is the hold reply, never run
            break
        if tuple(chunk.names) != arm.names:
            return DryRun(False, f"call {calls} returned columns {list(chunk.names)}", calls=calls, rows=rows,
                          end_pose=tuple(pose), dt=arm.dt)
        for i in range(min(arm.steps_per_call, chunk.horizon)):
            row = tuple(chunk.row(i))
            why = _check_row(arm, row, pose, rows)
            if why is not None:
                return DryRun(False, why, calls=calls, rows=rows, end_pose=tuple(pose), dt=arm.dt)
            pose, rows = [float(x) for x in row], rows + 1
            if rows >= arm.max_rows:
                break
    finished = bool(driver.finished) and driver.halt.reason is not None
    if not finished:
        why = driver.halt.reason if driver.halt.reason is not None else (
            f"the motion does not reach its last waypoint within the episode ({arm.max_rows} steps, "
            f"{arm.max_rows * arm.dt:.1f} s)")
        return DryRun(False, f"the motion did not finish: {why}", calls=calls, rows=rows, end_pose=tuple(pose),
                      dt=arm.dt)
    return DryRun(True, None, calls=calls, rows=rows, finished=True, end_pose=tuple(pose), dt=arm.dt)


def _armed_run(make_driver: Callable[[], Any], arm: VirtualArm, armed: _Armed) -> DryRun:
    global _ARMED
    import numpy  # noqa: F401  (loaded before arming: an import while armed may write a bytecode cache)

    from rplat.slots import PolicyInput  # noqa: F401

    _install_hook()
    old = sys.dont_write_bytecode
    result: DryRun | None = None
    failure: str | None = None
    with _write_boundary(armed):
        sys.dont_write_bytecode = True  # a module first imported while armed writes no cache file
        loaded = set(sys.modules)
        _ARMED = armed
        try:
            result = _step(make_driver, arm)
        except Trip:
            pass  # recorded already
        except Exception as e:  # noqa: BLE001 (the motion's own failure fails the dry run, by name)
            failure = f"the motion failed: {type(e).__name__}: {e}"
        finally:
            _ARMED = None
            sys.dont_write_bytecode = old
            new = sorted(set(sys.modules) - loaded)
    if new and not any(k == "import" for k, _ in armed.trips):
        armed.trips.append(("import", f"module {new[0]} loaded during the dry run"
                                      + (f" (and {len(new) - 1} more)" if len(new) > 1 else "")))
    trips = tuple(armed.trips)
    if trips:
        kind, detail = trips[0]
        more = f" (and {len(trips) - 1} more)" if len(trips) > 1 else ""
        base = result or DryRun(False, None)
        return DryRun(False, f"tripped: {kind}: {detail}{more}", trips=trips, calls=base.calls, rows=base.rows,
                      end_pose=base.end_pose, dt=base.dt)
    if failure is not None:
        return DryRun(False, failure)
    assert result is not None
    return result


def warm_up(make_driver: Callable[[], Any], arm: VirtualArm) -> None:
    """Step a throwaway driver through the motion once, unarmed, so every module its code loads lazily is loaded
    before the wires go up (a module loaded while armed trips ``import``). Only for a driver built from the
    platform's own code, where the motion is data: warming code the dry run is meant to test would run it unwatched.
    What it finds is not a verdict; the armed dry run after it is."""
    with contextlib.suppress(Exception):
        _step(make_driver, arm)


def dry_run(make_driver: Callable[[], Any], arm: VirtualArm, *, scratch: str | os.PathLike[str] | None = None) -> DryRun:
    """Dry-run the driver ``make_driver`` builds against ``arm``. The driver is built inside the armed window, so
    whatever its construction reaches trips too. ``scratch``: where the dry run's own folder is made (and removed
    after). Never raises for anything the motion does: every failure is a ``DryRun`` with ``ok`` False and a reason.
    An interrupt (Ctrl-C) still propagates, after the tripwires are taken down."""
    from rplat.safety.system0 import run_if_none_armed

    if not isinstance(arm, VirtualArm):
        return DryRun(False, "no virtual arm to dry-run against")
    root = tempfile.mkdtemp(prefix="dryrun-", dir=None if scratch is None else os.fspath(scratch))
    box: dict[str, DryRun] = {}
    try:
        ran = run_if_none_armed(lambda: box.__setitem__("r", _armed_run(make_driver, arm,
                                                                         _Armed(os.path.realpath(root)))))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    if not ran:
        return DryRun(False, "a System 0 in this process is armed: a dry run never runs beside live motion")
    return box["r"]
