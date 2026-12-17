"""Simulated sensors for the sim6 cell: three cameras (overhead, front, wrist) and the arm's joint state.

The cameras are drawn by a renderer adapter (``flat`` by default: no GL needed; ``mujoco`` where there is a GL
context). Each camera role is bound to a sim camera by ``cameras`` (role -> sim camera name, default each role to its
own camera); the modality's serial is the sim camera's, as a real device's is, so a station that swaps two roles in
config reads the other camera's picture under each role. ``reference_image`` is always the role's own camera on the
nominal, fresh cell, which is what the station's reference check compares a live view against.

Time. ``clock`` is the station monotonic clock in seconds (``time.monotonic`` by default, the sim clock on a station
running faster than real time). A sample's capture time is that clock when it was read, so times never go back.

Where the cameras are drawn (CHI-1155). By default (``worker=False``) ``read`` draws all three on the caller's thread:
the same state, the same pictures, every run, which a station on sim time and every test that compares two runs
need. That drawing is most of a 50 Hz tick (8.5 of 8.8 ms on an M4 Pro, 19.5 ms on a slow CI runner), so a station on
real time draws them the way real cameras capture, on their own clock (``worker=True``): ``read`` copies the cell's
scene state (``Sim6Arm.scene_state``, microseconds), hands it to a worker process and returns the newest frame the
worker has finished, never waiting for one. Each camera sample then carries the time its scene state was taken, not
the time it was read, and ``latest_frame`` names the sim time it shows; reading the same frame twice gives the same
sample, capture time included, so the loop records it once (``rplat.station.loop``). The worker JPEG encodes too
(``encoded``). A worker that died or has not answered for ``WORKER_STALL_S`` fails the next read, by name. ``open``
starts it and waits for its first frame (at most ``WORKER_READY_S``), so no read ever waits; ``close`` ends it,
killing it if it does not end within ``WORKER_EXIT_S``. Whatever ends ``open`` early (a failure, a Ctrl-C at any
point) ends the worker too. ``close`` first asks the worker's thread to stop (one store), and the thread then ends
the worker itself within ``OWNER_POLL_S`` plus its exit, wherever a Ctrl-C cuts that close short. The sensors let go
of the worker only once it is gone: a ``close`` cut short anywhere leaves them holding it, so the next ``close``, their
collection or the interpreter's exit ends it too, and the worker's thread ends it once the sensors are collected,
even if their finalizer was cut short.

It runs in a process group of its own, in this process's session: a Ctrl-C at the terminal goes to the terminal's
foreground group and never reaches it. It ends when its parent closes its pipe or dies, even stopped (SIGSTOP): when
its parent dies its group is orphaned, and the kernel sends a group that has a stopped process SIGHUP and SIGCONT
(POSIX); it ignores the SIGHUP, and SIGCONT lets it see its parent is gone. On Linux the kernel also kills it when the
thread that started it ends (``PR_SET_PDEATHSIG``).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable

from rplat import stop_signals
from rplat.adapters.robot.sim6 import CAMERAS, Sim6Arm
from rplat.slots import ModalitySpec, SensorSample, Sensors, register

DEFAULT_SIZE = (120, 160)  # rows, columns
JPEG_QUALITY = 90  # the control loop's default (``LoopSettings.jpeg_quality``)
#: how long ``open`` waits for the camera worker to start and finish its first frame (Python, MuJoCo and the
#: renderer load first: about half a second on an M4 Pro)
WORKER_READY_S = 30.0
#: a frame asked of the worker and not back after this long fails the next read: a hung worker, never waited on
WORKER_STALL_S = 2.0
#: how long ``close`` gives the worker to end before it is killed
WORKER_EXIT_S = 1.0
#: how often the worker's thread, idle, checks for a stop no one woke it for, and that its sensors still exist (it
#: ends the worker on either)
OWNER_POLL_S = 0.2


def _png(img: Any) -> bytes:
    import io

    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(img).save(out, format="PNG")
    return out.getvalue()


@dataclass(frozen=True)
class Frame:
    """One set of camera pictures the worker drew: from scene state ``n``, taken at ``capture_ns`` (the sensors'
    clock, ns) when the cell's sim time was ``sim_time``; received by this process at ``receive_ns``."""

    n: int
    capture_ns: int
    sim_time: float
    receive_ns: int
    images: tuple[Any, ...]  # one per camera role, in the order the sensors bind them
    jpegs: tuple[bytes, ...]
    quality: int
    draw_s: float  # what drawing and encoding took in the worker


class _Process:
    """The worker process and this side's ends of its pipes. Started once (``spawn``, by the worker's thread) and
    ended (``end``) by whoever comes first: that thread when it is done, ``close``, or the interpreter's exit. An end
    cut short (a Ctrl-C) is finished by the next one: only an end that saw the process gone marks it ``done``.
    Holds nothing of the worker object, so ending it never keeps that alive."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.conns: tuple[Any, Any] | None = None  # (to the worker, from the worker)
        self._lock = threading.Lock()
        self._ending = False  # an end began: the process never starts from here on
        self.done = False  # the process has exited (or never started) and the pipes are closed

    def spawn(self) -> bool:
        """Start the worker process, in a process group of its own in this session (see the module docstring). False
        if it was ended first: then it never starts."""
        from multiprocessing.connection import Connection

        with self._lock:
            if self._ending:
                return False
            c_in, p_out = os.pipe()  # parent to worker
            try:
                p_in, c_out = os.pipe()  # worker to parent
            except BaseException:
                os.close(c_in)
                os.close(p_out)
                raise
            try:
                self.proc = subprocess.Popen(
                    [sys.executable, "-P", "-m", "rplat.adapters.sensors._sim_worker", str(c_in), str(c_out),
                     str(os.getpid())],
                    pass_fds=(c_in, c_out), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, process_group=0)
            except BaseException:
                os.close(p_out)
                os.close(p_in)
                raise
            finally:
                os.close(c_in)
                os.close(c_out)
            self.conns = (Connection(p_out, readable=False), Connection(p_in, writable=False))
            return True

    def kill(self) -> None:
        """Kill the process now (a stopped one too), if it runs. Never raises."""
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                p.kill()
            except OSError:
                pass

    def end(self, kill: bool = False) -> None:
        """Close the pipes (the worker reads end of file and exits), wait for it ``WORKER_EXIT_S``, then kill it;
        with ``kill``, kill it at once. A process not yet started never starts. Every step is safe to run again, so
        an end cut short anywhere (a Ctrl-C) leaves the rest to the next end: the worker's thread, ``close`` or the
        interpreter's exit. Raises nothing but an interrupt."""
        with self._lock:
            self._ending = True
            if self.done:
                return
            if kill:
                self.kill()
            for c in self.conns or ():
                try:
                    c.close()
                except OSError:
                    pass
            p = self.proc
            if p is not None:
                try:
                    p.wait(WORKER_EXIT_S)
                except subprocess.TimeoutExpired:
                    p.kill()
                    try:
                        p.wait(WORKER_EXIT_S)
                    except subprocess.TimeoutExpired:
                        return  # not gone yet: not done, the next end tries again
            self.done = True


class _CameraWorker:
    """The worker process and the thread (``sim-cameras``) that talks to it. The caller's thread only hands over a
    scene state (``post``) and reads ``latest``; the thread sends the newest state not yet sent, one at a time, and
    puts each answer in ``latest``. States posted while one is drawn are replaced by the newest: the worker draws the
    present, never a backlog.

    Who ends the process. The thread starts it and ends it when the thread is done, whatever ends the thread (a
    failure, ``close``). Python runs signal handlers on the main thread only, so no Ctrl-C lands between the process
    starting and the thread holding it. Building this object starts nothing: its owner holds it first, then calls
    ``start``, so from the moment a process can exist the owner's ``close`` ends it, wherever an interrupt lands.
    The owner lets go of it only once ``close`` returned with the process gone (``ended``). The thread also ends it
    once ``owner`` (held weakly) is gone: the last owner's finalizer cut short (a Ctrl-C) still ends it."""

    def __init__(self, cell: Sim6Arm, renderer: str, size: tuple[int, int], sources: list[str], quality: int,
                 now_ns: Callable[[], int], owner: Any = None):
        self._now_ns = now_ns
        self._owner = None if owner is None else weakref.ref(owner)
        self._quality = quality
        self._cv = threading.Condition()
        self._pending: tuple[int, int, dict[str, Any]] | None = None
        self._n = 0
        self._sent_at: float | None = None  # time.monotonic() when the frame in flight was asked for
        self._stopping = False
        self._launched = False
        self._began = threading.Event()  # the thread runs (so it can be joined)
        self.ready = threading.Event()
        self.failure: str | None = None
        self.latest: Frame | None = None
        self.previous: Frame | None = None
        self._p = _Process()
        self._tx: Any = None
        self._rx: Any = None
        self._init = ("init", type(cell), cell.model, renderer, size, list(sources), quality)
        self._thread = threading.Thread(target=self._run, name="sim-cameras", daemon=True)
        # the thread keeps this object alive while it runs: this ends what is left at the interpreter's exit
        weakref.finalize(self, self._p.end, True)

    @property
    def _proc(self) -> subprocess.Popen | None:
        """The worker process, once the thread has started it."""
        return self._p.proc

    @property
    def ended(self) -> bool:
        """True once the worker process is gone (or never started) and it never starts again."""
        return self._p.done

    def stop(self) -> None:
        """Ask the thread to end the worker. One store, no lock: nothing can cut it in half, and the thread sees it
        within ``OWNER_POLL_S`` (``close`` also wakes it at once)."""
        self._stopping = True

    def _stop_asked(self) -> bool:
        """``close`` was called, or the owner is gone."""
        return self._stopping or (self._owner is not None and self._owner() is None)

    def start(self) -> None:
        """Start the thread, which starts the worker process. Only once this object has an owner whose ``close`` is
        sure to run: from here on a process may exist."""
        self._launched = True
        self._thread.start()

    # ---------------------------------------------------------------- the caller's side: never waits on the worker

    def post(self, capture_ns: int, state: dict[str, Any]) -> int:
        """Hand over the scene state taken at ``capture_ns``; returns its number. Replaces one not yet sent."""
        with self._cv:
            self._n += 1
            self._pending = (self._n, capture_ns, state)
            self._cv.notify_all()
            return self._n

    @property
    def posted(self) -> int:
        """The number of the newest scene state handed over."""
        return self._n

    def problem(self) -> str | None:
        """Why no read may trust this worker now, or None: it failed, or a frame asked of it is overdue."""
        if self.failure is not None:
            return self.failure
        sent = self._sent_at
        if sent is not None and time.monotonic() - sent > WORKER_STALL_S:
            return f"the camera worker has not answered for more than {WORKER_STALL_S:g} s"
        return None

    def wait_for(self, n: int, timeout_s: float) -> bool:
        """Wait until frame ``n`` or a newer one is back (outside a control tick only). False on timeout or failure."""
        with self._cv:
            return self._cv.wait_for(lambda: self.failure is not None or (self.latest is not None and
                                                                          self.latest.n >= n), timeout_s) \
                and self.failure is None

    def close(self) -> None:
        """Stop the thread, end the worker (killed past ``WORKER_EXIT_S``, at once if it never got ready) and close
        its pipes. Idempotent, and safe to run again after a close cut short. Its first step (``stop``) alone is
        enough: the thread sees it within ``OWNER_POLL_S`` even unwoken and ends the worker itself. A close cut short
        before it leaves the owner holding this object (``SimSensors``), so the owner's next close, its collection or
        the interpreter's exit ends the worker."""
        self.stop()
        with self._cv:
            self._cv.notify_all()
        if self._launched and self._began.wait(WORKER_EXIT_S):  # a start cut short may still have started it
            self._thread.join(0.5)
            if self._thread.is_alive():  # stuck in a write the worker does not read: killing it frees the write
                self._p.kill()
                self._thread.join(WORKER_EXIT_S)
        self._p.end(kill=not self.ready.is_set() or self.failure is not None)

    # ---------------------------------------------------------------- the thread

    def _fail(self, why: str) -> None:
        with self._cv:
            if self.failure is None:
                self.failure = why
            self._cv.notify_all()
        self.ready.set()

    def _recv(self, timeout_s: float | None) -> Any:
        """The worker's next message, or None once stopping. Raises if it exits or ``timeout_s`` passes."""
        end = None if timeout_s is None else time.monotonic() + timeout_s
        while not self._stop_asked():
            if self._rx.poll(0.05):
                return self._rx.recv()
            code = self._p.proc.poll()
            if code is not None:
                raise RuntimeError(f"the camera worker exited with status {code}")
            if end is not None and time.monotonic() > end:
                raise TimeoutError(f"the camera worker did not start within {timeout_s:g} s")
        return None

    def _run(self) -> None:
        stop_signals.off_this_thread()  # the stop thread takes stop signals, never this one
        self._began.set()
        ok = False  # the worker answered as it should up to the end: it may end on its own
        try:
            if self._stopping or not self._p.spawn():
                return
            self._tx, self._rx = self._p.conns
            if self._stopping:
                return
            self._tx.send(self._init)
            got = self._recv(WORKER_READY_S)
            if got is None:
                return
            if got != ("ready",):
                raise RuntimeError(f"the camera worker did not start: {got[1] if got[0] == 'error' else got!r}")
            while True:
                ok = True
                with self._cv:
                    while self._pending is None and not self._stop_asked():
                        self._cv.wait(OWNER_POLL_S)  # close wakes it at once; a stop asked unwoken (a close cut
                        # short before its wake) or a gone owner is seen within this
                    if self._stop_asked():
                        return
                    n, capture_ns, state = self._pending
                    self._pending, self._sent_at = None, time.monotonic()
                ok = False
                self._tx.send(("frame", n, state))
                got = self._recv(None)
                if got is None:
                    return
                if got[0] == "error":
                    raise RuntimeError(f"the camera worker failed: {got[1]}")
                _, back, images, jpegs, took = got
                if back != n:
                    raise RuntimeError(f"the camera worker answered frame {back} for frame {n}")
                frame = Frame(n, capture_ns, float(state["time"]), max(capture_ns, self._now_ns()), tuple(images),
                              tuple(jpegs), self._quality, float(took))
                with self._cv:
                    self.previous, self.latest, self._sent_at = self.latest, frame, None
                    self._cv.notify_all()
                self.ready.set()
        except BaseException as e:  # noqa: BLE001 (a thread's failure is the next read's, by name)
            why = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            proc = self._p.proc
            code = None if proc is None else proc.poll()
            if proc is not None and code is None and isinstance(e, (EOFError, OSError)):  # its pipe closed: exiting
                try:
                    code = proc.wait(WORKER_EXIT_S)
                except subprocess.TimeoutExpired:
                    pass
            if code is not None and "exited" not in why:  # a pipe that broke because the worker is gone
                why = f"the camera worker exited with status {code} ({why})"
            self._fail(why)
        finally:
            self.ready.set()
            self._p.end(kill=not ok)  # whatever ended this thread ends the worker: none outlives it


@register("sensors", "sim")
class SimSensors(Sensors):
    """Three cameras and the joint state of a sim6 cell (any arm in it: sim6, sim7), read from the simulation. Sim
    only. A camera's serial is the arm model's (``<model>-cam-<camera>``): two stations with different arms never share
    a camera serial."""

    CAPABILITIES = frozenset({"reference_image"})
    #: it reads a simulation and nothing real (it needs a sim6 cell), as the sim arms it reads say of themselves.
    #: System 0 counts it when it decides whether every device on a station is a fake (``System0.rig_fake``)
    FAKE = True
    REQUIRES = ("pkg:mujoco", "pkg:PIL")
    BLOCKS = "simulated station cameras"

    def __init__(self, robot: Sim6Arm | None = None, renderer: str = "flat", size: tuple[int, int] = DEFAULT_SIZE,
                 cameras: Mapping[str, str] | None = None, rate_hz: float = 30.0,
                 clock: Callable[[], float] = time.monotonic, worker: bool = False,
                 jpeg_quality: int = JPEG_QUALITY):
        from rplat import slots

        if not isinstance(worker, bool):
            raise TypeError(f"worker is True or False, got {worker!r}")
        if isinstance(jpeg_quality, bool) or not isinstance(jpeg_quality, int) or not 1 <= jpeg_quality <= 95:
            raise ValueError(f"jpeg_quality is a whole number from 1 to 95, got {jpeg_quality!r}")
        self._worker_on = worker
        self._quality = jpeg_quality
        self._worker: _CameraWorker | None = None
        self._ender: Any = None
        self._renderer_name = renderer
        self._owns_robot = robot is None
        self._robot = Sim6Arm(clock=clock) if robot is None else robot
        if not isinstance(self._robot, Sim6Arm):
            raise TypeError("sim sensors read a sim6 cell")
        self._render = slots.create("renderer", renderer)
        rows, cols = size
        if not (isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0):
            raise ValueError("size is (rows, columns), both whole numbers > 0")
        self._rows, self._cols = rows, cols
        bound = {n: n for n in CAMERAS} if cameras is None else dict(cameras)
        if set(bound) != set(CAMERAS) or not set(bound.values()) <= set(CAMERAS):
            raise ValueError(f"cameras maps each of {list(CAMERAS)} to a sim camera in {list(CAMERAS)}")
        self._bound = bound
        self._rate = float(rate_hz)
        self._clock = clock
        self._open = False
        self._refs: dict[str, bytes] = {}

    def modalities(self) -> tuple[ModalitySpec, ...]:
        model = self._robot.MODEL
        cams = tuple(ModalitySpec(f"cam_{role}", "image", (self._rows, self._cols, 3), "uint8", self._rate,
                                  serial=f"{model}-cam-{src}", role=f"cam_{role}") for role, src in self._bound.items())
        arm = self._robot.equipment().arms[0]
        state = ModalitySpec(f"{arm.role}/joint_states", "joint_state", (len(arm.joints),), "float64", self._rate,
                             serial=arm.serial, role=arm.role)
        return cams + (state,)

    @property
    def worker(self) -> bool:
        """True when the cameras are drawn by a worker process (see the module docstring)."""
        return self._worker_on

    def open(self) -> None:
        if self._open:
            return
        self._end_worker()  # one a close cut short left: ended before another starts
        if self._owns_robot:
            self._robot.connect()
        if self._worker_on:
            try:
                self._start_worker()
            except BaseException:  # Ctrl-C included, wherever it lands: no worker is left running
                try:
                    self._end_worker()
                finally:
                    if self._owns_robot:
                        self._robot.disconnect()
                raise
        self._open = True

    def _start_worker(self) -> None:
        """Start the camera worker and wait for its first frame, of the cell as it is now: a read never waits.

        The sensors hold the worker before it starts anything (``_CameraWorker.start``): an interrupt at any point
        after leaves it to ``open``'s cleanup, ``close`` or collection, each of which ends it."""
        clock = self._clock  # not a bound method: the worker's thread must not keep these sensors alive

        def now_ns() -> int:
            return int(clock() * 1e9)

        w = _CameraWorker(self._robot, self._renderer_name, (self._rows, self._cols), list(self._bound.values()),
                          self._quality, now_ns, owner=self)  # no process, no thread yet
        self._worker = w
        # the worker's thread keeps the worker itself alive, so its own finalizer would wait for the interpreter's
        # exit: sensors dropped without close end their worker when they are collected
        self._ender = weakref.finalize(self, w.close)
        w.start()
        n = w.post(self._now_ns(), self._robot.scene_state())
        if not w.ready.wait(WORKER_READY_S) or not w.wait_for(n, WORKER_READY_S):
            raise RuntimeError(f"sim cameras: the camera worker gave no frame within {WORKER_READY_S:g} s"
                               + (f": {w.failure}" if w.failure else ""))

    def _end_worker(self) -> None:
        """End the camera worker, if there is one. The sensors let go of it, and of the finalizer that ends it at
        their collection, only once its close returned with the process gone: a close cut short anywhere (a Ctrl-C)
        leaves both in place, for the next close, the collection or the interpreter's exit to finish."""
        w = self._worker
        if w is None:
            return
        w.close()
        if not w.ended:
            return
        ender = self._ender
        if ender is not None:
            ender.detach()
        self._ender = None
        self._worker = None

    def close(self) -> None:
        if self._worker is not None:
            self._worker.stop()  # first: whatever cuts this close short from here, the worker's thread ends it
        self._open = False
        try:
            self._end_worker()
        finally:
            if self._owns_robot:
                self._robot.disconnect()

    def _now_ns(self) -> int:
        return int(self._clock() * 1e9)

    def read(self) -> dict[str, SensorSample]:
        if not self._open:
            raise RuntimeError("sensors are not open")
        t = self._now_ns()
        out: dict[str, SensorSample] = {}
        if self._worker is not None:
            w = self._worker
            why = w.problem()
            if why is not None:
                raise RuntimeError(f"sim cameras: {why}")
            w.post(t, self._robot.scene_state())
            f = w.latest  # set before open returned; replaced whole, never changed in place
            for i, role in enumerate(self._bound):
                out[f"cam_{role}"] = SensorSample(f"cam_{role}", f.capture_ns, f.receive_ns, f.images[i])
        else:
            for role, src in self._bound.items():
                img = self._render.render(self._robot, src, self._cols, self._rows)
                out[f"cam_{role}"] = SensorSample(f"cam_{role}", t, max(t, self._now_ns()), img)
        arm = self._robot.equipment().arms[0]
        out[f"{arm.role}/joint_states"] = SensorSample(f"{arm.role}/joint_states", t, max(t, self._now_ns()),
                                                       self._robot.observe().joints)
        return out

    @property
    def latest_frame(self) -> Frame | None:
        """The newest frame the worker finished (its scene state's number, capture time and sim time), or None when
        the cameras are drawn on the caller's thread."""
        return self._worker.latest if self._worker is not None else None

    def encoded(self, key: str, sample: SensorSample, quality: int) -> bytes | None:
        """The worker's JPEG of exactly this sample's picture at ``quality``, or None (drawn on the caller's
        thread, another quality, or a picture this worker no longer holds): the caller encodes it then."""
        w = self._worker
        if w is None or quality != self._quality or not key.startswith("cam_") or key[4:] not in self._bound:
            return None
        i = list(self._bound).index(key[4:])
        for f in (w.latest, w.previous):
            if f is not None and f.images[i] is sample.data:
                return f.jpegs[i]
        return None

    def wait_for_frame(self, timeout_s: float) -> bool:
        """Wait until the worker has finished a frame of the newest scene state a read handed it, at most
        ``timeout_s``: for the end of an episode, so the writer gets a frame captured after it (ADR 0007), never in
        a control tick. False on timeout or failure, and at once when the cameras are drawn on the caller's thread
        (there is nothing to wait for: a read draws the cell as it is)."""
        w = self._worker
        if w is None:
            return False
        return w.wait_for(w.posted, timeout_s)

    def reference_image(self, key: str) -> bytes:
        """PNG of this camera role's own view of the nominal cell: arm at home, ball at its nominal spot."""
        roles = {f"cam_{r}": r for r in CAMERAS}
        if key not in roles:
            raise KeyError(f"{key!r} is not a camera; cameras: {sorted(roles)}")
        if key not in self._refs:
            cell = Sim6Arm()
            cell.connect()
            self._refs[key] = _png(self._render.render(cell, roles[key], self._cols, self._rows))
        return self._refs[key]
