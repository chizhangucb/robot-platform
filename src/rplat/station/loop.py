"""The local control loop: one tick per control period, every command through System 0, every step recorded.

``ControlLoop`` drives one robot at any rate. Its only way to the motors is ``System0``: ``start`` (the motion gate)
and ``stop`` around each episode, ``scene_reset`` for a simulated scene (so a reset is a recorded write, never a
new robot built at a pose), and ``command`` once per tick. It never calls a motor write itself.

One episode, all on one tick schedule (tick ``k`` is due at ``t0 + k * period``):

1. Warm the policy up (one call on a real observation, thrown away), then reset it and its observation history
   (``ChunkExecutor.reset``): nothing carries over. Motion is stopped while this runs.
2. ``System0.start`` (a real arm needs a start token), then ``scene_reset`` to the initial condition on a sim.
   The ``arm_guard``, if given, is entered around the start alone, after the token (a station on a line reads its
   changeover gate there under the index lock, ``rplat.fleet.line``).
3. Auto-home: ticks that move the arm to the start pose from the snapshot's safety profile (control source
   ``scripted_skill``), no joint faster than System 0's speed limit (``StartPose.path``), then hold there until the
   start-pose gate passes. Off the start pose with auto-home off, or still off after it, the episode does not start
   (``StartPoseBlocked``).
4. The first policy call, with the arm held still at the start pose; hold ticks continue until it is back. The
   start pose is checked again on a fresh reading right before the first policy command: an arm pushed off it while
   the call ran blocks the episode.
5. ``episode_start``, then policy ticks: the executor picks each tick's row (``late`` and ``stale`` flags, see
   ``rplat.station.executor``), System 0 checks and writes it (under the policy's halt lock, from the last look at
   the halt through the write: a policy that halted gets a hold instead), and the loop records the commanded action, the
   applied action and the control step with its control source and chunk provenance. After the command it reads
   the arm and the cameras, records them, and starts the next policy call when one is due. A camera on its own
   clock (a real one; a simulated station on real time, whose cameras a worker process draws, CHI-1155) hands over
   its newest finished frame: one read again is recorded once, under its own capture time, and one captured before
   a frame already recorded ends the episode held. The tick never waits for a camera.
6. ``System0.stop``, ``episode_end``, one more sensor sample so the writer can commit the episode (with the sim
   camera worker, then its frame of that moment, at most ``FRESH_FRAME_WAIT_S``, never after a stop), and a
   ``control_loop`` event with the measured jitter.

Guards sit right before what they guard, with nothing slow between:

- ``arm_guard`` (a line station's changeover gate, read under the index lock that every changeover write takes),
  after the warm-up and the start token, in one critical section with ``System0.start``, whose torque on is the
  first write;
- the first call's timeout, before the reply can open the episode;
- the start-pose gate, on a fresh reading, before the episode opens and again before its first policy row goes out
  (an opening tick that holds does not count);
- a row's deadline, on a fresh clock reading, as the last step before ``System0.command``, strict, with a margin for
  what System 0 itself takes (measured each tick, stored as ``system0_ms``); then System 0 checks the deadline
  again as its own last step before the motor write (``deadline_ns``, ADR 0014), so a check inside it that is slow
  once cannot land a row late. ``row_sent_late`` records a write that itself returns past the deadline.

Every reply is recorded with its chunk and futures, even one that comes back after its episode (before the next
reset, or on ``close``); a reply none of whose rows went out is marked ``chunk_unused``. The interpreter switch
interval is lowered for an episode and restored whatever fails.

Jitter. A tick's lateness is when it issued its command minus when it was due. The loop never drifts (the schedule
is absolute); a tick that finishes more than a period late skips the ticks it missed, and the step index skips
with it, so ``control_step.step - first_step`` is always the schedule index. ``jitter`` recomputes every tick's
lateness from the recorded control steps and the ``control_loop`` events alone.

Stops. A stop latch during a tick records one ``safety_override`` frame flagged ``stop_latch``, ends the episode
with reason ``stop_latch`` and raises ``Stopped``. Any other failure holds System 0 (latch set, torque on, nothing
more sent), ends the episode ``aborted`` and re-raises. A stop signal (Ctrl-C, SIGTERM, SIGHUP, SIGQUIT) latches
first: the stop handler is in place for the whole episode (``rplat.stop_signals.watching``), from before System 0
arms until after it disarms, and sets the latch as its first step, with no I/O and no lock, from a stop thread that
never waits for this one (a chunk write, a lock wait). Only then does anything else run (the interrupt, a failure
record). The stop event names the arm write in flight at the latch, if any, with its control step (ADR 0007).
The stop event is recorded before the episode ends and before the file is marked whole,
on whatever thread runs the episode: a stop thread's latch leaves telling the listeners to the main thread, which a
server may keep idle in its event loop, so an episode off it records the event itself. A file whose latch was set
while the loop ran is never marked whole without that event. Only the main thread can put the handler in place: an episode off it arms only while a main thread scope has
(``stop_signals.stop_path``), else it refuses (``NoStopPath``) before System 0 starts, and holds before its first
write if System 0 armed with no handler in place (the scope ended between the check and the start). That scope
cannot end under it: its end latches every System 0 armed under it before the handler goes back.

Applied means recorded. A tick runs held from System 0's command to its three records, so a stop signal lands before
the command or after the records. System 0 counts every arm write it starts (``arm_writes``); ``mark_whole`` writes
``recording_complete`` only when the file holds one applied action per write since the loop began. Any gap (an
interrupt that is no signal, a write that raised after reaching the arm) is a named problem (``applied_unrecorded``)
and the file is never indexed.

What a policy reads (for A10): only what the station records, by the policy's observation spec: an arm's joint
states and the camera images (``ObservationSource``), and the task instruction. A policy that asks for the ball's
position or any other simulator truth is refused at load; to see the ball, a policy declares a camera.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from rplat import stop_signals
from rplat.data.session import WHOLE, MarkedWhole, SealedError, SessionReader, joint_topic
from rplat.safety import SafetyError, StopLatched
from rplat.safety.system0 import run_if_none_armed
from rplat.station.executor import ActionMap, ChunkExecutor, LoadRefused, ObservationSource, PolicyError, Sample
from rplat.station.startpose import StartPose, StartPoseBlocked

FIRST_CALL_TIMEOUT_S = 10.0
SETTLE_S = 1.0  # after auto-home, how long the arm may take to come within the start pose tolerance
#: while an episode runs, a thread holding the interpreter lock gives it up after this long (Python's default is 5 ms).
#: Measured with a 46 ms pure-Python policy on its worker thread at 50 Hz: loop lateness p99 10.6 ms at 5 ms,
#: 1.9 ms at 1 ms, 0.76 ms at 0.5 ms, with the policy call 1 ms slower. A policy that holds the lock inside C code
#: ignores it: run such a policy in its own process.
SWITCH_INTERVAL_S = 0.0005
SPIN_NS = 1_000_000  # spin at least the last millisecond before a tick
MAX_SPIN_NS = 15_000_000  # and at most this long, however late the OS wakes us
#: episodes that may freeze the heap (``_FrozenHeap``) before it is thawed and collected: the next one waits for the
#: running ones to end first, at most ``THAW_WAIT_S``
MAX_FROZEN_EPISODES = 8
THAW_WAIT_S = 30.0
#: how long ``mark_whole`` waits for a stop event still on its way (a hold latches first and records its event just
#: after, from its own thread): the file is never marked whole while the latch owes it one (CHI-1130)
STOP_EVENT_WAIT_S = 1.0
#: after an episode ends, how long the loop waits for cameras on their own clock to finish a frame captured after
#: the end, so the writer can commit at once (it commits anyway after ``rplat.data.session.COMMIT_WAIT_S``, 0.5 s)
FRESH_FRAME_WAIT_S = 0.4
FRESH_FRAME_STEP_S = 0.01  # and checks the stop latch this often meanwhile


class _FastSwitch:
    """While any episode runs in this process the interpreter switches threads every ``SWITCH_INTERVAL_S``; when the
    last one ends the interval it found goes back. Counted across threads: an episode that saved and put back its own
    copy would, started second, save the first one's lowered value and leave it for good. Put back only if nothing
    else set its own in the meantime."""

    _lock = threading.Lock()
    _users = 0
    _saved = 0.0
    _set = 0.0

    def __enter__(self) -> None:
        with _FastSwitch._lock:
            if _FastSwitch._users == 0:
                _FastSwitch._saved = sys.getswitchinterval()
                _FastSwitch._set = min(_FastSwitch._saved, SWITCH_INTERVAL_S)
                sys.setswitchinterval(_FastSwitch._set)
            _FastSwitch._users += 1

    def __exit__(self, *exc: Any) -> bool:
        with _FastSwitch._lock:
            _FastSwitch._users -= 1
            if _FastSwitch._users == 0 and sys.getswitchinterval() == _FastSwitch._set:
                sys.setswitchinterval(_FastSwitch._saved)
        return False


stop_signals.wait_in(_FastSwitch.__enter__, _FastSwitch.__exit__)  # an interrupt there would leave the count wrong


class _FrozenHeap:
    """For an episode, everything alive before it is left out of the garbage collector's walks (``gc.freeze``). A
    collection is one C call that holds the interpreter lock for its whole walk, so the stop thread cannot latch until
    it ends: a full collection of a large heap is tens of milliseconds (12.8 ms inside an armed episode of a 20
    episode ``rplat collect``, 186 to 213 ms in CI's test process). Frozen, a collection walks only what this episode
    made.

    Entering freezes (it moves lists, no walk). Counted across threads, like the switch interval: the count goes up
    and down inside the episode's ``watching`` scope, and both are registered with ``stop_signals.wait_in``, so a stop
    signal there latches at once and its interrupt waits: the count stays right. After the scope, once System 0 has
    disarmed and the stop handler is put back, ``thaw_if_last`` thaws and collects (without it every episode froze the
    last one's garbage again and cycles piled up: CI ran out of memory), only if no episode in the process is counted
    and no System 0 in the process is armed (``run_if_none_armed``, which keeps any from arming until it is done);
    else the heap stays frozen until a later episode's end. A stop that comes during that collection waits for it,
    with nothing armed. An interrupt there leaves at worst the heap thawed and not yet collected.

    Overlapping episodes (one starts on a thread before another ends) never bring the count to 0, so on their own they
    would keep the heap frozen, and growing, for good. Once ``MAX_FROZEN_EPISODES`` episodes have been let through
    or frozen since the last thaw, a new one first waits (``make_room``, in its scope before it arms;
    the check and the count are one step, so episodes starting together cannot all pass) until every counted
    episode has ended, so the last one's end thaws and collects; it waits at most ``THAW_WAIT_S`` and never for a
    System 0 armed outside an episode (the heap then stays frozen, as before, and ``make_room`` says why)."""

    _lock = threading.Lock()
    _ended = threading.Condition()  # told whenever an episode counts itself out or the heap is thawed
    _users = 0
    _since_thaw = 0  # episodes let through (``make_room``) or frozen since the heap was last thawed and collected
    _admitted = 0  # of those, the ones ``make_room`` let through that have not frozen yet
    _waiting = 0  # episodes waiting in ``make_room`` now

    def __init__(self) -> None:
        self._ticket = False  # let through by ``make_room``: already counted toward the bound

    def __enter__(self) -> None:
        with _FrozenHeap._lock:
            gc.freeze()
            _FrozenHeap._users += 1
            if self._ticket:
                self._ticket = False
                _FrozenHeap._admitted -= 1
            else:
                _FrozenHeap._since_thaw += 1

    def __exit__(self, *exc: Any) -> bool:
        with _FrozenHeap._lock:
            _FrozenHeap._users -= 1
        with _FrozenHeap._ended:
            _FrozenHeap._ended.notify_all()
        return False

    def release(self) -> None:
        """Let through and never frozen (the episode failed going in): its place under the bound goes back."""
        with _FrozenHeap._lock:
            if self._ticket:
                self._ticket = False
                _FrozenHeap._admitted -= 1
                _FrozenHeap._since_thaw = max(0, _FrozenHeap._since_thaw - 1)

    @staticmethod
    def thaw_if_last() -> None:
        with _FrozenHeap._lock:  # an episode entering meanwhile waits here, before it arms
            if _FrozenHeap._users == 0 and run_if_none_armed(_thaw_and_collect):
                _FrozenHeap._since_thaw = _FrozenHeap._admitted  # let through, not frozen yet: they still count
        with _FrozenHeap._ended:
            _FrozenHeap._ended.notify_all()

    def _admit(self) -> None:
        """Count this episode toward the bound (the lock held). One step for an interrupt: inside the episode's
        ``watching`` scope a stop signal here waits (``wait_in``), so the count and the ticket never part."""
        self._ticket = True
        _FrozenHeap._since_thaw += 1
        _FrozenHeap._admitted += 1

    def make_room(self, timeout_s: float | None = None) -> str | None:
        """Inside an episode's scope, before it arms: once ``MAX_FROZEN_EPISODES`` episodes were let through or froze
        the heap since its last thaw, wait until no episode is counted, then thaw and collect if no System 0 is armed.
        The check and the count are one step under the lock, so episodes starting together never pass the bound
        between them. Counts this episode (``release`` gives the place back if it never enters) and returns None, or
        why the heap stays frozen. Interruptible while it waits: nothing of this episode is armed or counted."""
        timeout_s = THAW_WAIT_S if timeout_s is None else timeout_s
        end = time.monotonic() + timeout_s
        left = timeout_s
        with _FrozenHeap._ended:
            _FrozenHeap._waiting += 1
        try:
            while True:
                with _FrozenHeap._lock:
                    why: str | None = None
                    h = _FrozenHeap
                    # thaw only what froze: one let through and not yet frozen holds nothing to collect
                    if h._since_thaw >= MAX_FROZEN_EPISODES and h._users == 0 and h._since_thaw > h._admitted:
                        if run_if_none_armed(_thaw_and_collect):
                            h._since_thaw = h._admitted  # let through, not frozen yet: they still count
                        else:
                            why = (f"the heap stays frozen after {h._since_thaw} episodes: a System 0 is armed "
                                   "outside any episode")
                    if why is None and h._since_thaw >= MAX_FROZEN_EPISODES:
                        left = end - time.monotonic()
                        if left <= 0:
                            why = (f"the heap stays frozen after {h._since_thaw} episodes: "
                                   f"{h._users + h._admitted} other episode(s) still ran after {timeout_s} s")
                    if why is not None or h._since_thaw < MAX_FROZEN_EPISODES:
                        self._admit()
                        return why
                with _FrozenHeap._ended:  # woken by an episode's end; the short cap covers a wake before this wait
                    _FrozenHeap._ended.wait(min(left, 0.05))
        finally:
            with _FrozenHeap._ended:
                _FrozenHeap._waiting -= 1


def _thaw_and_collect() -> None:
    gc.unfreeze()
    gc.collect()


# an interrupt there would leave the count wrong
stop_signals.wait_in(_FrozenHeap.__enter__, _FrozenHeap.__exit__, _FrozenHeap.release, _FrozenHeap._admit)


#: an episode off the main thread with no working stop path: it does not arm, or holds before its first write
NoStopPath = stop_signals.NoStopPath


class Stopped(RuntimeError):
    """The stop latch was set during an episode: the run ends, a person clears the latch."""


# ---------------------------------------------------------------- clocks


class RealClock:
    """The station's monotonic clock, real time. Station time (what is recorded) is monotonic plus the epoch
    offset measured once, here (ADR 0007)."""

    real = True

    def __init__(self) -> None:
        self.offset_ns = time.time_ns() - time.monotonic_ns()
        self._over: deque[int] = deque([MAX_SPIN_NS // 2], maxlen=50)  # recent oversleeps, ns
        self._spin = MAX_SPIN_NS // 2 + SPIN_NS

    @staticmethod
    def mono_ns() -> int:
        return time.monotonic_ns()

    @staticmethod
    def seconds() -> float:
        return time.monotonic()

    def sleep_until(self, t_ns: int) -> None:
        """Sleep, then spin the last stretch. The stretch is the largest recent oversleep plus a millisecond: an OS
        sleep can wake several milliseconds late (measured 4 to 9 ms on macOS), a spin does not. The spin yields the
        interpreter lock each turn, so a policy call on its worker thread is not held up by it."""
        while True:
            left = t_ns - time.monotonic_ns()
            if left <= 0:
                return
            if left > self._spin:
                want = left - self._spin
                a = time.monotonic_ns()
                time.sleep(want / 1e9)
                over = time.monotonic_ns() - a - want
                self._over.append(over)
                self._spin = min(MAX_SPIN_NS, max(SPIN_NS, max(self._over) + 1_000_000))
            else:
                time.sleep(0)


class SimClock:
    """Sim time: it moves only when the loop waits for the next tick, so a run is as fast as the machine and the
    same every time. For fakes and simulated stations only (System 0 refuses a custom clock on a real device)."""

    real = False

    def __init__(self, start_ns: int = 1_000_000_000):
        self.ns = start_ns
        self.offset_ns = time.time_ns() - start_ns

    def mono_ns(self) -> int:
        return self.ns

    def seconds(self) -> float:
        return self.ns / 1e9

    def sleep_until(self, t_ns: int) -> None:
        self.ns = max(self.ns, t_ns)

    def tick(self, s: float) -> None:
        self.ns += round(s * 1e9)


# ---------------------------------------------------------------- settings and results


@dataclass(frozen=True)
class LoopSettings:
    rate_hz: float
    steps_per_call: int = 5
    episode_s: float = 12.0
    auto_home: bool = True
    home_speed: float = 0.5  # joint units per second, the auto-home move (System 0's limits still apply)
    warm_up: bool = True
    jpeg_quality: int = 90
    first_call_timeout_s: float = FIRST_CALL_TIMEOUT_S

    def __post_init__(self) -> None:
        for what, v in (("rate_hz", self.rate_hz), ("episode_s", self.episode_s), ("home_speed", self.home_speed)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
                raise ValueError(f"{what} must be a number > 0, got {v!r}")

    @property
    def period_ns(self) -> int:
        return round(1e9 / self.rate_hz)

    @property
    def episode_ticks(self) -> int:
        return max(1, round(self.episode_s * self.rate_hz))


@dataclass
class EpisodeResult:
    episode_id: str | None
    index: int
    end_reason: str
    outcome: str = "unknown"
    ticks: int = 0
    flags: dict[str, int] = field(default_factory=dict)
    home_ticks: int = 0
    lateness_ms: dict[str, float] = field(default_factory=dict)
    skipped: int = 0


def _percentiles(xs: list[int]) -> dict[str, float]:
    if not xs:
        return {"p50": 0.0, "p99": 0.0, "max": 0.0}
    a = np.asarray(xs, dtype=float) / 1e6
    return {"p50": round(float(np.percentile(a, 50)), 4), "p99": round(float(np.percentile(a, 99)), 4),
            "max": round(float(a.max()), 4)}


# ---------------------------------------------------------------- the loop


class SensorsFailed(RuntimeError):
    """A sensor read failed in an episode (a camera gone; the sim camera worker dead or hung, CHI-1155), by the
    sensors' own message. The episode ends as any failure in it does (System 0 stops it, the session is sealed), and
    a command says so in one line, never a traceback."""


class RecordingFailed(RuntimeError):
    """A write to the session file failed. The episode ends (held, like any fault) and nothing more is written."""


@dataclass
class CloseResult:
    """What ``ControlLoop.close`` could not put in the file: calls given up on whose ``call_abandoned`` event was not
    written, and the recording failure, if there was one."""

    abandoned: list[str] = field(default_factory=list)
    record_failure: dict[str, Any] | None = None


#: the writer calls that put something in the file; anything else (``committed``, ``meta``) passes through
_WRITES = frozenset({
    "add_arm", "add_camera", "add_policy", "add_stream", "begin_episode", "end_episode", "event", "chunk",
    "predicted_states", "predicted_frame", "joint_states", "image", "action_commanded", "action_applied",
    "control_step", "poll", "mark_whole",
})


class _GuardedWriter:
    """The loop's session writer. No retries: the first write that fails (any part: chunk, futures, state, frame,
    event) marks the recording failed, in the writer itself too (``mark_problem``), writes one best-effort
    ``record_failed`` event, and raises ``RecordingFailed``; every write after it is a no-op. A stop signal during a
    call (waiting for the lock included) sets the stop latch at once and is raised only once the call is done, which
    is no failure. Any ``BaseException`` that escapes a call before the writer returned it is a failure the same way
    and is raised as itself. Once the recording is marked whole every write is refused here, before the writer is called: not
    written, no failure, listed by the writer (``refused``) so the run reports it. Nothing is ever written twice, so
    the file's order is the write order. A write to a sealed file raises ``SealedError`` as before.

    The check and the write run under one lock, for every thread (the loop, a System 0 callback from the watchdog
    thread): once the recording is marked failed, nothing else reaches the file."""

    def __init__(self, writer: Any, now_ns: Callable[[], int]):
        self.raw = writer
        self._now = now_ns
        self.failure: dict[str, Any] | None = None
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.raw, name)
        if name not in _WRITES:
            return attr
        return functools.partial(self.call, name, _value=True)  # no line of its own before ``call``'s guard

    def call(self, name: str, *a: Any, _value: bool = False, **kw: Any) -> Any:
        """One write: (written, what the writer returned), or with ``_value`` only what the writer returned. Not
        written (False) once the recording has failed.

        The hold comes first (``rplat.stop_signals``), before the lock: a stop signal from then on sets the stop
        latch at once in its handler, even while this call waits for the lock or the write stalls, and its
        interrupt is raised only once the call is done. A signal before the hold is raised before anything of this
        call was tried. ``done`` is set only after the writer returned this very call, inside the hold: the one
        proof that it completed, never inferred from the writer having no problem. Anything that escapes before it
        is set (an exception, anything inside the writer) marks the recording failed."""
        with stop_signals.held():
            try:  # first: from the very first line, whatever escapes is caught below
                done: str | None = None
                out = None
                with self._lock:
                    if self.failure is not None:
                        done = "skipped"  # the recording already failed: nothing further is written
                    elif getattr(self.raw, "whole", False) is True:  # marked whole: closed before the marker
                        refuse = getattr(self.raw, "refuse", None)
                        if refuse is not None:
                            refuse(f"{name} {a[0]}" if name == "event" and a else name)
                        done = "refused"
                    else:
                        try:
                            out = getattr(self.raw, name)(*a, **kw)
                        except MarkedWhole:
                            done = "refused"  # after the marker: refused and listed by the writer, the file stays whole
                        else:
                            done = "written"
            except SealedError:
                raise
            except Exception as e:  # noqa: BLE001
                if locals().get("done") is not None:
                    raise  # the call completed; what came after it is raised as itself
                self.fail(name, e, kw.get("policy_call_id"))
                raise RecordingFailed(f"writing {name} failed: {type(e).__name__}: {e}") from e
            except BaseException as e:
                if locals().get("done") is None:  # cut short inside the call: the file cannot be trusted
                    self.fail(name, e, kw.get("policy_call_id"))
                raise
        return out if _value else (done == "written", out)

    def fail(self, part: str, e: BaseException, call_id: str | None = None) -> None:
        """Mark the recording failed (once) and write the one ``record_failed`` event, best effort. Held, then the
        lock: a stop signal meanwhile latches at once and never waits on this I/O."""
        with stop_signals.held(), self._lock:
            self._fail(part, f"{type(e).__name__}: {e}", call_id)

    def problem(self, part: str, why: str) -> None:
        """Mark the recording failed for a problem no write raised (``ControlLoop.mark_whole``'s count check)."""
        with stop_signals.held(), self._lock:
            self._fail(part, why, None)

    def _fail(self, part: str, error: str, call_id: str | None) -> None:
        if self.failure is not None:
            return
        self.failure = {"part": part, "error": error}
        if call_id is not None:
            self.failure["policy_call_id"] = call_id
        mark = getattr(self.raw, "mark_problem", None)
        if mark is not None:  # in the writer itself: it never marks the recording whole, whatever reaches the file
            mark(f"{part}: {self.failure['error']}")
        try:  # best effort, once: the file may not take it
            self.raw.event("record_failed", dict(self.failure), t_ns=self._now())
        except Exception:  # noqa: BLE001
            pass


#: System 0's events that mean it started, stopped or held motion for a loop (``System0.start``, ``stop``, the torque
#: off of a stop). A latch alone is none: a latched System 0 refuses a start at its gate, before torque or any write
MOTION_EVENTS = ("motion_started", "motion_stopped", "torque_off")


class ControlLoop:
    """One robot, one session file, one policy. ``setup`` once, ``run_episode`` per episode, ``close`` at the end."""

    def __init__(self, *, robot: Any, system0: Any, policy: Any, writer: Any, profile: Mapping[str, Any],
                 settings: LoopSettings, clock: RealClock | SimClock, checkpoint: Any, sensors: Any = None,
                 instruction: str = "", threaded: bool = True, sim_latency_s: float | Callable[[int], float] = 0.0,
                 token_for: Callable[[int], Any] | None = None, control_source: str = "policy",
                 record_checkpoint: bool = True,
                 placement: Callable[[], Mapping[str, Any]] | None = None,
                 tick_guard: Callable[[int], None] | None = None,
                 judge: Callable[[], tuple[bool, Mapping[str, Any]]] | None = None,
                 planner_config_id: str | None = None,
                 on_armed: Callable[[], None] | None = None, on_finished: Callable[[], None] | None = None,
                 arm_guard: Callable[[], contextlib.AbstractContextManager[Any]] | None = None):
        if control_source not in ("policy", "human", "planner"):
            raise ValueError(f"control_source is policy, human or planner, got {control_source!r}")
        if (control_source == "planner") != (planner_config_id is not None) or (
                planner_config_id is not None and record_checkpoint):
            raise ValueError("a planner runs the episode exactly when a planner config is given, and then no "
                             "checkpoint is recorded (ADR 0011: an episode names at most one)")
        #: the planner config that runs the episode (C06): recorded in ``planner_load`` and ``episode_start``
        self.planner_config_id = planner_config_id
        #: who the episode's rows come from: ``human`` when the "policy" is a teleop driver (``rplat.station.collect``)
        self.control_source = control_source
        #: False for a source that is not a trained or scripted policy: no checkpoint id in the episode, the chunks or
        #: a ``policy_load`` event (the checkpoint object only carries the execution settings)
        self.record_checkpoint = record_checkpoint
        #: reads where the scene really is, right after a scene reset (sim): recorded as the episode's initial
        #: condition objects, so what is recorded is what was placed, not what was asked for
        self._placement = placement
        #: called once per tick of an open episode with the station time (ns), after the policy worker check; whatever
        #: it raises ends the episode held (a teleop source that stalled)
        self._tick_guard = tick_guard
        #: decides a finished episode's outcome and gives the facts it read, in one read (``rplat.station.collect``):
        #: recorded as ``outcome_evidence`` in the ``episode_end`` event, so the label can be checked from the file.
        #: None keeps A06's way (``robot.task_success()`` after the end, nothing more recorded)
        self._judge = judge
        #: called once System 0 has armed for an episode, before the scene reset, and right after the last policy tick
        #: of an episode that ran to its end, still armed: a station on a line clears and raises its done output there
        #: (``rplat.fleet.line``), since System 0 writes line outputs only while armed. Whatever they raise ends the
        #: episode held, as any other failure
        self._on_armed, self._on_finished = on_armed, on_finished
        #: entered once per episode around ``System0.start`` alone (after the warm-up and the start token; the start's
        #: torque on is the first write): a station on a line takes the index lock and reads its changeover gate
        #: again on entry, so no changeover is written between that read and the arm (``rplat.fleet.line``). What
        #: its entry raises (``GateRefused``) refuses the episode before anything arms: nothing held, nothing written
        self._arm_guard = arm_guard
        self.robot, self.s0, self.policy = robot, system0, policy
        self.w = _GuardedWriter(writer, lambda: self._now())
        self.settings, self.clock, self.sensors = settings, clock, sensors
        self.checkpoint = checkpoint
        self._token_for = token_for or (lambda i: None)
        eq = robot.equipment()
        self.order = list(eq.joint_order)
        if list(profile["joint_order"]) != self.order:
            raise LoadRefused(f"the safety profile is for joints {profile['joint_order']}, the robot has {self.order}")
        from rplat.station.limits import limits_from_profile

        if limits_from_profile(profile, eq) != system0.limits:
            raise LoadRefused("System 0 runs with other limits than the safety profile given to the loop: both come "
                              "from the same station snapshot")
        self.start_pose = StartPose.from_profile(profile)
        self.arms = {a.role: [self.order.index(f"{a.role}/{j.name}") for j in a.joints] for a in eq.arms}
        self.cameras: dict[str, tuple[str, tuple[int, ...]]] = {}  # camera role -> (sensor key, shape)
        #: camera role -> (capture time, sequence) of the last frame recorded: a frame read again is not recorded again
        self._cam_last: dict[str, tuple[int, int]] = {}
        if sensors is not None:
            for m in sensors.modalities():
                if m.kind == "image":
                    self.cameras[m.role] = (m.key, tuple(m.shape))
        ex = checkpoint.execution
        self._verify(policy, ex)
        from rplat.improve.checkpoint import start_problems

        # a trained checkpoint (A10): its artifact, the station's execution settings, a latency result on this host
        bad = start_problems(checkpoint, policy, equipment=eq, rate_hz=settings.rate_hz,
                             steps_per_call=settings.steps_per_call)
        if bad:
            raise LoadRefused("; ".join(bad))
        self.period_s = 1.0 / settings.rate_hz
        self.actions = ActionMap(policy.action_spec(), eq)
        self.observer = ObservationSource(policy.observation_spec(), eq, {r: s for r, (_, s) in self.cameras.items()},
                                          self.period_s, instruction)
        self.futures = "predicted_futures" in getattr(policy, "CAPABILITIES", ())
        self.executor = ChunkExecutor(policy, self.actions, steps_per_call=ex.steps_per_call, period_s=self.period_s,
                                      clock_ns=self._now, dt=ex.dt, horizon=ex.horizon, threaded=threaded,
                                      sim_latency_s=sim_latency_s, futures=self.futures, frame_roles=self.cameras)
        self._step = 0
        self._episodes = 0
        self._applied = None  # last applied command, joint_order
        self._last_flags: tuple[str, ...] = ()
        self._s0_cost: deque[int] = deque(maxlen=100)  # ns from System0.command to the end of its write
        self._margin_ns = 0
        np.percentile(np.zeros(2), 50)  # numpy loads its percentile code on first use (milliseconds): not mid-tick
        self._gate_pending = True  # the start-pose gate runs again before the episode's first policy row
        self._sent_calls: set[str] = set()  # calls whose rows went out this episode
        self._episode_calls: list[str] = []  # calls recorded this episode
        self._sent_late = 0
        self._set_up = False
        self._off_main = False  # this episode runs off the main thread: it checks the stop path (``_stop_path``)
        #: applied means recorded: System 0's arm writes since this loop began, against the ticks whose applied
        #: action is in the file. ``mark_whole`` checks the two agree before the file may say it is whole
        self._writes_base: int | None = getattr(system0, "arm_writes", None)
        #: set by the first System 0 event of motion this loop is given (``MOTION_EVENTS``), or by a start that failed
        #: past its gate (torque may be on: ``System0.start`` holds), never cleared: from then on the file is a record
        #: of a motion attempt and is always kept (``ran_nothing``). A start refused at its gate (latched by a Ctrl-C)
        #: touched nothing and sets nothing
        self._s0_moved = False
        self._applied_recorded = 0
        #: System 0's number for each recent arm write -> its control step, added before each command: a stop event
        #: that names a write in flight gets that write's step from here, however late it is recorded (an episode off
        #: the main thread may be ticks further on by then). Keyed by write: never the latest tick's step
        self._write_steps: dict[int, int] = {}
        #: System 0 events the loop could not record as they were (a write in flight System 0 could not decide, an
        #: exception recording one): ``mark_whole`` names them as a problem, never marks the file whole
        self._event_problems: list[str] = []
        #: the stop latch's count as this loop began: every set after it owes this file its ``stop_latch`` event
        #: (``StopLatch._untold_since``), and ``mark_whole`` waits for it or names it
        self._latch_base: int | None = getattr(getattr(system0, "latch", None), "trips", None)
        #: the latest episode this loop began (its id once the episode opened in the file), whatever ended it
        self.last_episode: EpisodeResult | None = None
        #: System 0 event types recorded in this file, and whether its latch was set before this loop began: a latch
        #: set while this loop ran must have its ``stop_latch`` event in the file before it may say it is whole
        self._s0_recorded: set[str] = set()
        self._latched_before = bool(getattr(getattr(system0, "latch", None), "is_set", False))

    @staticmethod
    def _verify(policy: Any, ex: Any) -> None:
        """The checkpoint's execution settings are what the policy states, or it does not start (ADR 0008)."""
        problems = []
        if policy.action_spec().sha256() != ex.action_spec_sha256:
            problems.append("the policy's action spec differs from its checkpoint's")
        if tuple(policy.observation_spec()) != tuple(ex.observation_spec):
            problems.append("the policy's observation spec differs from its checkpoint's")
        if ex.steps_per_call + 1 > ex.horizon:
            problems.append(f"horizon {ex.horizon} cannot cover {ex.steps_per_call} steps per call while the next "
                            "call runs: it needs steps_per_call + 1 rows")
        if problems:
            raise LoadRefused("; ".join(problems))

    def applied(self) -> dict[str, float] | None:
        """The last command System 0 let through, by joint name (``joint_order``), or None before the first. Read
        from any thread: one reference read of an array the control thread replaces whole, never changes in place.
        A plan driver holds here when its plan ends (C06): never at a row it proposed that never ran."""
        a = self._applied
        return None if a is None else {n: float(x) for n, x in zip(self.order, a)}

    # ------------------------------------------------------------ time and records

    def _now(self) -> int:
        """Station time, ns (what the session file records)."""
        return self.clock.mono_ns() + self.clock.offset_ns

    def _event(self, type_: str, data: Mapping[str, Any] | None = None, **kw: Any) -> bool:
        """Write one event. True only if it reached the writer (False: the recording failed earlier)."""
        return self.w.call("event", type_, dict(data or {}), t_ns=self._now(), **kw)[0]

    def on_system0_event(self, e: Mapping[str, Any]) -> None:
        """System 0's own events (motion started or stopped, stop latch set or cleared) into the session file.
        Never raises: System 0 calls it from inside a start or a stop. One it cannot record as it was is listed
        (``_event_problems``), so the file is never marked whole without it."""
        if e.get("type") in MOTION_EVENTS:
            self._s0_moved = True  # first: whatever the write below does, the file is kept (``ran_nothing``)
        try:
            d = {k: v for k, v in e.items() if k not in ("type", "t_ns")}
            w = d.get("write_in_flight")
            if isinstance(w, dict) and "undetermined" in w:
                self._event_problems.append(f"{e.get('type')}: write in flight undetermined: {w['undetermined']}")
            step = self._write_steps.get(w.get("arm_write")) if isinstance(w, dict) else None
            if step is not None:
                d["write_in_flight"] = {**w, "step": step}  # the control step that write is for
            t = e.get("t_ns")
            name = {"stop_latch_set": "stop_latch"}.get(e.get("type", ""), e.get("type", "system0"))
            self.w.event(name, d, t_ns=(t + self.clock.offset_ns) if isinstance(t, int) else self._now())
            self._s0_recorded.add(str(e.get("type")))
        except Exception as err:  # noqa: BLE001 (a closed file must not turn a stop into a crash; listed instead)
            self._event_problems.append(f"{e.get('type')}: not recorded: {type(err).__name__}: {err}")

    def _tell_stop(self, wait: bool = False) -> None:
        """System 0's ``stop_latch`` event into the file now, on this thread, if its latch is set and no one has
        started to record it. A stop signal sets the latch from the stop thread and leaves telling the listeners
        to the main thread; an episode off it (an agent's run on a server's worker thread) cannot wait for that
        thread, which may be idle in an event loop or under another library's handlers: the stop would land after
        the file was sealed. One another thread is telling (a hold's own thread, a slow listener) is not run twice:
        with ``wait`` it is waited for, at most ``STOP_EVENT_WAIT_S``, so the event comes before the episode's end.
        Run before the episode ends and before the file is marked whole. Raises no error (it is listed); an
        interrupt in it, a second Ctrl-C in the wait, is raised."""
        latch = getattr(self.s0, "latch", None)
        tell = getattr(latch, "_tell_now", None)
        if tell is None or not getattr(latch, "is_set", False):
            return
        try:
            tell()
            if wait:
                self._untold_stops(STOP_EVENT_WAIT_S)
        except Exception as err:  # noqa: BLE001 (listed: the file is then never marked whole)
            self._event_problems.append(f"stop_latch_set: not recorded: {type(err).__name__}: {err}")

    def _stop_unrecorded(self) -> str | None:
        """Why the file lacks the stop event of a latch set while this loop ran, or None. Checked only where System
        0's events reach this loop (it recorded the motion start)."""
        latch = getattr(self.s0, "latch", None)
        if latch is None or self._latched_before or not getattr(latch, "is_set", False):
            return None
        if "motion_started" not in self._s0_recorded or "stop_latch_set" in self._s0_recorded:
            return None
        return f"the stop latch was set ({latch.reason}) but its stop_latch event is not in the file"

    def setup(self) -> None:
        """Streams, the clock offset and the policy load. Warm-up runs before every episode (``run_episode``)."""
        eq = self.robot.equipment()
        for a in eq.arms:
            self.w.add_arm(a.role, [j.name for j in a.joints], self.settings.rate_hz)
        for role in self.cameras:
            self.w.add_camera(role, self.settings.rate_hz)
        self.w.add_policy(predicted_states=self.futures, predicted_cameras=list(self.cameras) if self.futures else ())
        self._event("clock_sync", {"offset_ns": self.clock.offset_ns})
        ex = self.checkpoint.execution
        spec = self.policy.action_spec()
        if self.planner_config_id is not None:
            self._event("planner_load", {"planner_config_id": self.planner_config_id,
                                         "planner_adapter": self.checkpoint.policy_adapter,
                                         "action_spec": spec.canonical_json(), "action_spec_sha256": spec.sha256(),
                                         "inference_config": {"steps_per_call": ex.steps_per_call,
                                                              "horizon": ex.horizon, "dt": ex.dt,
                                                              "rate_hz": self.settings.rate_hz}})
            self._set_up = True
            return
        if not self.record_checkpoint:
            self._event("teleop_load", {"adapter": self.checkpoint.policy_adapter, "action_spec": spec.canonical_json(),
                                        "action_spec_sha256": spec.sha256(),
                                        "inference_config": {"steps_per_call": ex.steps_per_call,
                                                             "horizon": ex.horizon, "dt": ex.dt,
                                                             "rate_hz": self.settings.rate_hz}})
            self._set_up = True
            return
        self._event("policy_load", {
            "checkpoint_id": self.checkpoint.id, "norm_stats_id": ex.norm_stats_id, "action_spec": spec.canonical_json(),
            "action_spec_sha256": spec.sha256(), "policy_adapter": self.checkpoint.policy_adapter,
            "inference_config": {"steps_per_call": ex.steps_per_call, "horizon": ex.horizon, "dt": ex.dt,
                                 "rate_hz": self.settings.rate_hz}})
        self._set_up = True

    def _warm_up(self, index: int) -> None:
        """One call on a real (unrecorded) observation, thrown away, then the policy reset. Before every episode,
        with motion stopped, so a slow first call (lazy loads, compilation) never stalls a tick."""
        joints, images = self._read(record=False)
        self.observer.push(joints, images)
        inp, _ = self.observer.build(self._now())
        took = self.executor.warm_up(inp)
        self._event("policy_warmup", {"checkpoint_id": self.checkpoint.id, "episode_index": index,
                                      "seconds": round(took, 6)})

    def _read(self, record: bool = True) -> tuple[dict[str, Sample], dict[str, Sample]]:
        """Read the arm and the cameras now; record them unless ``record`` is False. Returns samples by role."""
        off = self.clock.offset_ns
        obs = self.robot.observe()
        t = round(float(obs.t) * 1e9) + off
        q = np.asarray(obs.joints, dtype=float)
        joints: dict[str, Sample] = {}
        for role, idx in self.arms.items():
            seq = self.w.joint_states(role, t, q[idx].tolist(), receive_ns=max(t, self._now())) if record else -1
            joints[role] = Sample(q[idx], (joint_topic(role), t, seq))
        self._q = q
        self._q_t = t
        images: dict[str, Sample] = {}
        if self.sensors is not None and self.cameras:
            try:
                got = self.sensors.read()
            except Exception as e:  # noqa: BLE001 (named for the command; the message is the sensors')
                raise SensorsFailed(str(e) or type(e).__name__) from e
            from rplat.data.session import camera_topic
            for role, (key, _) in self.cameras.items():
                s = got[key]
                tc = s.capture_time_ns + off
                seq = -1
                last = self._cam_last.get(role)
                if last is not None and tc < last[0]:
                    raise SensorsFailed(f"camera {role}: a frame captured at {tc} came after one captured at {last[0]}")
                if last is not None and tc == last[0]:
                    seq = last[1]  # the frame already recorded (a camera on its own clock, CHI-1155): never twice
                elif record:
                    seq = self.w.image(role, tc, self._encoded(key, s), receive_ns=max(tc, s.receive_time_ns + off))
                    self._cam_last[role] = (tc, seq)
                images[role] = Sample(s.data, (camera_topic(role), tc, seq))
        return joints, images

    def _encoded(self, key: str, s: Any) -> bytes:
        """The frame's JPEG: the sensors' own when they encoded exactly this frame at the loop's quality (the sim
        camera worker), else encoded here."""
        enc = getattr(self.sensors, "encoded", None)
        got = enc(key, s, self.settings.jpeg_quality) if callable(enc) else None
        return got if isinstance(got, bytes) else self._jpeg(s.data)

    def _jpeg(self, img: Any) -> bytes:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(buf, format="JPEG", quality=self.settings.jpeg_quality)
        return buf.getvalue()

    def _record_chunks(self) -> list[Any]:
        """Record every reply back since the last call: its chunk and predicted futures (ADR 0011), once each. A
        write that fails raises ``RecordingFailed`` (no retry). Also records the executor's bookkeeping problems and
        abandoned calls. Returns the calls recorded now."""
        self._record_problems()
        out = []
        for c in self.executor.arrived():
            if c.chunk is None:
                continue  # a failed call: nothing to write (its error holds the loop)
            self._write_reply(c)
            out.append(c)
            self._episode_calls.append(c.call_id)
        return out

    def _write_reply(self, c: Any) -> None:
        ch = c.chunk
        self.w.chunk(c.response_ns, policy_call_id=c.call_id,
                     checkpoint_id=self.checkpoint.id if self.record_checkpoint else "",
                     names=list(ch.names), horizon=ch.horizon, dt=ch.dt, data=list(ch.data),
                     request_ns=c.request_ns, obs_capture_ns=c.obs_ns,
                     observations=[r for r in c.consumed if r[2] >= 0])
        ps = ch.predicted_states
        if ps is not None:
            self.w.predicted_states(c.response_ns, policy_call_id=c.call_id, names=list(ps.names),
                                    horizon=ps.horizon, dt=ps.dt, data=list(ps.data), obs_capture_ns=c.obs_ns)
        for f in ch.predicted_frames:
            self.w.predicted_frame(f.role, c.response_ns, policy_call_id=c.call_id, offset=f.offset,
                                   dt=f.dt if f.dt is not None else ch.dt, image=f.data,
                                   obs_capture_ns=c.obs_ns, format=f.format)

    def _record_problems(self) -> None:
        """Write the executor's problem and abandonment events. Each is taken off its list only after its event is
        written, so a failed write never loses one (the calls stay in ``close``'s result)."""
        for prob in self.executor.problems():
            if not self._event("policy_call_problem", prob):
                break  # not written: stays listed
            self.executor.problems_recorded(1)
        now = self._now()
        for c in self.executor.abandoned():
            if self._event("call_abandoned", {"policy_call_id": c.call_id, "request_ns": c.request_ns,
                                              "waited_s": (now - c.request_ns) / 1e9}):
                self.executor.abandoned_recorded([c])  # only once its marker is in the file

    # ------------------------------------------------------------ one tick

    def _tick(self, target: np.ndarray | None, *, source: str, call_id: str | None = None,
              offset: int | None = None, flags: tuple[str, ...] = (), deadline_ns: int | None = None) -> int:
        """Command one step through System 0 and record it. ``target`` None holds the last applied pose.

        The checks that guard a policy row run last, right before ``System0.command``, with nothing slow after
        them: first the start-pose gate on a fresh reading (until the episode's first policy row actually goes
        out), then the row's deadline on a fresh clock reading. A row whose deadline is at or within
        ``system0_margin_ns`` of now is not sent: the tick holds, flagged ``stale``. The margin is what System 0's
        own work took recently (its checks, a force read, the write), so System 0 rarely has to refuse. The row
        goes to System 0 with its deadline, and System 0 checks it once more as the last step before the write
        (API version 2, ADR 0014): a row it refuses is held and recorded the same way. ``row_sent_late`` is the
        backstop for a write that itself returns past the deadline. Returns when the command was issued (station
        ns)."""
        sending_row = target is not None and source == self.control_source
        if sending_row and self._gate_pending:
            bad = self.start_pose.problems(np.asarray(self.robot.observe().joints, dtype=float))
            if bad:
                raise StartPoseBlocked(bad)
        with stop_signals.held():  # the command and its records as one: a stop latches at once, raised after both
            t_issue = self._now()  # from here to the command: arithmetic only
            if sending_row and deadline_ns is not None and t_issue + self._margin_ns >= deadline_ns:
                target, sending_row = None, False
                flags = tuple(f for f in flags if f != "late") + ("stale",)
            cmd = self._applied if target is None else target
            s0_deadline = deadline_ns - self.clock.offset_ns if sending_row and deadline_ns is not None else None
            n = getattr(self.s0, "arm_writes", None)
            if isinstance(n, int):
                self._write_steps[n + 1] = self._step
                self._write_steps.pop(n - 63, None)  # the last 64 writes: a stop event is recorded long before
            try:
                step = self.s0.command(cmd, deadline_ns=s0_deadline)
            except StopLatched:
                self._record_step(t_issue, cmd, None, "safety_override", None, None, ("stop_latch",))
                raise
            t_applied = step.t_ns + self.clock.offset_ns
            self._s0_cost.append(max(0, t_applied - t_issue))
            self._margin_ns = self.system0_margin_ns()  # for the next tick, now, never between check and command
            self._applied = step.applied
            commanded = step.commanded
            if step.stale:  # System 0 found the deadline gone after its own checks: it held, the row never went out
                sending_row, commanded = False, step.applied
                flags = tuple(f for f in flags if f != "late") + ("stale",)
            if sending_row:
                self._gate_pending = False
                self._sent_calls.add(call_id)
                if deadline_ns is not None and t_applied > deadline_ns:  # System 0 took longer than its margin
                    self._event("row_sent_late", {"policy_call_id": call_id, "offset": offset,
                                                  "deadline_ns": deadline_ns, "issued_ns": t_issue,
                                                  "written_ns": t_applied})
                    self._sent_late += 1
            flags = tuple(flags) + (("clamped",) if step.clamped else ())
            self._last_flags = flags
            self._record_step(t_issue, commanded, (step.applied, t_applied), source, call_id, offset, flags)
        return t_issue

    def _send(self, pick: Any) -> int:
        """One policy tick: the picked row through ``_tick``, under the policy's halt lock (``executor.halt``) from
        the last look at the halt through System 0's write. A policy that halted while this row was being picked
        (a skill of a plan failed) gets a hold instead: the command System 0 last applied, as this thread holds it.
        The lock is waited for no longer than the row's own deadline less System 0's margin (a skill still deciding
        past that): then the tick holds, flagged ``stale``, as for any row whose time passed before it went out.
        A hold (no row) needs no lock: it moves nothing."""
        kw: dict[str, Any] = {"source": self.control_source, "call_id": pick.call_id, "offset": pick.offset}
        if pick.target is None:
            return self._tick(None, flags=pick.flags, **kw)
        halt = self.executor.halt
        with stop_signals.held():  # taken means released: a stop's interrupt waits for the release
            wait_ns = 0 if pick.deadline_ns is None else pick.deadline_ns - self._margin_ns - self._now()
            if not halt.lock.acquire(timeout=max(0.0, wait_ns / 1e9)):
                return self._tick(None, flags=tuple(f for f in pick.flags if f != "late") + ("stale",), **kw)
            try:
                if halt.reason is not None:
                    return self._tick(None, source=self.control_source)
                return self._tick(pick.target, flags=pick.flags, deadline_ns=pick.deadline_ns, **kw)
            finally:
                halt.lock.release()

    def system0_margin_ns(self) -> int:
        """How long ``System0.command`` takes from the call to the end of the write: the 95th percentile of the
        last 100 ticks (the median while there are fewer than 20). A single slow call does not hold every row after
        it; slow calls that keep coming do."""
        if not self._s0_cost:
            return 0
        a = np.asarray(self._s0_cost)
        return int(np.percentile(a, 95 if len(a) >= 20 else 50))

    def _record_step(self, t_issue: int, commanded: np.ndarray, applied: tuple[np.ndarray, int] | None,
                     source: str, call_id: str | None, offset: int | None, flags: tuple[str, ...]) -> None:
        """One tick's records, held as one: a stop signal latches at once, and its interrupt waits until the
        commanded action, the applied action and the control step are all written, so no tick is half recorded.
        A tick whose applied action reached the file for every arm counts toward ``mark_whole``'s check."""
        with stop_signals.held():
            got = 0
            for role, idx in self.arms.items():
                self.w.action_commanded(role, t_issue, np.asarray(commanded)[idx].tolist())
                if applied is not None:
                    got += self.w.call("action_applied", role, applied[1], applied[0][idx].tolist())[0]
                self.w.control_step(role, t_issue, self._step, control_source=source, takeover_phase="autonomous",
                                    policy_call_id=call_id or "", chunk_offset=offset, flags=flags,
                                    applied_time_ns=applied[1] if applied is not None else None)
            if applied is not None and got == len(self.arms):
                self._applied_recorded += 1

    # ------------------------------------------------------------ one episode

    def run_episode(self, initial_condition: Any = None, *, source: str = "sim", task_id: str | None = None,
                    task_version: int | None = None, trial_plan_id: str | None = None,
                    trial_index: int | None = None) -> EpisodeResult:
        """Reset, home, gate, run one episode, commit it. See the module docstring for the order."""
        if not self._set_up:
            raise RuntimeError("setup() first")
        if self.w.failure is not None:
            raise RecordingFailed(f"the session's recording failed earlier: {self.w.failure}")
        # the stop handler is in place from before System 0 arms until after it disarms: a stop signal at any
        # instant between latches first, in the handler, before any other work (``rplat.stop_signals``). Off the main
        # thread no scope can put it in place: the episode arms only if the main thread's has (``_stop_path``)
        self._off_main = threading.current_thread() is not threading.main_thread()
        self._stop_path()
        heap = _FrozenHeap()
        try:
            with stop_signals.watching():
                try:  # counted (``make_room``) and given back (``release``) inside the scope: an interrupt waits there
                    frozen = heap.make_room()  # before anything of this episode arms: others may end meanwhile
                    if frozen is not None:
                        self._event("heap_frozen", {"why": frozen})
                    with heap:
                        return self._run_episode(initial_condition, source=source, task_id=task_id,
                                                 task_version=task_version, trial_plan_id=trial_plan_id,
                                                 trial_index=trial_index)
                finally:
                    heap.release()  # counted and never entered: its place goes back
        finally:
            _FrozenHeap.thaw_if_last()  # after the scope: System 0 disarmed, the stop handler put back

    def _stop_path(self, armed: bool = False) -> None:
        """Off the main thread: refuse to go on unless a stop signal now latches this System 0 (before the episode,
        right before it arms, and every tick). Armed, a stop signal that came in under its scope has latched it: the
        episode ends as stopped, as it would on the main thread, not as a lost stop path."""
        if self._off_main:
            why = stop_signals.stop_path()
            if why is not None:
                if armed and stop_signals.stopped() and self.s0.latched:
                    raise StopLatched(self.s0.latch.reason)
                raise NoStopPath(f"episode off the main thread: {why}")

    def _run_episode(self, initial_condition: Any, **kw: Any) -> EpisodeResult:
        with _FastSwitch():  # whatever fails, from the warm-up to System 0's stop, the interval goes back
            try:
                result = self._episode(initial_condition, **kw)
            except RecordingFailed as e:
                self._hold_for_recording(str(e))  # a failure in finalisation, after the stop
                raise
            if self.w.failure is not None:  # failed where a write is not allowed to raise (a System 0 event)
                self._hold_for_recording(f"recording failed: {self.w.failure}")
                raise RecordingFailed(f"recording failed: {self.w.failure}")
            return result

    def _episode(self, initial_condition: Any, *, source: str, task_id: str | None, task_version: int | None,
                 trial_plan_id: str | None, trial_index: int | None) -> EpisodeResult:
        st, clock = self.settings, self.clock
        period = st.period_ns
        index = self._episodes
        self._episodes += 1
        result = EpisodeResult(None, index, "aborted")
        self.last_episode = result  # named by a caller whose run a stop or a fault ended (no result returned)
        self._flush_calls()  # replies of the episode before: recorded before the reset drops them
        try:
            if st.warm_up:
                self._warm_up(index)  # ends with the policy reset
            else:
                self.executor.reset()
        finally:
            self._flush_calls(wait=False)  # a reply that finished during the reset's wait; an abandoned call
        self.observer.reset()
        self._gate_pending, self._sent_calls, self._sent_late = True, set(), 0

        lateness: list[int] = []
        first_step = self._step
        t0, k, last_k = clock.mono_ns(), 0, -1
        episode_open = False
        started = False
        self._stop_path()  # nothing armed yet: a refusal here holds nothing
        try:  # before start: whatever fails once it armed (a stop landing as it returns too), the finally stops motion
            token = self._token_for(index)
            # the guard's check (a line's changeover gate) and the start as one critical section: nothing between
            with self._arm_guard() if self._arm_guard is not None else contextlib.nullcontext():
                runs = getattr(self.s0, "_run", None)  # System 0's start count: moves only once a start is past its gate
                try:
                    self.s0.start(token)  # a start that fails raises as before: nothing armed, no hold
                except BaseException:
                    # refused at its gate (latched, a spent token, a bad pose before torque) or interrupted before it,
                    # the count is as it was: nothing touched. Past the gate (torque on, then a failure or a Ctrl-C)
                    # System 0 ended the start, which moves the count: a motion attempt, its file kept. Unknown
                    # count: kept. A refusal by the guard itself never reaches here: nothing touched
                    if not isinstance(runs, int) or getattr(self.s0, "_run", None) != runs:
                        self._s0_moved = True
                    raise
                started = True
            if self._off_main and getattr(self.s0, "stop_scope", None) is None:
                # armed with no handler in place (the main thread's scope ended after the check above): held below,
                # before the first write. Armed under one, that scope's end latches it (``stop_signals``)
                raise NoStopPath("episode off the main thread: System 0 armed with no stop handler in place")
            if self._on_armed is not None:
                self._on_armed()
            recorded_ic = self._ic(initial_condition)
            if initial_condition is not None and self.robot.has("reset_scene"):
                with stop_signals.held():  # the reset and its record as one
                    self.s0.scene_reset(initial_condition)  # through System 0: a recorded write, never a new robot
                    self._event("scene_reset", {"initial_condition": self._ic(initial_condition)})
                if self._placement is not None:  # what the scene really holds now, before the arm moves
                    recorded_ic = {**recorded_ic, "objects": {k: [float(x) for x in v]
                                                              for k, v in self._placement().items()}}
            clock.sleep_until(clock.mono_ns() + period)  # a new capture time: no two samples of a stream share one
            joints, images = self._read()
            self.observer.push(joints, images)
            self._applied = self._q.copy()
            t0 = clock.mono_ns() + period
            lim = self.s0.limits  # the home move asks for nothing System 0 would clamp
            path = self.start_pose.path(self._q, st.home_speed, self.period_s, max_speed=lim.max_speed,
                                        max_step=lim.max_step) if st.auto_home else []
            if not st.auto_home:
                self.start_pose.check(self._q)
            if path:
                self._event("auto_home", {"from": self._q.tolist(), "to": list(self.start_pose.pose),
                                          "ticks": len(path)})
            hold_target = np.asarray(path[-1]) if path else None
            settle_left = round(SETTLE_S * st.rate_hz)
            timeout_ns = round(st.first_call_timeout_s * 1e9)
            first = None
            n_policy = 0
            while True:
                t_sched = t0 + k * period
                clock.sleep_until(t_sched)
                self.executor.check()  # a dead policy worker stops the episode here (held), never goes unseen
                self._stop_path(armed=True)  # a backstop only: the scope's end or a stop has latched System 0 already
                if episode_open and self._tick_guard is not None:
                    self._tick_guard(self._now())
                if self.w.failure is not None:  # a write failed off this thread (a System 0 event)
                    raise RecordingFailed(f"recording failed: {self.w.failure}")
                now = clock.mono_ns()
                self._step = first_step + k
                if first is not None and not episode_open:
                    # the timeout first, so a reply that came back too late never opens the episode
                    waited = (first.response_ns or now + clock.offset_ns) - first.request_ns
                    if waited > timeout_ns:
                        raise PolicyError(f"the first policy call took more than {st.first_call_timeout_s} s")
                    if self.executor.has_chunk(now + clock.offset_ns):
                        # the gate on a fresh reading: the arm may have been pushed while the first call ran.
                        # It runs again right before the first policy row that actually goes out (``_tick``).
                        bad = self.start_pose.problems(np.asarray(self.robot.observe().joints, dtype=float))
                        if bad:
                            raise StartPoseBlocked(bad)
                        first.t_row0_ns = max(t_sched, now) + clock.offset_ns  # held still: rows count from here
                        self._event("first_chunk", {"policy_call_id": first.call_id, "t_row0_ns": first.t_row0_ns})
                        self.w.begin_episode(result.episode_id or self._new_episode(result), source=source,
                                             t_ns=now + clock.offset_ns, task_id=task_id, task_version=task_version,
                                             trial_plan_id=trial_plan_id, trial_index=trial_index,
                                             checkpoint_id=self.checkpoint.id if self.record_checkpoint else None,
                                             planner_config_id=self.planner_config_id,
                                             initial_condition=recorded_ic)
                        episode_open = True
                if episode_open:
                    pick = self.executor.pick(t_sched + clock.offset_ns, now + clock.offset_ns, prev=self._applied)
                    if pick.stale_call is not None:
                        c = pick.stale_call
                        self._event("chunk_stale", {"policy_call_id": c.call_id, "offset": pick.offset,
                                                    "horizon": c.chunk.horizon}, episode_id=result.episode_id)
                    t_issue = self._send(pick)
                    for f in self._last_flags:
                        result.flags[f] = result.flags.get(f, 0) + 1
                    n_policy += 1
                else:
                    target = np.asarray(path[k]) if k < len(path) else hold_target
                    t_issue = self._tick(target, source="scripted_skill")
                    result.home_ticks += 1
                lateness.append(t_issue - clock.offset_ns - t_sched)
                last_k = k
                joints, images = self._read()
                self.observer.push(joints, images)
                self._record_chunks()
                if episode_open and n_policy >= st.episode_ticks:
                    break
                if not episode_open and first is None and k + 1 >= len(path):
                    bad = self.start_pose.problems(self._q)
                    if bad:
                        settle_left -= 1
                        if settle_left <= 0:
                            raise StartPoseBlocked(bad)
                    else:
                        self._event("start_pose", {"ok": True, "pose": self._q.tolist(),
                                                   "tol": self.start_pose.tol})
                        inp, used = self.observer.build(self._q_t)
                        first = self.executor.request(inp, obs_ns=self._q_t, anchor=self._q, consumed=used)
                elif episode_open and self.executor.due():
                    inp, used = self.observer.build(self._q_t)
                    self.executor.request(inp, obs_ns=self._q_t, anchor=self._q, consumed=used)
                k += 1
                late = clock.mono_ns() - (t0 + k * period)
                if late >= period:
                    k += late // period  # skip the ticks already missed; the step index skips with them
            if self._on_finished is not None:
                self._on_finished()  # still armed: the last tick went out, nothing more is sent this episode
            result.end_reason = "finished"
        except StartPoseBlocked:
            raise  # not a fault: motion stops normally, the latch stays clear
        except StopLatched:
            if not started:
                raise  # the start itself met the latch: as before, nothing armed
            result.end_reason = "stop_latch"
            raise Stopped(f"stop latch: {self.s0.latch.reason}") from None
        except BaseException as e:
            if not isinstance(e, SafetyError) and (started or self.s0.armed):
                self.s0.hold(f"abnormal exit: {type(e).__name__}: {e}")
            raise
        finally:
            try:
                self._tell_stop(wait=True)  # the stop event before the episode ends, whichever thread runs it
            finally:  # an interrupt in that wait (a second Ctrl-C) still stops and finishes the episode
                try:
                    self.s0.stop()  # nothing to do when it never armed
                finally:
                    if started:  # a start that failed ran no episode: nothing to finish, as before
                        result.ticks = len(lateness)
                        result.skipped = (last_k + 1) - len(lateness)
                        result.lateness_ms = _percentiles(lateness)
                        if self._sent_late:
                            result.flags["sent_late"] = self._sent_late
                        self._finish(result, episode_open, t0, first_step, lateness)
        return result

    def _hold_for_recording(self, reason: str) -> None:
        """A recording failure ends the episode through the same path as any fault: hold (latch). Once: a failure
        during the ticks has held already."""
        if not self.s0.latched:
            self.s0.hold(f"abnormal exit: RecordingFailed: {reason}")

    def _new_episode(self, result: EpisodeResult) -> str:
        from rplat.schema import new_id

        result.episode_id = new_id("ep")
        return result.episode_id

    @staticmethod
    def _ic(ic: Any) -> dict[str, Any]:
        if ic is None:
            return {}
        return ic.model_dump(mode="json") if hasattr(ic, "model_dump") else dict(ic)

    def _finish(self, result: EpisodeResult, episode_open: bool, t0: int, first_step: int,
                lateness: list[int]) -> None:
        """End the episode, give the writer a sample after the end, wait for the commit, store the jitter. Every
        reply recorded this episode whose rows never went out is marked ``chunk_unused``."""
        st = self.settings
        self._record_chunks()  # replies already back; one still running is recorded before the next reset
        for cid in self._episode_calls:
            if cid not in self._sent_calls:
                self._event("chunk_unused", {"policy_call_id": cid, "reason": "no row of it was executed"})
        self._episode_calls = []
        if episode_open:
            if self._judge is not None:
                evidence = None
                if result.end_reason == "finished":
                    try:
                        ok, facts = self._judge()
                        result.outcome = "success" if ok else "failure"
                        evidence = {"outcome": result.outcome, **facts}
                    except Exception:  # noqa: BLE001 (no verdict is unknown, never a guess)
                        result.outcome = "unknown"
                self.w.end_episode(result.end_reason, t_ns=self._now(),
                                   extra={"outcome_evidence": evidence} if evidence else None)
            else:
                self.w.end_episode(result.end_reason, t_ns=self._now())
            if self._judge is None and self.robot.has("success_signal") and result.end_reason == "finished":
                try:
                    result.outcome = "success" if self.robot.task_success() else "failure"
                except Exception:  # noqa: BLE001 (no verdict is unknown, never a guess)
                    result.outcome = "unknown"
            self.clock.sleep_until(self.clock.mono_ns() + st.period_ns)  # a sample captured after the end
            try:
                self._read()
                # cameras on their own clock (the sim camera worker) give their newest finished frame, which may
                # predate the end: wait, here and never in a tick, for the frame of the state just read, then record
                # it. Not after a stop: a stop never waits for a camera; the commit then lists it in late_streams
                if getattr(self.sensors, "worker", False) is True and self._fresh_frame():
                    self._read()
            except Exception:  # noqa: BLE001 (the writer commits after its wait anyway)
                pass
            deadline = time.monotonic() + 2.0
            while self.w.failure is None and not self.w.committed and time.monotonic() < deadline:
                self.w.poll()
                time.sleep(0.005)
        self._event("control_loop", {
            "rate_hz": st.rate_hz, "period_ns": st.period_ns, "t0_ns": t0 + self.clock.offset_ns,
            "first_step": first_step, "ticks": len(lateness), "skipped": result.skipped,
            "lateness_ms": result.lateness_ms, "episode_id": result.episode_id,
            "system0_ms": _percentiles(list(self._s0_cost)), "sent_late": self._sent_late}, episode_id=None)
        self._step += 1

    def _fresh_frame(self) -> bool:
        """Wait for the camera worker's frame of the state just read, at most ``FRESH_FRAME_WAIT_S``, in short steps:
        a stop latched before or during the wait ends it at once (a stop never waits for a camera). True when the
        frame is back."""
        end = time.monotonic() + FRESH_FRAME_WAIT_S
        while not self.s0.latched:
            left = end - time.monotonic()
            if left <= 0:
                return False
            if self.sensors.wait_for_frame(min(FRESH_FRAME_STEP_S, left)) is True:
                return not self.s0.latched
        return False

    def _flush_calls(self, *, wait: bool = True, reason: str = "replied after its episode") -> None:
        """Record every reply not yet recorded (chunk and futures), and mark each as not executed
        (``chunk_unused``). With ``wait``, first wait for a call still running. Runs again after any later wait
        (the reset's, the worker's on close), so a reply that finishes at any point before close returns is
        recorded. A recording that failed, or a sealed file, records nothing more."""
        try:
            if wait:
                self.executor.wait(self.settings.first_call_timeout_s)
            for c in self._record_chunks():
                self._event("chunk_unused", {"policy_call_id": c.call_id, "reason": reason})
        except (SealedError, RecordingFailed):
            pass  # nothing more can be recorded: the record_failed event (if any) says why
        finally:
            self._episode_calls = []

    def close(self) -> CloseResult:
        """Record any reply still outstanding, stop the policy worker (one deadline; a call that hangs past it is
        ``call_abandoned``), then record whatever finished in time. Never raises for a recording failure. Returns
        what could not be recorded."""
        try:
            self._flush_calls(wait=False)  # the executor's close does the one wait, on its own deadline
        finally:
            try:
                self.executor.close()
            finally:
                self._flush_calls(wait=False)
        self._closed_with = CloseResult([c.call_id for c in self.executor.abandoned()], self.w.failure)
        return self._closed_with

    def ran_nothing(self) -> bool:
        """True only when System 0 never started motion for this loop (no event of ``MOTION_EVENTS``), made no arm
        write since the loop began, and is not armed: nothing moved, so the file holds no episode (``begin_episode``
        comes after the arm). Setup, and a first episode's warm-up, may have run. Anything it cannot prove (System 0
        does not count its writes) is False: the file is kept."""
        writes = getattr(self.s0, "arm_writes", None)
        return (not self._s0_moved and isinstance(writes, int) and isinstance(self._writes_base, int)
                and writes == self._writes_base and getattr(self.s0, "armed", True) is False)

    def mark_whole(self, interrupted: bool = False) -> bool:
        """Write ``recording_complete`` (``WHOLE``), the last thing the loop writes, when no write failed: the
        file's own positive word that the recording is whole. ``close`` must have returned, or been stopped by a
        Ctrl-C (``interrupted``: nothing failed, a reply still out is simply not recorded). It goes through the
        guarded writer to ``SessionWriter.mark_whole``, which refuses it after any failed or interrupted write and
        refuses every data write after it. True if written."""
        closed = getattr(self, "_closed_with", None)
        if closed is None and not interrupted:
            return False
        if (closed is not None and closed.record_failure is not None) or self.w.failure is not None:
            return False
        gap = self.unrecorded_writes()
        if gap is not None:  # applied means recorded, or the file says so: a named problem, never whole
            self.w.problem("applied_unrecorded", gap)
            return False
        self._tell_stop()  # a latch set after the episode ended: its event lands now, before the marker
        untold = self._untold_stops(STOP_EVENT_WAIT_S)  # one another thread is telling (a hold) is waited for
        lost = self._stop_unrecorded()
        if untold or lost:
            self.w.problem("stop_event", "; ".join(x for x in (lost, untold) if x))
            return False
        if self._event_problems:  # a System 0 event the file does not hold as it was: named, never whole
            self.w.problem("stop_event", "; ".join(self._event_problems))
            return False
        with self.w._lock:  # the last check and the marker as one step: a stop event waits for this lock to write
            untold = self._untold_stops(0.0)
            if untold:  # a set since the wait: its event would come after the marker, so the file is not whole
                self.w.problem("stop_event", untold)
                return False
            return self._event(WHOLE, {"episodes": self._episodes}) and self.w.failure is None

    def _untold_stops(self, wait_s: float) -> str | None:
        """Why the file may not hold every stop event this loop owes, or None. A stop latch set since this loop began
        whose listeners are not told yet (a hold latches before it records its event, from its own thread) is waited
        for, at most ``wait_s``; one never told (an interrupt as its event was built) is named. A System 0 whose latch
        cannot say is named too."""
        untold_since = getattr(getattr(self.s0, "latch", None), "_untold_since", None)
        base = self._latch_base
        if not callable(untold_since) or not isinstance(base, int) or isinstance(base, bool):
            return "System 0's stop latch cannot say whether every stop event reached the file"
        deadline = time.monotonic() + wait_s
        while True:
            left = untold_since(base)
            if not left:
                return None
            if time.monotonic() >= deadline:
                return (f"stop latch set {left} has no stop_latch event in the file "
                        f"{'yet' if not wait_s else f'after {wait_s} s'}: its listeners were never told")
            time.sleep(0.001)

    def unrecorded_writes(self) -> str | None:
        """Why the file does not hold one applied action for every arm write System 0 made since this loop began, or
        None when it does. A write counts from the moment System 0 calls the arm (``System0.arm_writes``), so one
        that raised part way counts too; a tick counts once its applied action is in the file for every arm. Any
        gap between the two (an interrupt between the command and its records, a write that raised after reaching
        the arm) is named here."""
        writes = getattr(self.s0, "arm_writes", None)
        if not isinstance(writes, int) or not isinstance(self._writes_base, int):
            return "System 0 does not count its arm writes: the recording cannot show every applied command is in it"
        n = writes - self._writes_base
        if n != self._applied_recorded:
            return (f"System 0 wrote {n} arm commands, the file holds the applied action of "
                    f"{self._applied_recorded}")
        return None


# ---------------------------------------------------------------- jitter from the file


def jitter(path: Any) -> dict[str, Any]:
    """Every tick's lateness, recomputed from the recorded control steps and ``control_loop`` events alone:
    ``log_time - (t0 + (step - first_step) * period)``. Returns per-segment and overall p50, p99 and max (ms)."""
    from rplat.data.session import control_topic

    r = SessionReader(path)
    segs = [e["data"] for e in r.events() if e["type"] == "control_loop"]
    roles = sorted({s.role for s in r.streams() if s.kind == "control_step"})
    if not roles:
        return {"ticks": 0, "segments": []}
    times = {}
    for m in r.messages([control_topic(roles[0])]):
        times[m.data["step"]] = m.log_time_ns
    out, every = [], []
    for s in segs:
        late = [times[st] - (s["t0_ns"] + (st - s["first_step"]) * s["period_ns"])
                for st in sorted(times) if s["first_step"] <= st < s["first_step"] + s["ticks"] + s["skipped"]]
        every += late
        out.append({"episode_id": s.get("episode_id"), "ticks": len(late), "skipped": s["skipped"],
                    "lateness_ms": _percentiles(late)})
    return {"ticks": len(every), "rate_hz": segs[0]["rate_hz"] if segs else None, "lateness_ms": _percentiles(every),
            "segments": out}


# ---------------------------------------------------------------- a whole session on a simulated station


class StationBlocked(RuntimeError):
    """The station check did not pass: nothing moves. ``report`` names every block."""

    def __init__(self, report: Any):
        super().__init__(report.text())
        self.report = report


# What a run's session file is when the run returns or is interrupted.
FILE_NOT_ENDED = "not ended"
FILE_INDEXED = "sealed and indexed"
FILE_NOT_INDEXED = "sealed, not indexed: the next collect, run or index rebuild indexes it"
FILE_FAILED = "recording failed: never indexed (a file with a failed write is left unsealed for recover_unsealed)"
FILE_UNSEALED = "unsealed: a crash left it; it is recovered when it is indexed"
FILE_NOT_WHOLE = ("sealed, never indexed: the run did not mark its recording whole (see stopped); a catch-up names it "
                  "every time")
FILE_DROPPED = "removed: the run stopped before System 0 started motion, nothing moved and no episode was recorded"
FILE_UNCHECKED = ("not checked: interrupted while reading it back after the seal; the next collect, run or index "
                  "rebuild checks it, and indexes it if it is sealed and whole")
FILE_STATES = (FILE_NOT_ENDED, FILE_INDEXED, FILE_NOT_INDEXED, FILE_FAILED, FILE_UNSEALED, FILE_NOT_WHOLE,
               FILE_DROPPED, FILE_UNCHECKED)
#: ``WHOLE`` (``recording_complete``, from ``rplat.data.session``) is the event a run writes last, before sealing,
#: when its recording is whole (``ControlLoop.mark_whole``). Only a sealed file that has it, no ``record_failed`` and
#: a commit for every episode it started is ever indexed by a run or a catch-up.


class SessionInterrupted(KeyboardInterrupt):
    """Ctrl-C during a recorded run, raised once the file is sealed and (when it could be) indexed. ``result`` is
    the run's result so far: ``result.path`` is the session file and ``result.file_state`` what state it is in."""

    def __init__(self, result: Any):
        self.result = result
        super().__init__(f"interrupted: session {result.path} is {result.file_state}")


@dataclass
class Ended:
    """How a run's session ended: ``closed`` (``ControlLoop.close``, None when it did not return), ``sealed`` (read
    from the file itself), ``indexable`` (sealed, no recording failure), what went wrong while ending, and a
    Ctrl-C (or other ``BaseException``) that came while ending, to raise once the session is indexed."""

    closed: Any
    sealed: bool
    indexable: bool
    problems: list[str]
    interrupt: BaseException | None
    #: why the writer left the file unsealed (a write failed: a recording with a problem is never sealed), or None
    left_unsealed: str | None = None
    #: System 0 never started motion for the run and nothing moved: its file was removed (``end_session(drop_if_nothing_ran=True)``)
    dropped: bool = False
    #: a Ctrl-C cut the read-back after the seal short twice: whether the file is sealed and whole is not known
    unchecked: bool = False

    @property
    def failed(self) -> bool:
        """The recording failed: sealed but not indexable, or left unsealed because a write failed."""
        return not self.indexable and (self.sealed or self.left_unsealed is not None)


def file_state_of(ended: Ended) -> str:
    """What a run's session file is once ``end_session`` returned, before indexing (``FILE_STATES``). Read from what
    ``end_session`` found in the file itself: a file is called sealed only when it was read back sealed."""
    if ended.dropped:
        return FILE_DROPPED
    if ended.unchecked:
        return FILE_UNCHECKED
    if ended.indexable:
        return FILE_NOT_INDEXED
    if ended.left_unsealed is not None:
        return FILE_FAILED
    if ended.sealed:
        return FILE_NOT_WHOLE
    return FILE_UNSEALED


def _steps(steps: Sequence[tuple[str, Callable[[], Any]]], problems: list[str],
           caught: list[BaseException]) -> list[Any]:
    """Run every step, each one in a ``finally`` of the one before, whatever it raises (Ctrl-C included). A step
    that raised an exception is a problem (``<what>: <error>``, then its notes); an interrupt (Ctrl-C, a stop signal) is no failure
    of the step and is only kept in ``caught``, to raise once everything is done."""
    out: list[Any] = [None] * len(steps)

    def run(i: int) -> None:
        if i == len(steps):
            return
        what, fn = steps[i]
        try:
            out[i] = fn()
        except BaseException as e:  # noqa: BLE001 - every step runs; the first interrupt is raised later
            if isinstance(e, Exception):  # with its notes: a step that failed twice says both
                problems.append("; ".join([f"{what}: {type(e).__name__}: {e}", *(getattr(e, "__notes__", None) or ())]))
            caught.append(e)
        finally:
            run(i + 1)

    run(0)
    return out


def _held(fn: Callable[[], Any], caught: list[BaseException]) -> Any:
    """Run ``fn`` to its end with stop signals held (``stop_signals.held``): one that comes meanwhile latches at
    once and its interrupt is raised only once ``fn`` returned; it is kept in ``caught`` here, to raise later, and
    ``fn``'s result is returned. None when an interrupt that is no signal cut ``fn`` short. An exception is raised."""
    out = None
    try:
        with stop_signals.held():
            out = fn()
    except BaseException as e:
        if isinstance(e, Exception):
            raise
        caught.append(e)
    return out


def file_sealed(path: Any) -> bool:
    """Whether the file at ``path`` is sealed, read from the file: what ``finish()`` wrote is what counts."""
    from rplat.data.session import SessionReader

    try:
        return SessionReader(path).sealed
    except Exception:  # noqa: BLE001 - a missing or unreadable file is not sealed
        return False


def recording_problem(path: Any) -> str | None:
    """Why the session file at ``path`` may not be indexed, or None when it may: it is sealed, says positively that
    its recording is whole (``WHOLE``), has no ``record_failed``, and every episode it started has its
    ``episode_commit``. Read from the file alone, never from what a failure event might have said: a file without
    the positive word is never indexed."""
    from rplat.data.session import SessionReader

    try:
        rd = SessionReader(path)
        if not rd.sealed:
            return "not sealed (a run may still be writing it, or a crash left it)"
        evs = rd.events()
    except Exception as e:  # noqa: BLE001 - an unreadable file is never indexed
        return f"cannot be read: {type(e).__name__}: {e}"
    types = {e["type"] for e in evs}
    if "record_failed" in types:
        return "its recording failed (record_failed)"
    if WHOLE not in types:
        return f"no {WHOLE} event: the run that wrote it never said its recording was whole"
    starts = [e["episode_id"] for e in evs if e["type"] == "episode_start"]
    commits = [e["episode_id"] for e in evs if e["type"] == "episode_commit"]
    if len(starts) != len(commits) or set(starts) != set(commits):
        missing = sorted(set(starts) - set(commits))
        return (f"{len(commits)} episode_commit records for {len(starts)} episode_start events"
                + (f" (no commit: {', '.join(missing)})" if missing else ""))
    return None


def end_session(loop: Any, writer: Any, path: Any, release: Sequence[tuple[str, Callable[[], Any]]], *,
                drop_if_nothing_ran: bool = False) -> Ended:
    """Close the loop, mark the recording whole (only when nothing failed), seal the file, then every ``release``
    step (device disconnect, sim close). Each runs whatever the one before raised, Ctrl-C included. A Ctrl-C while
    sealing gets one more try (``close`` is safe to retry, and adds nothing to a recording with a problem) and is
    raised later. The file is indexable only if it is sealed, says it is whole (``recording_problem``), and the writer
    saw no failed or interrupted write (``SessionWriter.problem``). A write refused after the marker is reported.

    Reading the file back after the seal runs held: a Ctrl-C there is kept and raised later, like one in any step,
    never in place of what was found. With ``drop_if_nothing_ran``, a run for which System 0 never started motion
    and made no arm write (``ControlLoop.ran_nothing``: a Ctrl-C or a failure during setup) keeps no file: the loop is closed, the
    file removed (as ``abandon_setup`` does), then every ``release`` step; never indexed, never half a session."""
    problems: list[str] = []
    caught: list[BaseException] = []
    ran_nothing = getattr(loop, "ran_nothing", None)
    if drop_if_nothing_ran and callable(ran_nothing) and _held(ran_nothing, caught) is True:
        return _drop_session(loop, writer, path, release, problems, caught)

    def seal() -> None:
        try:
            writer.close()
        except BaseException as e:
            if isinstance(e, Exception):
                raise
            caught.append(e)  # the Ctrl-C is raised once the session is sealed and indexed
            if isinstance(e.__context__, Exception):  # what was failing when the Ctrl-C came is still a problem
                problems.append(f"sealing the file failed: {type(e.__context__).__name__}: {e.__context__}")
            writer.close()  # one more try: an interrupted close is safe to run again

    def mark() -> bool:  # a Ctrl-C in loop.close is no failure; an exception there is
        return loop.mark_whole(interrupted=bool(caught) and not isinstance(caught[0], Exception))

    got = _steps([("closing the loop failed", loop.close), ("marking the recording whole failed", mark),
                  ("sealing the file failed", seal), *release], problems, caught)
    closed = got[0]
    left = getattr(writer, "left_unsealed", None)

    def read_back() -> tuple[bool, str | None, list[str]]:
        """What the file is, read from the file itself, and the lines to report. No side effect: safe to rerun."""
        lines: list[str] = []
        sealed = file_sealed(path)
        why = recording_problem(path) if sealed else left or "not sealed"
        problem = getattr(writer, "problem", None)
        if why is None and problem is not None:
            why = f"a write failed or was interrupted: {problem}"
        marked = getattr(writer, "whole", None)  # the writer knows; a Ctrl-C right after the marker leaves got[1] None
        if why is None and not (got[1] is True if marked is None else marked):
            why = "the loop did not mark it whole"
        refused = list(getattr(writer, "refused", ()))
        if refused:
            lines.append(f"refused after the recording was marked whole (not in the file): {', '.join(refused)}")
        if (sealed or left) and why is not None and not (closed is not None and closed.record_failure is not None):
            lines.append(f"not indexed: {why}")
        return sealed, why, lines

    found = _held(read_back, caught) or _held(read_back, caught)  # one more try after an interrupt that is no signal
    interrupt = next((e for e in caught if not isinstance(e, Exception)), None)
    if found is None:  # cut short twice: nothing is claimed about the file, and it is not indexed now
        problems.append("not indexed: interrupted while reading the file back after the seal; the next collect, run "
                        "or index rebuild checks it")
        return Ended(closed, False, False, problems, interrupt, left, unchecked=True)
    sealed, why, lines = found
    return Ended(closed, sealed, why is None, problems + lines, interrupt, left)


def _drop_session(loop: Any, writer: Any, path: Any, release: Sequence[tuple[str, Callable[[], Any]]],
                  problems: list[str], caught: list[BaseException]) -> Ended:
    """``end_session`` for a run for which System 0 never started motion: close the loop (its policy worker),
    remove the session file, then every ``release`` step, each whatever the one before raised. A file that could not
    be removed is left unsealed (abandoned, as a crash leaves it) and said so; it is never indexed."""
    def drop() -> None:
        with stop_signals.held():  # the abandon and the unlink as one: a Ctrl-C waits for both
            try:
                writer.abandon()
            finally:
                Path(path).unlink(missing_ok=True)

    got = _steps([("closing the loop failed", loop.close), ("removing the session file failed", drop), *release],
                 problems, caught)
    interrupt = next((e for e in caught if not isinstance(e, Exception)), None)
    if Path(path).exists():
        left = "System 0 never started motion for the run, and removing its file failed: left unsealed, never indexed"
        return Ended(got[0], False, False, problems, interrupt, left)
    return Ended(got[0], False, False, problems, interrupt, None, dropped=True)


def index_session(platform: Any, path: Any, *, lock_timeout_s: float | None = None) -> Any:
    """Index one sealed session file and store its session and episode records. Safe to run again on a file a
    Ctrl-C left half indexed: the index rows are replaced with the same rows, and only records the meta store does
    not hold yet are put. Returns what ``ingest`` built. ``lock_timeout_s``: the most it waits for the index lock
    (``IndexBusy`` past it, nothing indexed); None: as long as it takes."""
    from rplat.data.index import Index

    built = Index(platform.home / "index", lock_timeout_s=lock_timeout_s).ingest(path, meta=platform.meta)
    for rec in (built.session, *built.episodes):
        if platform.meta.try_get(type(rec), rec.id) is None:
            platform.meta.put(rec)
    return built


def store_session(platform: Any, path: Any) -> tuple[str | None, str | None]:
    """Put a sealed session file in the blob store under its index key, ``sessions/<file name>`` (the key retention
    looks for and deletes, ``rplat.data.retention``): the bytes are read once, hashed, and those bytes are put.
    Returns (the sha256 of the bytes the store holds, None), or (None, why not) for a store that refused or failed:
    the file stays where it is, nothing is lost, and retention keeps it (``not_in_blob_store``). A key that already
    holds these bytes is left as it is; one that holds other bytes is never overwritten. An interrupt (Ctrl-C) is
    raised as itself: a put either lands whole or not at all (the blob store renames into place)."""
    blob = getattr(platform, "blob", None)
    key = f"sessions/{Path(path).name}"
    if blob is None:
        return None, f"no blob store to put {key} in"
    try:
        data = Path(path).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if blob.exists(key):
            have = hashlib.sha256(blob.get(key)).hexdigest()
            if have != sha:
                return None, (f"blob key {key} already holds other bytes (sha256 {have[:12]}, the file is "
                              f"{sha[:12]}): left as it is")
            return sha, None
        blob.put(key, data)
        return sha, None
    except Exception as e:  # noqa: BLE001 - a store that fails never loses the session: it is named
        return None, f"putting {key} in the blob store failed: {type(e).__name__}: {e}"


def not_stored(stored: tuple[str | None, str | None], built: Any) -> str | None:
    """Why a session ``store_session`` put (``stored``) is not in the blob store as the index recorded it, or None:
    the put failed, or the bytes stored are not the bytes indexed (retention never deletes such a key)."""
    sha, why = stored
    if why is None and sha != built.session.raw_sha256:
        why = (f"the blob store holds sha256 {str(sha)[:12]} for it, the index recorded "
               f"{str(built.session.raw_sha256)[:12]}: retention will not delete it")
    return why


def restore_labels(index: Any, path: Any, built: Any, raw_sha256: str) -> list[str]:
    """What a collect labels after indexing, rebuilt from the session file, for a file a catch-up indexed: each
    finished episode's outcome from the ``outcome_evidence`` its run recorded in ``episode_end`` (``success`` or
    ``failure``; nothing else, and nothing for an episode with no evidence), and for a teleop session (its
    ``teleop_load`` names the adapter ``teleop_<device>``) the ``teleop:<device>`` label. Tags given to the command
    (``--label``) are not in the file and are not rebuilt. An outcome already decided for an episode, or the same
    label, is never added again. The check and every write run under the index lock (``Index.locked``). The file is
    opened once: its bytes are hashed as they are copied through that handle to a private file, and only that copy
    is parsed, so what is read is exactly what was hashed. Labels come from it only when its sha256 is ``raw_sha256``,
    the bytes the index recorded for the session, and the file is unchanged since it was opened (``check_unchanged``):
    a file replaced at the session's name, even for a moment, gives it no label of another session; nothing is
    restored and the one line returned names it. Returns one line per label refused."""
    import tempfile

    from rplat.data.index import LabelRefused
    from rplat.data.session import SessionError, SessionReader, check_unchanged

    with tempfile.TemporaryDirectory(prefix="rplat-labels-") as tmp:
        copy = Path(tmp) / "session.mcap"
        h = hashlib.sha256()
        with open(path, "rb") as f, open(copy, "wb") as w:
            state = os.fstat(f.fileno())
            while block := f.read(1 << 20):
                h.update(block)
                w.write(block)
        got = h.hexdigest()
        if got != raw_sha256:
            return [f"not restored: the file holds sha256 {got[:12]}, the index recorded {str(raw_sha256)[:12]} for "
                    "the session; nothing was read from it"]
        try:
            check_unchanged(Path(path), (state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns,
                                         state.st_ctime_ns))
        except SessionError as e:
            return [f"not restored: {e}"]
        evs = SessionReader(copy).events()
    out: list[str] = []
    with index.locked():  # the check and the writes as one: a label a person or another catch-up adds waits
        labels = labels_by_episode(index.rows("label"))
        finished = [ep.id for ep in built.episodes if ep.end_reason == "finished"]
        for ep_id, want in labels_to_restore(evs, finished, labels).items():
            for key, value in want:
                try:
                    index.label_committed(ep_id, key, value)
                except (LabelRefused, KeyError) as e:
                    out.append(f"episode {ep_id}: {key}={value} not restored: {e}")
    return out


def labels_by_episode(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[tuple[str, str]]]:
    """Label rows of the index as episode id -> [(key, value), ...]."""
    out: dict[str, list[tuple[str, str]]] = {}
    for r in rows:
        out.setdefault(r["episode_id"], []).append((r["key"], r["value"]))
    return out


def labels_to_restore(evs: Iterable[Mapping[str, Any]], finished: Sequence[str],
                      labels: Mapping[str, list[tuple[str, str]]]) -> dict[str, list[tuple[str, str]]]:
    """What ``restore_labels`` adds, per finished episode, from a session's events (``type``, ``episode_id``,
    ``data``, as the file or the index's event rows hold them) and the labels it has: the outcome its
    ``outcome_evidence`` says (``success`` or ``failure``) when none is decided, and the ``teleop:<device>`` label its
    ``teleop_load`` names when missing. Episodes with nothing to add are left out."""
    evs = list(evs)
    ends = {e["episode_id"]: e["data"] for e in evs if e["type"] == "episode_end" and e["episode_id"]}
    adapter = next((e["data"].get("adapter") for e in evs if e["type"] == "teleop_load"), None)
    device = adapter[len("teleop_"):] if isinstance(adapter, str) and adapter.startswith("teleop_") else ""
    out: dict[str, list[tuple[str, str]]] = {}
    for ep in finished:
        mine = labels.get(ep, [])
        want: list[tuple[str, str]] = []
        evidence = (ends.get(ep) or {}).get("outcome_evidence")
        outcome = evidence.get("outcome") if isinstance(evidence, dict) else None
        if outcome in ("success", "failure") and not any(k == "outcome" for k, _ in mine):
            want.append(("outcome", outcome))
        if device and ("label", f"teleop:{device}") not in mine:
            want.append(("label", f"teleop:{device}"))
        if want:
            out[ep] = want
    return out


def index_pending(platform: Any, report: list[str] | None = None) -> list[str]:
    """Index every session file under ``sessions/`` that a run left unindexed or half indexed (interrupted while
    indexing). A file is done only when its session row (by ``raw_log_key``), as many episode rows as that row
    counts, and its meta session and episode records are all present; when only one side is, the missing side is
    completed. A file is indexed only if it says positively that it is whole (``recording_problem``); every file
    skipped, or refused while indexing, gets one line in ``report`` naming it and why, and never stops the files
    after it. Returns the session ids indexed.

    A file indexed here gets what its run would have given it after the seal: it is put in the blob store first
    (``store_session``), then indexed, then its outcomes and teleop label are rebuilt from the file
    (``restore_labels``). A put or a label that fails is a line in ``report``; it never stops the indexing. A sealed
    file with no ``recording_complete`` (one written before rplat wrote that marker) is skipped with a line that
    names ``rplat index rebuild``, which reads it."""
    from rplat.data.index import Index
    from rplat.schema import Episode, Session

    folder = platform.home / "sessions"
    if not folder.exists():
        return []
    idx = Index(platform.home / "index")
    sessions = idx.rows("session")
    by_key = {r["raw_log_key"]: (r["session_id"], r["num_episodes"]) for r in sessions}
    shas = {r["session_id"]: json.loads(r["record_json"]).get("raw_sha256") for r in sessions}
    eps: dict[str, list[str]] = {}
    ends: dict[str, list[str]] = {}
    for r in idx.rows("episode"):
        eps.setdefault(r["session_id"], []).append(r["episode_id"])
        if r["end_reason"] == "finished":
            ends.setdefault(r["session_id"], []).append(r["episode_id"])
    labels = labels_by_episode(idx.rows("label"))
    evs: dict[str, list[dict[str, Any]]] = {}  # the indexed events a label is restored from, by session
    for r in idx.rows("event"):
        if r["type"] in ("episode_end", "teleop_load"):
            evs.setdefault(r["session_id"], []).append(
                {"type": r["type"], "episode_id": r["episode_id"], "data": json.loads(r["record_json"]).get("data") or {}})
    have_ses = {s.id for s in platform.meta.find(Session)}
    have_eps = {e.id for e in platform.meta.find(Episode)}
    done = []
    for p in sorted(folder.glob("*.mcap")):
        sid, n = by_key.get(f"sessions/{p.name}", (None, None))
        mine = eps.get(sid, []) if sid is not None else []
        if p.name.endswith(".recovered.mcap"):
            continue
        if sid is not None and sid in have_ses and len(mine) == n and all(e in have_eps for e in mine):
            # done: the session row, its episode rows (as many as it says) and every meta record. A run cut short
            # between its indexing and its labels left some missing, as the indexed events show: restored from the
            # file, never over a decision. A session with nothing to restore is never read
            if labels_to_restore(evs.get(sid, []), ends.get(sid, []), labels):
                try:
                    lines = restore_labels(Index(platform.home / "index"), p, SimpleNamespace(episodes=idx.episodes(sid)),
                                           shas[sid])
                except Exception as e:  # noqa: BLE001 - named, never stops the files after it
                    lines = [f"outcomes and labels not restored: {type(e).__name__}: {e}"]
                if report is not None:
                    report += [f"labels of sessions/{p.name}: {line}" for line in lines]
            continue
        why = recording_problem(p)
        if why is None:
            stored = store_session(platform, p)  # first: a file this indexes is never left out of the blob store
            try:
                built = index_session(platform, p)
            except Exception as e:  # noqa: BLE001 - one bad file never stops the good ones after it
                why = "refused while indexing: " + " ".join(f"{type(e).__name__}: {e}".split())
            else:
                done.append(built.session.id)
                blob_why = not_stored(stored, built)
                lines = [] if blob_why is None else [f"not in the blob store: {blob_why}"]
                try:
                    lines += restore_labels(Index(platform.home / "index"), p, built, built.session.raw_sha256)
                except Exception as e:  # noqa: BLE001 - the session is indexed; its labels are named as missing
                    lines.append(f"outcomes and labels not restored: {type(e).__name__}: {e}")
                if report is not None:
                    report += [f"indexed sessions/{p.name}, but {line}" for line in lines]
                continue
        elif why.startswith(f"no {WHOLE} event"):
            why += ("; a file written before rplat wrote that marker is read by `rplat index rebuild`, catch-up "
                    "never indexes it")
        if report is not None:
            report.append(f"not indexed: sessions/{p.name}: {why}")
    return done


def fully_indexed(platform: Any, path: Any) -> bool:
    """True when the session file at ``path`` is indexed whole: its session row (by ``raw_log_key``), as many
    episode rows as that row says, and every meta record. False when anything is missing or cannot be read."""
    from rplat.data.index import Index
    from rplat.schema import Episode, Session

    try:
        idx = Index(platform.home / "index")
        key = f"sessions/{Path(path).name}"
        row = next((r for r in idx.rows("session") if r["raw_log_key"] == key), None)
        if row is None or platform.meta.try_get(Session, row["session_id"]) is None:
            return False
        mine = [r["episode_id"] for r in idx.rows("episode") if r["session_id"] == row["session_id"]]
        return len(mine) == row["num_episodes"] and all(platform.meta.try_get(Episode, e) is not None for e in mine)
    except Exception:  # noqa: BLE001 - fail closed: not known to be indexed
        return False


def finish_run(platform: Any, out: Any, ended: Ended, interrupt: BaseException | None,
               after_index: Callable[[Any], None], *, index_wait_s: float | None = None) -> None:
    """The end of a recorded run once ``end_session`` returned, the same on every path (Ctrl-C included): say what
    happened and what state the file is in (``file_state_of``), and for a sealed, whole file put it in the blob store
    (``store_session``), index it, then ``after_index(built)`` (outcomes, labels, the coverage map). The put comes
    first, so a file indexed by its run is in the blob store or names why not (``out.blob_problem``); a Ctrl-C during
    the put leaves it sealed and not yet indexed, and the next catch-up puts and indexes it. Whatever interrupted the
    run, or any step here, is raised once all of it is done (``raise_interrupt``); an exception here is raised as
    itself when nothing interrupted the run. ``index_wait_s``: the most the indexing waits for the index lock
    (``IndexBusy`` past it: the file stays sealed, not indexed, for the next catch-up, and ``stopped`` says why);
    None: as long as it takes."""
    from rplat.data.index import IndexBusy

    try:
        interrupt = interrupt or ended.interrupt
        closed = ended.closed
        if ended.problems:
            out.stopped = out.stopped or "; ".join(ended.problems)
        if closed is not None and (closed.record_failure is not None or closed.abandoned):
            out.stopped = out.stopped or f"recording failed: {closed.record_failure}; abandoned calls {closed.abandoned}"
        if ended.interrupt is not None and out.stopped is None:  # after the episodes: what was done is kept
            out.stopped = (f"interrupted while ending the run ({type(ended.interrupt).__name__}): the session was "
                           "ended first, it is as its file state says")
        out.file_state = file_state_of(ended)
        if ended.indexable:
            stored = store_session(platform, out.path)
            if stored[1] is None:
                out.blob_key = f"sessions/{Path(out.path).name}"  # stored: said even if the indexing is cut short
            else:
                out.blob_problem = stored[1]
            # the deadline only when one is set: the call is otherwise exactly as before
            built = (index_session(platform, out.path) if index_wait_s is None else
                     index_session(platform, out.path, lock_timeout_s=index_wait_s))
            out.file_state = FILE_INDEXED
            out.blob_problem = not_stored(stored, built)
            out.blob_key = f"sessions/{Path(out.path).name}" if out.blob_problem is None else None
            with stop_signals.held():  # indexed: its labels land with it, a Ctrl-C waits
                after_index(built)
    except BaseException as e:
        if isinstance(e, Exception) and interrupt is None:
            raise
        if isinstance(e, IndexBusy):  # a stopped run did not wait for the lock: said, never silent
            out.stopped = f"{out.stopped + '; ' if out.stopped else ''}{e}"
        if ended.indexable and out.file_state != FILE_INDEXED and fully_indexed(platform, out.path):
            out.file_state = FILE_INDEXED  # cut short after the index committed: it is indexed, the catch-up labels it
        if not isinstance(e, Exception) and out.stopped is None:
            out.stopped = (f"interrupted while storing, indexing or labelling the session ({type(e).__name__}): it "
                           "is as its file state says; the next collect or run restores the outcomes and teleop labels it lacks "
                           "from the file (tags given with --label are not in the file)")
        interrupt = interrupt or e
    if interrupt is not None:
        raise_interrupt(interrupt, out)


@dataclass
class SessionResult:
    session_id: str
    path: str
    station_id: str
    snapshot_id: str
    snapshot_digest: str
    checkpoint_id: str
    rate_hz: float
    episodes: list[EpisodeResult] = field(default_factory=list)
    jitter: dict[str, Any] = field(default_factory=dict)
    stopped: str | None = None  # why the run ended early
    enrolled: bool = False  # the station was enrolled on first use
    file_state: str = FILE_NOT_ENDED  # what the session file is now (``FILE_STATES``)
    caught_up: list[str] = field(default_factory=list)  # sealed sessions an earlier run left unindexed, indexed now
    catch_up_skipped: list[str] = field(default_factory=list)  # one line per file catch-up did not index, and why
    selected_by: str = "explicit"  # "explicit" (a policy or checkpoint was given) or "promotion" (the station default)
    promotion_id: str | None = None  # the promotion row that chose the checkpoint, when selected_by is "promotion"
    blob_key: str | None = None  # the blob store key the session is stored under, as indexed (``store_session``)
    blob_problem: str | None = None  # why an indexed session is not in the blob store as indexed

    def to_dict(self) -> dict[str, Any]:
        return {"session_id": self.session_id, "path": self.path, "station_id": self.station_id,
                "snapshot_id": self.snapshot_id, "snapshot_digest": self.snapshot_digest,
                "checkpoint_id": self.checkpoint_id, "selected_by": self.selected_by,
                "promotion_id": self.promotion_id, "rate_hz": self.rate_hz, "stopped": self.stopped,
                "enrolled": self.enrolled, "jitter": self.jitter, "file_state": self.file_state,
                "blob_key": self.blob_key, "blob_problem": self.blob_problem,
                "caught_up": self.caught_up, "catch_up_skipped": self.catch_up_skipped,
                "episodes": [{"episode_id": e.episode_id, "index": e.index, "end_reason": e.end_reason,
                              "outcome": e.outcome, "ticks": e.ticks, "home_ticks": e.home_ticks, "flags": e.flags,
                              "skipped": e.skipped, "lateness_ms": e.lateness_ms} for e in self.episodes]}


TASK_KEY = "ball_into_tray"


def ensure_task(meta: Any, workspace_id: str, lock: Any = None) -> Any:
    """The task, made on first use. Where two runs can come at once, pass the index lock (``Index.locked()``): the
    find and the put run under it, so the second run reuses the first's task."""
    from rplat.schema import Task

    with lock if lock is not None else contextlib.nullcontext():
        found = [t for t in meta.find(Task, key=TASK_KEY) if t.workspace_id == workspace_id]
        if found:
            return max(found, key=lambda t: t.version)
        return meta.put(Task(workspace_id=workspace_id, key=TASK_KEY, name="ball into tray",
                             instruction="put the ball in the tray", success_criteria="ball rests in the tray"))


def scripted_policy(role: str, rate_hz: float, horizon: int = 10, robot: Any = None) -> Any:
    """The scripted ball into tray baseline, one row per control period: the arm's own scripted path and speed
    (``SCRIPTED_PATH``, ``SCRIPTED_PATH_SPEED`` and ``JOINTS`` on its class), sim6's (A04's) when no arm is given."""
    from rplat import slots
    from rplat.adapters.robot.sim6 import Sim6Arm

    cls = Sim6Arm if robot is None else type(robot)
    path, speed, joints = (getattr(cls, k, None) for k in ("SCRIPTED_PATH", "SCRIPTED_PATH_SPEED", "JOINTS"))
    if path is None or speed is None or joints is None:
        raise LoadRefused(f"robot {getattr(cls, 'ADAPTER_NAME', cls.__name__)!r} states no scripted path: the "
                          "scripted baseline has nothing to run")
    p = slots.create("policy", "scripted", arm=role, joints=joints, waypoints=path, speed=speed,
                     horizon=horizon, dt=1.0 / rate_hz)
    p.load(None)
    return p


def checkpoint_for(policy: Any, adapter: str, steps_per_call: int, *, task_id: str, workspace_id: str) -> Any:
    """The checkpoint a configured policy without trained weights runs as: its execution settings, with its
    configuration in ``extra`` (the scripted waypoints, speed and tolerance)."""
    from rplat.schema import Checkpoint, ExecutionSettings

    spec = policy.action_spec()
    extra = {}
    if adapter == "scripted":
        extra = {"waypoints": [list(w) for w in policy.waypoints], "speed": policy.speed, "tol": policy.tol}
    ex = ExecutionSettings(action_spec=spec, action_spec_sha256=spec.sha256(),
                           observation_spec=policy.observation_spec(), horizon=getattr(policy, "horizon", 10),
                           steps_per_call=steps_per_call, dt=getattr(policy, "dt", 1 / 30), norm_stats_id=None,
                           key_map={}, extra=extra)
    return Checkpoint(workspace_id=workspace_id, task_id=task_id, policy_adapter=adapter, execution=ex)


def ensure_checkpoint(meta: Any, task: Any, policy: Any, adapter: str, steps_per_call: int, lock: Any = None) -> Any:
    """The stored checkpoint for this configuration: the same configuration reuses it, any change is a new one. The
    find and the put run under ``lock`` (the index lock) where two runs can come at once."""
    from rplat.schema import Checkpoint

    want = checkpoint_for(policy, adapter, steps_per_call, task_id=task.id, workspace_id=task.workspace_id)
    with lock if lock is not None else contextlib.nullcontext():
        for ck in meta.find(Checkpoint, task_id=task.id):
            if ck.policy_adapter == adapter and ck.execution == want.execution:
                return ck
        return meta.put(want)


def host_policy(wiring: Any, policy: Any, checkpoint: Any, *, rate_hz: float, allow_fakes: bool) -> Any:
    """Where the station's policy runs, from its config (``wiring.policy``, B01): ``None`` in this process, else the
    named policy adapter's ``host`` (a server for ``policy`` and a client for it, checked against ``checkpoint``).
    A config that names something that cannot host, or a fake without ``allow_fakes``, is refused by name; nothing
    falls back to running in process."""
    from rplat.station.discovery import check_policy_runtime, require_allowed

    cfg = check_policy_runtime(dict(getattr(wiring, "policy", None) or {}), "station config policy")
    if not cfg:
        return None
    cls = require_allowed("policy", cfg["adapter"], allow_fakes)
    return cls.host(policy, checkpoint=checkpoint, config={k: v for k, v in cfg.items() if k != "adapter"},
                    rate_hz=rate_hz, allow_fakes=allow_fakes)


def stop_problems(station_ids: Any) -> list[str]:
    """Why a run may not start on its own station now, or [] when it may: a stop latch of one of ``station_ids``
    (the station's record ids in this process) is set, and only a person clears it. It reads the station's own
    latch (``rplat.safety.station_latch``) and nothing else: no latch, of this station or any other, is cleared or
    forgotten, and spent start tokens are not touched (CHI-1178). Ids that are not a list of non-blank strings are
    refused by name."""
    from rplat.safety import station_latch

    if isinstance(station_ids, (str, bytes)) or not isinstance(station_ids, (list, tuple)):
        return [f"the run's station ids must be a list of ids, got {type(station_ids).__name__}"]
    out = []
    for sid in station_ids:
        if not isinstance(sid, str) or not sid.strip():
            out.append(f"the run's station id {sid!r} is not an id: its stop latch cannot be checked")
            continue
        latch = station_latch(sid)
        if latch.is_set:
            out.append(f"station {sid}: the stop latch is set ({latch.reason}); a person clears it before anything "
                       "runs there")
    return out


def own_store(meta: Any, station_id: str) -> None:
    """Name ``meta``'s database as the store of this station's spent start tokens (System 0 checks it on a real
    device)."""
    from rplat.safety import SPENT

    make = getattr(meta, "spent_tokens", None)
    if make is not None:
        SPENT.own_store(station_id, make())


def run_sim_session(platform: Any, wiring: Any, *, episodes: int, workspace_id: str, policy_name: str | None = None,
                    seed: int = 0, episode_s: float = 12.0, steps_per_call: int | None = None,
                    horizon: int | None = None, auto_home: bool = True, sim_time: bool = False, threaded: bool = True,
                    sim_latency_s: float | Callable[[int], float] = 0.0, allow_fakes: bool = False,
                    on_episode: Callable[[EpisodeResult], None] | None = None,
                    checkpoint_id: str | None = None, station_dir: Any = None, line_cycle: Any = None,
                    index_wait_s: float | None = None) -> SessionResult:
    """Check the station, then run ``episodes`` episodes of a policy on a simulated station into one session file,
    index it and store its records. A station never enrolled is enrolled first (nominal wiring), which only a
    simulated station allows. ``station_dir``: the folder of its calibration file and sim device (default
    ``rplat.station.folder.station_folder``, keyed by workspace and station id; a fleet station's is
    ``rplat.fleet.template.station_dir``).

    What runs: ``checkpoint_id`` if given; else the scripted baseline if ``policy_name`` is ``"scripted"``; else
    (no policy given at all) the station's promoted checkpoint (``rplat.improve.promote.start_selection``), refused
    by name (``LoadRefused``) when the station has none it can run, never a fallback. A trained checkpoint, given or
    promoted, is opened and verified for this station and host (``rplat.improve.checkpoint.open_for_station``:
    artifact, norm stats, execution settings, latency), and runs with its own steps per call and horizon: a
    ``steps_per_call`` or ``horizon`` given that differs is refused, never overridden. ``policy_name``, if given
    with a checkpoint, must be its adapter. The result names the checkpoint, ``selected_by`` ("explicit" or
    "promotion") and the promotion row, and a ``policy_selected`` event records the same before anything moves.
    The scripted baseline runs 5 steps per call of 10-row chunks unless told otherwise.

    ``line_cycle`` (C03, ``rplat.fleet.line.LineCycle``): a station that waits for the line. Its ``line`` is given to
    System 0 (the only writer of line outputs); ``bind(s0, task_id)`` runs once System 0 and the task are known;
    ``wait(index)`` runs before each episode and returns False to end the session there (no cycle start, a blocked
    changeover); ``arming()`` is entered around each episode's ``System0.start`` (the changeover gate again, under
    the index lock: what it raises refuses the episode, nothing armed); ``armed()`` and ``finished()`` run inside
    each episode while System 0 is armed.

    ``index_wait_s``: after a stop signal (or any interrupt), index the session waiting at most this long for the
    index lock, so a stopped run ends even while another process holds it; past it the file stays sealed, not
    indexed (``FILE_NOT_INDEXED``: the next run's catch-up indexes it) and ``stopped`` says why. None: wait as long
    as it takes, as before."""
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import System0
    from rplat.safety.system0 import grant_sim_slack
    from rplat.schema import Event, InitialCondition, new_id
    from rplat.station import calibration as cal
    from rplat.station import health
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.folder import station_folder
    from rplat.station.limits import limits_from_profile

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a whole number >= 1")
    if checkpoint_id is None and policy_name not in (None, "scripted"):
        raise LoadRefused(f"policy {policy_name!r}: only the scripted baseline runs without a trained checkpoint "
                          "(trained checkpoints, A10, run by checkpoint id)")
    require_allowed("robot", wiring.robot, allow_fakes)
    meta, blob = platform.meta, platform.blob
    selected_by, promotion_id = "explicit", None
    if checkpoint_id is None and policy_name is None:  # no policy given: the station's promoted checkpoint runs
        from rplat.improve.promote import PromotionRefused, start_selection

        try:
            checkpoint_id, promotion_id = start_selection(meta, workspace_id, wiring.station)
        except PromotionRefused as e:
            raise LoadRefused(f"no policy given, so station {wiring.station} would run its promoted checkpoint, and "
                              f"it has none that can run: {e} (give --policy scripted or --checkpoint <id> to run "
                              "something else)") from None
        selected_by = "promotion"
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())
    own_store(meta, station.id)
    folder = station_folder(platform, workspace_id, station.id) if station_dir is None else Path(station_dir)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device = cal.SimCalibrationDevice(folder / "device")
    enrolled = snap.enroll_on_first_use(meta, blob, station, wiring, files, device, allow_fakes,
                                        Index(platform.home / "index").locked())
    expected = snap.current_snapshot(meta, station)
    with SimStation(wiring, allow_fakes) as live:
        eq = live.robot.equipment()
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise StationBlocked(report)
    opened = None
    if checkpoint_id is not None:
        from rplat.improve.checkpoint import CheckpointRefused, open_for_station

        try:
            opened = open_for_station(meta, blob, checkpoint_id, equipment=eq, snapshot=expected,
                                      workspace_id=workspace_id)
        except CheckpointRefused as e:
            if selected_by != "promotion":
                raise
            raise CheckpointRefused([f"station {wiring.station}'s promoted checkpoint {checkpoint_id} (promotion "
                                     f"{promotion_id}) does not pass its start verification, and nothing else runs "
                                     f"in its place: {r}" for r in e.reasons]) from None
        if policy_name not in (None, opened.checkpoint.policy_adapter):
            raise LoadRefused(f"checkpoint {checkpoint_id} is a {opened.checkpoint.policy_adapter} policy, not "
                              f"{policy_name}")
        ex = opened.checkpoint.execution
        asked = [f"{n}: the checkpoint's is {have}, {want} was asked" for n, want, have in
                 (("steps per call", steps_per_call, ex.steps_per_call), ("horizon", horizon, ex.horizon))
                 if want is not None and want != have]
        if asked:
            raise LoadRefused(f"checkpoint {checkpoint_id} runs with its own execution settings: {'; '.join(asked)}")
        steps_per_call = ex.steps_per_call
        from rplat.schema import Task

        try:
            ck_task = meta.get(Task, opened.checkpoint.task_id)
        except KeyError:
            raise LoadRefused(f"checkpoint {checkpoint_id} is for task {opened.checkpoint.task_id}, which is not in "
                              "the store") from None

    skipped: list[str] = []
    caught_up = index_pending(platform, skipped)  # sealed sessions an interrupted run left unindexed
    clock: RealClock | SimClock = SimClock() if sim_time else RealClock()
    rate = float(expected.control_hz)
    sim, writer, hosted, loop = None, None, None, None

    def close_hosted() -> None:
        if hosted is not None:
            hosted.close()

    try:  # whatever fails while building (Ctrl-C included) leaves no live sim, no policy server, no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds, camera_worker=clock.real).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        role = robot.equipment().arms[0].role
        if opened is not None:
            ck, policy, task = opened.checkpoint, opened.policy, ck_task
        else:
            steps_per_call = 5 if steps_per_call is None else steps_per_call
            task = ensure_task(meta, workspace_id, Index(platform.home / "index").locked())
            policy = scripted_policy(role, rate, 10 if horizon is None else horizon, robot=robot)
            ck = ensure_checkpoint(meta, task, policy, "scripted", steps_per_call,
                                   Index(platform.home / "index").locked())
        hosted = host_policy(wiring, policy, ck, rate_hz=rate, allow_fakes=allow_fakes)
        if hosted is not None:  # the station config puts its policy behind a server: the client runs it
            policy = hosted.policy
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="sim",
                            planner_adapter="none", started_at_ns=clock.mono_ns() + clock.offset_ns)
        writer = SessionWriter(path, smeta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
        out = SessionResult(session_id, str(path), station.id, expected.id, expected.digest, ck.id, rate,
                            enrolled=enrolled, caught_up=caught_up, catch_up_skipped=skipped,
                            selected_by=selected_by, promotion_id=promotion_id)
        holder: dict[str, ControlLoop] = {}
        kw: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     line=line_cycle.line if line_cycle is not None else None,
                     on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None, **kw)
        grant_sim_slack(s0, (sensors,))  # every other device on the station: the sim slack needs them all fake
        settings = LoopSettings(rate_hz=rate, steps_per_call=steps_per_call, episode_s=episode_s, auto_home=auto_home)
        loop = ControlLoop(robot=robot, system0=s0, policy=policy, writer=writer, profile=expected.safety_profile,
                           settings=settings, clock=clock, checkpoint=ck, sensors=sensors, instruction=task.instruction,
                           threaded=threaded, sim_latency_s=sim_latency_s, judge=run_judge(robot),
                           on_armed=line_cycle.armed if line_cycle is not None else None,
                           on_finished=line_cycle.finished if line_cycle is not None else None,
                           arm_guard=line_cycle.arming if line_cycle is not None else None)
        holder["loop"] = loop
        if line_cycle is not None:
            line_cycle.bind(s0, task.id)
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
    except BaseException:
        abandon_setup(writer, sim, [("closing the policy server failed", close_hosted)], loop=loop)
        raise
    interrupt: BaseException | None = None
    try:
        meta.put(Event(workspace_id=workspace_id, station_id=station.id, type="policy_selected", data={
            "session_id": session_id, "checkpoint_id": ck.id, "policy_adapter": ck.policy_adapter,
            "selected_by": selected_by, "promotion_id": promotion_id,
            "runs": dict(hosted.facts) if hosted is not None else {"adapter": "in_process"}}))  # before anything moves
        loop.setup()
        for i in range(episodes):
            if line_cycle is not None and not line_cycle.wait(i):
                break  # the line gave no cycle start, or the station may not run it: its reason is on line_cycle
            ic = InitialCondition(seed=seed + i, arm_start={role: start})
            res = loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version)
            out.episodes.append(res)
            if on_episode is not None:
                on_episode(res)
    except (Stopped, StartPoseBlocked, SafetyError, PolicyError, RecordingFailed) as e:
        out.stopped = f"{type(e).__name__}: {e}"
    except BaseException as e:  # Ctrl-C or anything unexpected: the session is still sealed and indexed first
        interrupt = e
        out.stopped = f"interrupted: {type(e).__name__}: {e}".rstrip(": ")
    finally:
        ended = end_session(loop, writer, path, [("closing the policy server failed", close_hosted),
                                                 ("closing the simulator failed", sim.close)], drop_if_nothing_ran=True)
    # stopped (a stop signal, any interrupt): wait at most ``index_wait_s`` for the index lock (``finish_run``)
    wait = index_wait_s if (interrupt or ended.interrupt) is not None else None

    def outcomes(built: Any) -> None:
        idx = Index(platform.home / "index", lock_timeout_s=wait)
        with idx.locked():  # one check and write: an outcome a catch-up already restored is never added twice
            decided = {r["episode_id"] for r in idx.rows("label") if r["key"] == "outcome"}
            for res in out.episodes:
                if res.episode_id and res.outcome != "unknown" and res.episode_id not in decided:
                    idx.set_outcome(res.episode_id, res.outcome)
        out.jitter = jitter(path)

    finish_run(platform, out, ended, interrupt, outcomes, index_wait_s=wait)
    return out


def run_judge(robot: Any) -> Callable[[], tuple[bool, Mapping[str, Any]]] | None:
    """``rplat run``'s outcome, read as A06 reads it (``robot.task_success()``) but at the episode's end, so it is
    recorded as ``outcome_evidence`` in ``episode_end`` and a catch-up can restore it after a cut. None for a robot
    with no success signal (no outcome, as before)."""
    if not robot.has("success_signal"):
        return None

    def judge() -> tuple[bool, Mapping[str, Any]]:
        ok = robot.task_success()
        if ok is None:  # the robot cannot know: unknown, no evidence recorded (the loop's way for a judge that raises)
            raise LookupError("the robot cannot tell success")
        return bool(ok), {}
    return judge


def with_notes(e: BaseException) -> str:
    """An error as a command prints it: its message, then each note added to it (``abandon_setup`` adds one per
    cleanup step that failed while abandoning the run), one per line."""
    lines = [f"{e}" or type(e).__name__]
    lines += [f"  {n}" for n in getattr(e, "__notes__", None) or ()]
    return "\n".join(lines)


def abandon_setup(writer: Any, sim: Any, release: Sequence[tuple[str, Callable[[], Any]]] = (), *,
                  loop: Any = None) -> None:
    """A run whose setup failed (Ctrl-C included): no episode ran, so the loop's policy worker is stopped (when the
    loop was built), the session file is removed, then every ``release`` step and the simulator close, each whatever
    the one before raised. Called while handling what ended the setup: each step that failed is added to that error
    as a note (``while abandoning the run: ...``), so the caller sees the setup error and every cleanup failure, never
    only the first. A Ctrl-C during the steps is raised once they are all done."""
    problems: list[str] = []
    caught: list[BaseException] = []
    cause = sys.exc_info()[1]

    def drop() -> None:
        if writer is not None:
            path = writer.path
            try:
                writer.abandon()
            finally:
                path.unlink(missing_ok=True)  # no episode was run: nothing to keep

    _steps([("stopping the loop failed", loop.close if loop is not None else (lambda: None)),
            ("removing the session file failed", drop), *release,
            ("closing the simulator failed", sim.close if sim is not None else (lambda: None))], problems, caught)
    first = next((e for e in caught if not isinstance(e, Exception)), None)
    for err in {id(e): e for e in (cause, first) if e is not None}.values():  # what the caller will see, once each
        for p in problems:
            err.add_note(f"while abandoning the run: {p}")
    if first is not None:
        raise first


def raise_interrupt(e: BaseException, out: Any) -> None:
    """Raise what interrupted a run once its session is sealed and indexed: Ctrl-C as ``SessionInterrupted``
    (carrying the result), anything else as itself with the session path and state added as a note."""
    if isinstance(e, KeyboardInterrupt) and not isinstance(e, SessionInterrupted):
        raise SessionInterrupted(out) from e
    e.add_note(f"session {out.path} is {out.file_state}")
    raise e
