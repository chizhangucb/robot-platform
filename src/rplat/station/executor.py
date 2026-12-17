"""The chunk executor: policy calls off the control loop, their rows onto it, every step with its provenance.

Three parts, all checked when the policy is loaded, so a mismatch refuses to start instead of failing mid-episode:

- ``ActionMap`` turns one chunk row into a command for every joint of the robot (ADR 0008). ``joint_position`` and
  ``gripper`` parts drive the joints of the same name; ``absolute`` is used as is, ``delta`` is added to the joint
  state the chunk consumed; ``joint_velocity`` is integrated from the last applied position over the control period.
  ``ee_pose`` needs inverse kinematics, which no arm here has, and refuses. Every joint must be driven by exactly one
  column: a joint no column drives fails closed (ADR 0010).
- ``ObservationSource`` builds each ``PolicyInput`` from what the station records: an arm's joint states (kind
  ``joint_state``, role = the arm) and camera images (kind ``image``, role = the camera), plus the task's instruction
  for ``language`` parts. Nothing else: a policy that asks for anything the station does not record (an object
  pose, sim ground truth) is refused, so no policy reads the answer from the simulator. Parts with ``history`` above
  1 read samples ``history_dt`` apart (default one control period), oldest first; early in an episode the oldest
  sample of this episode stands in for older ones, never a sample from the episode before.
- ``ChunkExecutor`` runs policy calls on a worker thread (``threaded``) or in the caller with a simulated latency
  (``inline``, for sim time), and picks the row for each control tick.

Which row runs. Row ``i`` of a chunk is for ``t_row0 + i * dt``: ``t_row0`` is the capture time of the newest
observation it consumed (ADR 0007), so a chunk that took a while to arrive starts at the row for now, not row 0. The
first call of an episode is made with the arm held at the start pose and its rows count from the first tick of the
episode (a ``first_chunk`` event records that time). "Now" is when the command goes out, not when the tick was
scheduled: a tick that wakes late runs the row for the time it woke, and a row is for now only until half a row
after its time (``Pick.deadline_ns``); the loop holds instead of sending a row past that. Every chunk's ``dt`` and
horizon must be the checkpoint's execution settings, so a wrong ``dt`` cannot stretch a chunk over more time. Each
chunk runs ``steps_per_call`` ticks, then the newest chunk that has arrived takes over. Flags:

- ``late``: the tick ran a row past ``steps_per_call`` of its chunk, because the next chunk had not arrived.
- ``stale``: the newest chunk has no row for now (its offset is past its horizon), or its row's time passed before
  the command went out. The row is not executed: the tick holds the last applied pose, and the frame names that
  chunk and offset. A chunk that arrives with every row in the past is stale on arrival: it is recorded (its
  ``chunk`` message and a ``chunk_stale`` event) and never runs.

Predicted futures (ADR 0011): a policy that declares ``predicted_futures`` may return predicted states and frames
with a chunk; the loop records them under the call's id. One that does not declare it and returns them is refused,
as is a frame for a camera the station does not have.

A policy that can end its own episode's motion (a plan of skills, C06) does so through ``ChunkExecutor.halt``
(``Halt``): from then on ``pick`` gives no row, no call starts, and the loop holds the command it last applied.

Policy state never crosses an episode: ``reset`` waits until no call is outstanding (tracked per call, so a finished
call cannot mark a newer one done), calls ``Policy.reset``, drops every chunk, and bumps a generation number so a
reply from the episode before is thrown away.
"""
from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rplat.schema import ActionChunk, new_id
from rplat.slots import PolicyInput, check_input

log = logging.getLogger(__name__)


class PolicyError(RuntimeError):
    """A policy call failed, returned a chunk that does not fit its action spec, or did not finish in time."""


class LoadRefused(ValueError):
    """The policy does not fit this station: its action spec, observation spec or execution settings."""


class Halt:
    """Where a policy's decision to stop the episode's motion meets the loop's writes (C06: a plan of skills).

    ``lock`` is held by the loop from its last look at ``reason`` through System 0's write of a policy row, and by a
    policy that can halt from the start of any work that may decide to stop (a skill's step) through setting
    ``reason``. So no row is ever being written while such a decision is being made, and once ``reason`` is set no
    row is written again this episode: every tick holds the command System 0 last applied, read by the loop itself.
    A policy that never halts leaves the lock free: the loop takes it uncontended and nothing else changes.
    Cleared by ``ChunkExecutor.reset``."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reason: str | None = None

    def set(self, reason: str) -> None:
        """Halt. The caller holds ``lock`` (so the decision and the halt are one step for the loop)."""
        if self.reason is None:
            self.reason = reason


# ---------------------------------------------------------------- actions


@dataclass(frozen=True)
class _Col:
    col: int  # column in the chunk
    joint: int  # index in the robot's joint_order
    space: str
    reference: str


class ActionMap:
    """Chunk rows to full joint targets for one robot (ADR 0008)."""

    def __init__(self, spec: Any, eq: Any):
        order = list(eq.joint_order)
        arms = {a.role: a for a in eq.arms}
        cols: list[_Col] = []
        problems: list[str] = []
        names = spec.names
        for part in spec.parts:
            if part.arm not in arms:
                problems.append(f"action part drives arm {part.arm!r}, the station has {sorted(arms)}")
                continue
            if part.space == "ee_pose":
                problems.append(f"{part.arm}: ee_pose needs inverse kinematics, which this arm does not have")
                continue
            if part.space == "joint_velocity" and "joint_position" not in arms[part.arm].command_spaces \
                    and "joint_velocity" not in arms[part.arm].command_spaces:
                problems.append(f"{part.arm}: takes neither joint position nor velocity commands")
                continue
            for c in part.components:
                name = f"{part.arm}/{c}"
                if name not in order:
                    problems.append(f"action component {name} is not a joint of the station")
                    continue
                cols.append(_Col(names.index(name), order.index(name), part.space, part.reference))
        driven = [c.joint for c in cols]
        undriven = [order[i] for i in range(len(order)) if i not in driven]
        if undriven:
            problems.append(f"no action column drives {undriven}: a joint nothing drives fails closed")
        if problems:
            raise LoadRefused("; ".join(problems))
        self.names = tuple(names)
        self.dof = len(order)
        self._cols = tuple(cols)

    def target(self, row: Sequence[float], *, anchor: np.ndarray, prev: np.ndarray, period_s: float) -> np.ndarray:
        """The command for every joint. ``anchor``: the joint state the chunk consumed; ``prev``: the last applied
        command; both in joint_order."""
        out = np.array(prev, dtype=float)
        for c in self._cols:
            v = float(row[c.col])
            if c.space == "joint_velocity":
                out[c.joint] = prev[c.joint] + v * period_s
            elif c.reference == "delta":
                out[c.joint] = anchor[c.joint] + v
            else:
                out[c.joint] = v
        return out


# ---------------------------------------------------------------- observations


@dataclass(frozen=True)
class Sample:
    """One recorded sample the policy may read: its value and the message that holds it in the session file."""

    value: Any
    ref: tuple[str, int, int]  # topic, log_time, sequence


class ObservationSource:
    """Builds ``PolicyInput`` from recorded samples, by the policy's observation spec."""

    def __init__(self, spec: Sequence[Any], eq: Any, cameras: Mapping[str, tuple[int, ...]], period_s: float,
                 instruction: str = ""):
        arms = {a.role: a for a in eq.arms}
        self.spec = tuple(spec)
        self.instruction = instruction
        self._parts: list[tuple[Any, str, int, int]] = []  # part, source role, history, spacing in ticks
        problems = []
        for p in self.spec:
            if p.kind == "language":
                continue
            if p.kind == "joint_state" and p.role in arms:
                want = (len(arms[p.role].joints),)
            elif p.kind == "image" and p.role in cameras:
                want = tuple(cameras[p.role])
            else:
                problems.append(f"observation {p.key!r} (kind {p.kind}, role {p.role}) is not recorded at this "
                                f"station: it gives joint states of {sorted(arms)} and images of {sorted(cameras)}")
                continue
            if tuple(p.shape) != want:
                problems.append(f"observation {p.key!r} has shape {tuple(p.shape)}, the station gives {want}")
                continue
            spacing = 1 if p.history_dt is None else max(1, round(p.history_dt / period_s))
            self._parts.append((p, p.role, p.history, spacing))
        if problems:
            raise LoadRefused("; ".join(problems))
        self._buf: dict[str, deque[Sample]] = {}
        self.reset()

    def reset(self) -> None:
        """Forget every sample: a new episode reads nothing from the one before."""
        self._buf = {p.key: deque(maxlen=(h - 1) * s + 1) for p, _, h, s in self._parts}

    def push(self, joints: Mapping[str, Sample], images: Mapping[str, Sample]) -> None:
        """One tick's samples: arm role -> joint sample, camera role -> image sample."""
        for p, role, _, _ in self._parts:
            got = (joints if p.kind == "joint_state" else images).get(role)
            if got is not None:
                self._buf[p.key].append(got)

    def build(self, time_ns: int) -> tuple[PolicyInput, tuple[tuple[str, int, int], ...]]:
        """The input for one call and every message it consumed. Raises if a part has no sample yet."""
        obs: dict[str, Any] = {}
        used: dict[tuple[str, int, int], None] = {}
        for p, _, h, s in self._parts:
            buf = self._buf[p.key]
            if not buf:
                raise PolicyError(f"no sample of {p.key!r} recorded yet")
            if h == 1:
                picks = [buf[-1]]
            else:
                picks = [buf[max(0, len(buf) - 1 - s * (h - 1 - i))] for i in range(h)]
            for x in picks:
                used[x.ref] = None
            obs[p.key] = np.asarray(picks[0].value) if h == 1 else np.stack([np.asarray(x.value) for x in picks])
        # the instruction only for a policy that declares it reads language (ADR 0011)
        said = self.instruction if any(p.kind == "language" for p in self.spec) else ""
        inp = PolicyInput(observations=obs, instruction=said, time_ns=time_ns)
        check_input(self.spec, inp)
        return inp, tuple(used)


# ---------------------------------------------------------------- calls


@dataclass
class Call:
    """One policy call: what was asked and what came back."""

    call_id: str
    generation: int
    index: int  # calls since the episode started
    request_ns: int
    obs_ns: int  # capture time of the newest observation consumed
    t_row0_ns: int  # the time row 0 is for
    anchor: np.ndarray  # joint state the chunk consumed, for delta parts
    consumed: tuple[tuple[str, int, int], ...]
    response_ns: int = 0
    chunk: ActionChunk | None = None
    error: str | None = None
    stale_reported: bool = False
    recorded: bool = False  # handed over to be recorded (``arrived``): once, never again
    abandoned: bool = False  # given up on at close or reset: a reply that comes back later is dropped and logged


@dataclass(frozen=True)
class Pick:
    """What one tick runs. ``target`` None: hold the last applied pose (stale, or no chunk). ``deadline_ns``: the
    row is for now only until then (half a row after its time); a command issued later must not run it."""

    target: np.ndarray | None
    call_id: str | None
    offset: int | None
    flags: tuple[str, ...] = ()
    stale_call: Call | None = field(default=None, compare=False)  # a chunk found stale for the first time
    deadline_ns: int | None = None


class ChunkExecutor:
    """Runs policy calls and picks each tick's row. One episode at a time; ``reset`` between episodes."""

    def __init__(self, policy: Any, actions: ActionMap, *, steps_per_call: int, period_s: float,
                 clock_ns: Callable[[], int], dt: float | None = None, horizon: int | None = None,
                 threaded: bool = True, sim_latency_s: float | Callable[[int], float] = 0.0,
                 reset_timeout_s: float = 10.0, futures: bool = False, frame_roles: Sequence[str] = ()):
        if isinstance(steps_per_call, bool) or not isinstance(steps_per_call, int) or steps_per_call < 1:
            raise LoadRefused("steps_per_call must be a whole number >= 1")
        self.policy, self.actions = policy, actions
        self.steps_per_call = steps_per_call
        self.dt = dt  # the checkpoint's execution dt: every chunk must say the same
        self.horizon = horizon
        self.futures = futures  # the policy declares predicted_futures
        self.frame_roles = frozenset(frame_roles)  # camera roles a predicted frame may name
        self.period_s = float(period_s)
        self._clock = clock_ns
        self._threaded = threaded
        self._sim_latency = sim_latency_s
        self._reset_timeout = reset_timeout_s
        self._lock = threading.Lock()
        self._done = threading.Condition(self._lock)  # notified whenever a call finishes
        self._gen = 0
        self._calls: list[Call] = []  # this episode's calls in request order
        self._dropped: list[Call] = []  # replies a reset forgot before they were recorded: ``arrived`` still gives them
        self._current: Call | None = None  # the chunk running now
        self._ticks_on_current = 0
        self._in_flight: Call | None = None  # the one call outstanding: idle means this is None, nothing else
        self._problems: list[dict[str, Any]] = []  # bookkeeping failures for the loop to record as events
        self._abandoned: list[Call] = []  # calls given up on, for the loop to record before the file seals
        self._closed = False
        #: a policy's halt (``Halt``): once set, ``pick`` gives no row and no call is started again this episode
        self.halt = Halt()
        self._jobs: queue.Queue = queue.Queue(maxsize=1)
        self._worker: threading.Thread | None = None
        if threaded:
            self._worker = threading.Thread(target=self._work, name="policy-calls", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------ calls

    def _problem(self, what: str, call: Call, e: BaseException) -> None:
        with self._lock:
            self._problems.append({"what": what, "policy_call_id": call.call_id, "error": f"{type(e).__name__}: {e}"})

    def problems(self) -> list[dict[str, Any]]:
        """Bookkeeping failures not yet recorded (latency, clock, worker). They stay listed until
        ``problems_recorded``, so one is only dropped once its event is written."""
        with self._lock:
            return list(self._problems)

    def problems_recorded(self, n: int) -> None:
        with self._lock:
            del self._problems[:n]

    def _run(self, call: Call, inp: PolicyInput) -> None:
        """One call, start to finish. Whatever fails (the policy, the latency source, the clock, anything else),
        the reply is saved and handed over and ``_in_flight`` is cleared: the finally always runs."""
        chunk = None
        try:
            try:
                chunk = self.policy.infer(inp)
                self._check(chunk)
            except Exception as e:  # noqa: BLE001 (a failing policy is reported to the loop, which holds)
                call.error = f"{type(e).__name__}: {e}"
                chunk = None
            lat_ns = 0
            try:
                lat = self._sim_latency(call.index) if callable(self._sim_latency) else self._sim_latency
                lat_ns = round(float(lat) * 1e9)
            except Exception as e:  # noqa: BLE001
                self._problem("latency", call, e)
            try:
                now = self._clock()
            except Exception as e:  # noqa: BLE001
                self._problem("clock", call, e)
                now = call.request_ns
            call.response_ns = max(now, call.request_ns + lat_ns)
            call.chunk = chunk
        except BaseException as e:
            if call.error is None and call.chunk is None:
                call.error = f"{type(e).__name__}: {e}"
            self._problem("worker", call, e)
            raise
        finally:
            with self._done:
                if call.abandoned:
                    log.warning("policy call %s came back after it was abandoned: its reply is dropped",
                                call.call_id)
                elif call.generation == self._gen:
                    self._calls.append(call)
                if self._in_flight is call:
                    self._in_flight = None
                self._done.notify_all()

    def _check(self, chunk: Any) -> None:
        if not isinstance(chunk, ActionChunk):
            raise PolicyError(f"policy returned {type(chunk).__name__}, not an ActionChunk")
        if tuple(chunk.names) != self.actions.names:
            raise PolicyError(f"chunk columns {list(chunk.names)} differ from the action spec {list(self.actions.names)}")
        if not all(math.isfinite(x) for x in chunk.data):
            raise PolicyError("chunk holds NaN or infinity")
        if self.dt is not None and not math.isclose(chunk.dt, self.dt, rel_tol=1e-9, abs_tol=1e-12):
            raise PolicyError(f"chunk dt {chunk.dt} differs from the checkpoint's execution dt {self.dt}")
        if self.horizon is not None and chunk.horizon != self.horizon:
            raise PolicyError(f"chunk horizon {chunk.horizon} differs from the checkpoint's {self.horizon}")
        has_futures = chunk.predicted_states is not None or bool(chunk.predicted_frames)
        if has_futures and not self.futures:
            raise PolicyError("chunk carries predicted futures but the policy does not declare predicted_futures")
        bad = sorted({f.role for f in chunk.predicted_frames} - self.frame_roles)
        if bad:
            raise PolicyError(f"predicted frames for cameras {bad} the station does not have")
        if chunk.horizon < self.steps_per_call + 1:
            raise PolicyError(f"chunk horizon {chunk.horizon} is too short to run {self.steps_per_call} steps per "
                              f"call while the next call runs (needs at least {self.steps_per_call + 1})")

    def _work(self) -> None:
        from rplat import stop_signals

        stop_signals.off_this_thread()  # a stop signal goes to the stop thread, never to a policy call
        while True:
            job = self._jobs.get()
            if job is None:
                return
            try:
                self._run(*job)
            except BaseException:  # noqa: BLE001 (recorded as a problem in _run; the worker keeps serving)
                pass

    def check(self) -> None:
        """Raise ``PolicyError`` if the policy worker has stopped while the executor is open (the loop checks this
        every tick and holds)."""
        if self._threaded and not self._closed and (self._worker is None or not self._worker.is_alive()):
            raise PolicyError("the policy worker stopped")

    def request(self, inp: PolicyInput, *, obs_ns: int, anchor: np.ndarray,
                consumed: tuple[tuple[str, int, int], ...], t_row0_ns: int | None = None) -> Call:
        """Start one call. Only one runs at a time: a request while one is in flight raises."""
        with self._lock:
            if self._in_flight is not None:
                raise PolicyError("a policy call is already running")
            call = Call(new_id("pc"), self._gen, len(self._calls), self._clock(), obs_ns,
                        obs_ns if t_row0_ns is None else t_row0_ns, np.array(anchor, dtype=float), consumed)
            self._in_flight = call
        if self._threaded:
            self._jobs.put((call, inp))
        else:
            self._run(call, inp)
        return call

    @property
    def in_flight(self) -> bool:
        return self._in_flight is not None

    def arrived(self) -> list[Call]:
        """Calls back since the last time this was asked, to record: this episode's, and any a reset forgot. Each is
        handed over once (no retry: a failed write ends the recording, it is never written twice)."""
        with self._lock:
            out = self._dropped + [c for c in self._calls if not c.recorded]
            self._dropped = []
            for c in out:
                c.recorded = True
            return out

    def abandoned(self) -> list[Call]:
        """Calls given up on (close or reset timed out) whose ``call_abandoned`` event is not written yet. They stay
        listed until ``abandoned_recorded``."""
        with self._lock:
            return list(self._abandoned)

    def abandoned_recorded(self, calls: Sequence[Call]) -> None:
        with self._lock:
            self._abandoned = [c for c in self._abandoned if c not in calls]

    def _abandon(self) -> Call | None:
        """Give up on the call in flight, if any. Caller holds the lock."""
        c = self._in_flight
        if c is not None and not c.abandoned:
            c.abandoned = True
            self._abandoned.append(c)
        return c

    def wait(self, timeout_s: float) -> bool:
        """Wait until no call is outstanding. False on timeout."""
        with self._done:
            return self._done.wait_for(lambda: self._in_flight is None, timeout_s)

    def has_chunk(self, now_ns: int) -> bool:
        """A chunk is back by ``now_ns``. Raises ``PolicyError`` if the newest call back failed."""
        with self._lock:
            ready = [c for c in self._calls if c.response_ns <= now_ns]
        if ready and ready[-1].error is not None:
            raise PolicyError(f"policy call {ready[-1].call_id} failed: {ready[-1].error}")
        return any(c.chunk is not None for c in ready)

    def offset(self, call: Call, t_ns: int) -> int:
        """The row for time ``t_ns``: the nearest row time, so row i is for now from half a row before its time
        until half a row after."""
        return max(0, math.floor((t_ns - call.t_row0_ns) / (call.chunk.dt * 1e9) + 0.5))

    def deadline(self, call: Call, off: int) -> int:
        """The last instant row ``off`` is for now."""
        return call.t_row0_ns + math.floor((off + 0.5) * call.chunk.dt * 1e9)

    # ------------------------------------------------------------ the tick

    def pick(self, t_sched_ns: int, now_ns: int, *, prev: np.ndarray) -> Pick:
        """The row for the tick scheduled at ``t_sched_ns`` and woken at ``now_ns``. The row is the one for the
        later of the two (when the command goes out), never the schedule's: a tick that woke late does not run a
        row whose time has passed, nor one past the chunk's end. Raises ``PolicyError`` if the newest call
        failed. Once the policy halted (``halt``), no row: the tick holds."""
        t = max(t_sched_ns, now_ns)
        with self._lock:
            ready = [c for c in self._calls if c.response_ns <= now_ns]
        if not ready:
            return Pick(None, None, None)
        newest = ready[-1]
        if newest.error is not None:
            raise PolicyError(f"policy call {newest.call_id} failed: {newest.error}")
        if self.halt.reason is not None:
            return Pick(None, None, None)
        if newest is not self._current:
            self._current, self._ticks_on_current = newest, 0
        call = self._current
        off = self.offset(call, t)
        if off >= call.chunk.horizon:
            first = not call.stale_reported
            call.stale_reported = True
            return Pick(None, call.call_id, off, ("stale",), call if first else None)
        self._ticks_on_current += 1
        flags = ("late",) if self._ticks_on_current > self.steps_per_call else ()
        row = call.chunk.row(off)
        return Pick(self.actions.target(row, anchor=call.anchor, prev=prev, period_s=self.period_s),
                    call.call_id, off, flags, deadline_ns=self.deadline(call, off))

    def due(self) -> bool:
        """Should the loop start the next call after this tick: none running, and the chunk running now has run its
        steps (or is stale). Never once the policy halted."""
        if self.halt.reason is not None:
            return False
        with self._lock:
            if self._in_flight is not None:
                return False
            cur = self._current
            newest = self._calls[-1] if self._calls else None
        if cur is None or newest is not cur:
            return newest is None  # a newer chunk is ready and takes over on the next tick
        return self._ticks_on_current >= self.steps_per_call or cur.stale_reported

    # ------------------------------------------------------------ episodes

    def reset(self) -> None:
        """Before every episode: wait for a call in flight, reset the policy, forget every chunk. A call still
        running after the reset timeout is abandoned (``abandoned``) and the reset refused."""
        with self._done:
            if not self._done.wait_for(lambda: self._in_flight is None, self._reset_timeout):
                self._abandon()
                raise PolicyError(f"a policy call did not finish within {self._reset_timeout} s: the policy cannot "
                                  "be reset, so the next episode does not start")
            self._gen += 1
            self._dropped += [c for c in self._calls if not c.recorded]  # forgotten for picking, never for recording
            self._calls, self._current, self._ticks_on_current = [], None, 0
        with self.halt.lock:  # free: no call runs and the loop is here, not writing
            self.halt.reason = None
        self.policy.reset()  # only the loop thread starts calls, and it is here: none runs during the reset

    def warm_up(self, inp: PolicyInput) -> float:
        """One call whose result is thrown away (lazy loads, compilation), then a reset. Returns its seconds."""
        if not self.wait(self._reset_timeout):
            with self._lock:
                self._abandon()
            raise PolicyError(f"a policy call did not finish within {self._reset_timeout} s: no warm-up")
        t0 = time.perf_counter()
        try:
            self.policy.infer(inp)
        except Exception as e:  # noqa: BLE001
            raise PolicyError(f"policy warm-up failed: {type(e).__name__}: {e}") from e
        took = time.perf_counter() - t0
        self.reset()
        return took

    def close(self) -> None:
        """Stop the worker, within one deadline: the reset timeout, counted from the start of the wait and shared by
        the wait and the join, never spent twice. A call still running at the deadline is abandoned
        (``abandoned``, for the loop to record before the file seals) and its reply, if it ever comes, is dropped and
        logged. A reply that finishes before the deadline is in ``arrived`` after this returns."""
        self._closed = True
        deadline = time.monotonic() + self._reset_timeout
        if self._worker is not None and self._worker.is_alive():
            waited_on = self._in_flight
            idle = self.wait(self._reset_timeout)
            if not idle:
                with self._lock:
                    self._abandon()  # at the deadline: given up on now, before anything else can deliver it
                    if waited_on is not None and not waited_on.abandoned:
                        # it came back between the deadline and this lock: still past the deadline, so dropped
                        waited_on.abandoned = True
                        self._abandoned.append(waited_on)
                        if waited_on in self._calls:
                            self._calls.remove(waited_on)
                        log.warning("policy call %s came back after the close deadline: its reply is dropped",
                                    waited_on.call_id)
            try:
                self._jobs.put(None, timeout=0)  # never blocks; the worker ends after the call it is in, if any
            except queue.Full:
                pass
            if idle:
                self._worker.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._lock:
            self._abandon()
