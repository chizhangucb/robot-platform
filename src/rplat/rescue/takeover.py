"""Takeover: a person (or the sim leader) takes an arm from the policy mid-episode and hands it back, with no jump.

The state machine, one step per control tick, all on the control loop's thread:

========================  =====================  =================  ===============================================
state                     frames (phase)         control source     what happens, and what bounds it
========================  =====================  =================  ===============================================
``autonomous``            ``autonomous``         ``policy``         the policy's rows, untouched
``sync``                  ``sync``               ``scripted_skill`` the follower holds; the leader is driven to the
                                                                    follower's pose through System 0
                                                                    (``sync_leader``), or, with leader drive off,
                                                                    a person brings it there by hand. Matched when
                                                                    every joint is within ``match_tol`` (a tolerance,
                                                                    never an exact match). Bound: ``sync_s`` from
                                                                    the takeover start
``cued``                  ``pause``              ``scripted_skill`` the match is cued to the person (a
                                                                    ``takeover_transition`` event and ``on_cue``);
                                                                    the follower and the leader hold. After
                                                                    ``release_s`` (1 s), on a reading that says
                                                                    the person holds it (``engaged``), the leader
                                                                    is released (torque off). A leader that drifts
                                                                    out of tolerance goes back to ``sync``, on the
                                                                    same clock. Bound: ``sync_s`` plus ``release_s``
                                                                    from the takeover start (sync and its cue are
                                                                    one bound)
``blend_in``              ``blend``              ``human``          the follower blends from where it held to the
                                                                    leader over ``blend_s`` (0.5 s,
                                                                    ``rplat.station.blend``). Bound: ``blend_s`` plus
                                                                    ``settle_s``
``takeover_start``        ``takeover_start``     ``human``          one tick: the first the person drives in full
``correcting``            ``correcting``         ``human``          the person drives. Bound: ``correct_s``
``handback``              ``handback``           ``human``          one tick, holding: the person handed back
``wait_policy``           ``pause``              ``scripted_skill`` the follower holds; once no policy call is in
                                                                    flight the policy is reset (its state never
                                                                    crosses a handoff) and asked again from here.
                                                                    Bound: ``policy_s``
``blend_out``             ``blend``              ``policy``         the follower blends from where it held to the
                                                                    policy's rows over ``blend_s``, then
                                                                    ``autonomous``. Bound: ``blend_s`` plus
                                                                    ``settle_s``
========================  =====================  =================  ===============================================

Pause, sync and blend frames never train (``NON_TRAINING_PHASES``); takeover_start, correcting and handback frames
do (they are the person's correction), and the data loader reads them like any other.

Every bound runs from entering the state (sync and its cue from the takeover start) and is checked first on every
tick, before any request, reading, match or policy row: a match, a cue or a drift back to sync never extends it, and
nothing that comes past it is taken. Past it: ``TakeoverTimeout``, naming the state, the bound and what was missing as
of the last tick (which joint stayed how far off, which policy call never came back). ``takeover_start`` and
``handback`` leave on the tick they run.

Faults. Whatever a tick raises while a takeover is on (a timeout, a refused reading, System 0 refusing the leader, a
policy error while it comes back, an interrupt) holds System 0 and turns the leader's torque back on if it was
released (see below), then records a ``takeover_transition`` to
``timed_out``, ``stopped`` or ``faulted`` with the cause, then ``takeover_end``; the error is raised as itself and the
loop ends the episode aborted. An episode that ends with a take still on records ``ended`` and ``takeover_end`` (held
first when it ended on a fault the loop did not hold). Every ``takeover_start`` gets its ``takeover_end``: a take whose
end the file does not hold keeps the file from being marked whole (``TakeoverLoop.mark_whole``). A handback asked
for before the person had the arm (in ``sync``, ``cued`` or ``blend_in``) cancels the takeover and goes straight to
``wait_policy``. A takeover asked for while the policy is coming back (``wait_policy``, ``blend_out``) starts a new
one from where the follower is.

No jump. Every target the machine gives the follower moves at most ``step_cap`` per joint from the last applied
command (``rplat.station.blend.toward``): below System 0's step and speed limits, so nothing is clamped at a
handover. The speed part counts from the real gap since the last tick (``tick_cap``), as System 0's does: a tick that
comes early after a late one moves less. The leader is read at most once per tick. System 0 still checks every
command; nothing here writes to a motor except through it (``command`` by the loop, ``sync_leader`` and
``leader_torque`` here). Nothing here waits, and nothing here holds a lock a stop or a hold takes while it does
anything that can block: System 0 runs every leader read and write outside the lock ``hold`` takes, and this
machine's own request lock only guards two assignments. A stop is never delayed by a takeover.

Fail closed. A leader reading whose time does not move forward, of the wrong shape, not finite, or whose ``engaged``
is not a bool is refused (``TeleopRefused``, from ``rplat.station.collect``), and so is one that moves further than
System 0's step limit from the reading before it once the leader is released (``jump``). A reading that is not
``engaged`` once the person has the arm is a handback. Leader drive on needs System 0 to hold the same leader device
with ``leader_sync``, and a leader that states ``engaged_signal`` (a pedal on an SO-101 leader): one that always reads
engaged could never say the person let go, so release and let-go would mean nothing (ADR 0023). A station with more
than one arm is refused (takeover is per arm; one arm per station here).

Leader torque (leader drive on). A real leader whose torque is off with no hand on it falls, so torque is off only
while the person holds the leader. It goes on at the takeover start, before the ``sync`` record. It goes off only at
release, and only on a reading that says the person holds the leader (``engaged``): until one comes, ``cued`` holds
the leader and waits, on the same bound. It comes back on before
every way out of the person's hands: into ``handback`` (asked, or the person let go) and into ``wait_policy`` (a
handback or a let-go in ``blend_in`` cancels), so the leader holds where the person left it. Every other way out
while the person holds it turns it back on too, once, since nothing reads the leader after the take ends: a fault
in a tick (a timeout, a refused reading, any error) before System 0 holds, so a torque write that fails latches
naming itself; a stop or an interrupt in a tick right after System 0 holds; and a stop, a stop signal, an
interrupt or a fault the loop sees (a robot read, a write, the recording, the policy worker), or the episode's end,
when the loop ends the episode (``episode_over``). System 0 takes torque on while latched or disarmed (ADR 0022),
and only on: off is still refused. At a timeout, a fault or a cancel before release it stays on. Every
``takeover_transition`` names it (``leader_torque``: on, off, or unknown after a torque write that failed), as it is
when the record is written. A write System 0 refuses at its gate (``StopLatched``, ``NotStarted``) wrote nothing, so
the torque stays what it was.

Wiring. ``TakeoverLoop`` is a ``ControlLoop`` that takes a ``Takeover``: it wraps the session writer so each control
step carries the phase and control source of the tick that wrote it, and the chunk executor so each tick's row comes
from the machine. The loop itself is unchanged: every command still goes through its ``_tick``, its deadline checks,
System 0 and its records.
"""
from __future__ import annotations

import contextlib
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rplat.safety import NotStarted, StopLatched
from rplat.station.blend import Blend, step_cap, tick_cap, toward
from rplat.station.collect import TeleopRefused, reading_time_ns, reading_values, teleop_joints
from rplat.station.executor import LoadRefused, Pick, PolicyError
from rplat.station.loop import ControlLoop

AUTONOMOUS = "autonomous"
SYNC = "sync"
CUED = "cued"
BLEND_IN = "blend_in"
TAKEOVER_START = "takeover_start"
CORRECTING = "correcting"
HANDBACK = "handback"
WAIT_POLICY = "wait_policy"
BLEND_OUT = "blend_out"
STATES = (AUTONOMOUS, SYNC, CUED, BLEND_IN, TAKEOVER_START, CORRECTING, HANDBACK, WAIT_POLICY, BLEND_OUT)

#: state -> (control source, takeover phase) of the frames it writes
TAGS: dict[str, tuple[str, str]] = {
    AUTONOMOUS: ("policy", "autonomous"),
    SYNC: ("scripted_skill", "sync"),
    CUED: ("scripted_skill", "pause"),
    BLEND_IN: ("human", "blend"),
    TAKEOVER_START: ("human", "takeover_start"),
    CORRECTING: ("human", "correcting"),
    HANDBACK: ("human", "handback"),
    WAIT_POLICY: ("scripted_skill", "pause"),
    BLEND_OUT: ("policy", "blend"),
}
#: the states in which the person may have moved the follower: a reading drives it from ``blend_in`` on
_PERSON_DRIVES = (BLEND_IN, TAKEOVER_START, CORRECTING)


class TakeoverTimeout(PolicyError):
    """A takeover transition did not happen within its bound. ``state`` is where it stalled, ``limit_s`` the bound."""

    def __init__(self, state: str, limit_s: float, detail: str):
        self.state, self.limit_s, self.detail = state, limit_s, detail
        super().__init__(f"takeover timed out in {state} after {limit_s} s: {detail}")


def _seconds(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a finite number > 0, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class TakeoverSettings:
    """``leader_drive`` (required, a bool): drive the leader to the follower through System 0, or leave it to the
    person. Times in seconds, ``match_tol`` in the joints' units (rad)."""

    leader_drive: bool
    match_tol: float = 0.05
    release_s: float = 1.0
    blend_s: float = 0.5
    sync_s: float = 5.0
    settle_s: float = 1.0
    correct_s: float = 60.0
    policy_s: float = 2.0
    step_margin: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.leader_drive, bool):
            raise ValueError(f"leader_drive must be True or False, got {self.leader_drive!r}")
        for what in ("match_tol", "release_s", "blend_s", "sync_s", "settle_s", "correct_s", "policy_s"):
            _seconds(getattr(self, what), what)
        m = self.step_margin
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not (0 < m <= 1):
            raise ValueError(f"step_margin must be a number in (0, 1], got {m!r}")


@dataclass
class ScriptedOperator:
    """A person on a script, for sim runs and tests: asks for the arm ``takeover_at_s`` into the episode (counted
    from its first open tick) and hands it back after ``correct_s`` in ``correcting``. Once per episode."""

    takeover_at_s: float
    correct_s: float
    asked: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.takeover_at_s, bool) or not isinstance(self.takeover_at_s, (int, float)) \
                or not (math.isfinite(self.takeover_at_s) and self.takeover_at_s >= 0):
            raise ValueError(f"takeover_at_s must be a finite number >= 0, got {self.takeover_at_s!r}")
        _seconds(self.correct_s, "correct_s")

    def reset(self) -> None:
        self.asked = False

    def poll(self, state: str, episode_s: float, in_state_s: float) -> str | None:
        if state == AUTONOMOUS and not self.asked and episode_s >= self.takeover_at_s:
            self.asked = True
            return "takeover"
        if state == CORRECTING and in_state_s >= self.correct_s:
            return "handback"
        return None


@dataclass
class _Reading:
    values: np.ndarray  # joint_order positions of the leader's joints, device order
    engaged: bool
    t_ns: int


class Takeover:
    """The takeover state machine for one arm. Build it, give it to a ``TakeoverLoop``; ``request_takeover`` and
    ``request_handback`` may be called from any thread (a console button, a monitor), and take effect on the next
    tick. ``operator`` (a ``ScriptedOperator``) asks on a script. ``on_cue`` is called when the leader matches (the
    cue to the person): whatever it raises ends the episode held."""

    def __init__(self, device: Any, settings: TakeoverSettings, *, operator: ScriptedOperator | None = None,
                 on_cue: Callable[[], None] | None = None):
        if not isinstance(settings, TakeoverSettings):
            raise ValueError("settings must be a TakeoverSettings")
        self.device, self.settings = device, settings
        self.operator, self.on_cue = operator, on_cue
        self.state = AUTONOMOUS
        self.tag: tuple[str, str] | None = None  # the tick being written: (control source, phase); None before one
        self.log: list[dict[str, Any]] = []  # every transition this machine made, oldest first
        self._req_lock = threading.Lock()
        self._want: str | None = None  # a pending request: "takeover" or "handback"
        self._bound = False
        self.arm = ""
        self._episode_t0: int | None = None
        self._prev_t: int | None = None  # the last tick's command time: this tick's cap counts from it
        self._last_time_ns: int | None = None  # the last leader reading's time: every reading must come after it
        self._takes = 0  # takeovers started on this machine
        self._take: int | None = None  # the take on now (a takeover_start with no takeover_end yet), or None
        #: every take whose takeover_end is not in the file (its write failed or never came): the loop never marks
        #: the file whole while one is listed (``TakeoverLoop.mark_whole``)
        self.unended: set[int] = set()
        self._clear_take()
        if settings.leader_drive:
            self._torque = None  # not known until this machine writes it (a leader left on by a past run stays on)

    # ------------------------------------------------------------ wiring

    def bind(self, loop: ControlLoop) -> None:
        """Check the loop's station against the device and the settings; called by ``TakeoverLoop``."""
        if self._bound:
            raise LoadRefused("this takeover is already bound to a control loop")
        eq = loop.robot.equipment()
        if len(eq.arms) != 1:
            raise LoadRefused(f"takeover drives one arm; this station has arms {[a.role for a in eq.arms]} "
                              "(per-arm takeover on a multi-arm station is not built)")
        arm = eq.arms[0]
        names = teleop_joints(self.device.action_spec(), arm.role, [j.name for j in arm.joints])
        order = list(eq.joint_order)
        self._idx = np.asarray([order.index(f"{arm.role}/{n}") for n in names], dtype=int)
        self._order = order
        s0 = loop.s0
        if self.settings.leader_drive:
            has = getattr(self.device, "has", None)
            if getattr(s0, "teleop", None) is not self.device or has is None or not has("leader_sync"):
                raise LoadRefused("leader drive is on, but System 0 does not hold this leader device with "
                                  "leader_sync: build System 0 with teleop=<the leader>, or turn leader drive off")
            if not has("engaged_signal"):
                raise LoadRefused("leader drive is on, but this leader has no engaged signal: no reading can say "
                                  "the person let go, so its torque would go off with no hand on it. Fit a pedal "
                                  "to the leader, or turn leader drive off")
        lim = s0.limits
        self._lo = np.asarray(lim.lo, dtype=float)
        self._hi = np.asarray(lim.hi, dtype=float)
        self._max_step = np.asarray(lim.max_step, dtype=float)
        self.period_s = float(loop.period_s)
        self.cap = step_cap(lim.max_step, lim.max_speed, self.period_s, self.settings.step_margin)
        self._max_speed = np.asarray(lim.max_speed, dtype=float)
        self.arm = arm.role
        self._s0 = s0
        self._clock = loop._now  # station time, as ``t``: a bound is checked again on it after leader I/O
        self._emit_raw = lambda type_, data, t: loop.w.call("event", type_, data, t_ns=t)[0]
        self._bound = True

    # ------------------------------------------------------------ requests

    def request_takeover(self) -> None:
        with self._req_lock:
            self._want = "takeover"

    def request_handback(self) -> None:
        with self._req_lock:
            self._want = "handback"

    def _take_request(self) -> str | None:
        with self._req_lock:
            w, self._want = self._want, None
        return w

    # ------------------------------------------------------------ episode boundaries

    def _clear_take(self) -> None:
        self._held: np.ndarray | None = None
        self._t_state = 0
        self._sync_t0 = 0
        self._limit: tuple[int, float] | None = None  # the state's bound: (from when, seconds), set on entering it
        self._miss = ""  # what the state is still waiting for, as of its last tick: a timeout names it
        self._blend: Blend | None = None
        self._last: _Reading | None = None
        self._last_tick_ns = 0
        self._torque: bool | None = False  # the leader's torque as last written; None: unknown (a write failed)
        self._reset_done = False

    def episode_reset(self) -> None:
        """A new episode: autonomous, no tick written yet. A pending request stays for this episode's first open
        tick. Leader torque is left as it is: the last episode turned it on if a take was on at its end
        (``episode_over``)."""
        torque = self._torque
        self._clear_take()
        self._torque = torque
        self.state, self.tag, self._episode_t0, self._prev_t = AUTONOMOUS, None, None, None
        if self.operator is not None:
            self.operator.reset()

    # ------------------------------------------------------------ one tick

    @property
    def policy_runs(self) -> bool:
        """The loop may start policy calls: the policy drives, or is coming back."""
        return self.state == AUTONOMOUS or (self.state in (WAIT_POLICY, BLEND_OUT) and self._reset_done)

    def pick(self, ex: Any, t_sched_ns: int, now_ns: int, prev: np.ndarray) -> Pick:
        """This tick's row. ``ex`` is the loop's own chunk executor, ``prev`` the last applied command.

        Whatever this tick raises while a takeover is on (a timeout, a refused reading, System 0 refusing a leader
        write, a policy error while it comes back, an interrupt) holds System 0, then records why (``_fault``), then
        is raised as itself, unless an interrupt lands in the fault's torque write: that interrupt is raised."""
        if not self._bound:
            raise LoadRefused("takeover is not bound to a control loop")
        t = max(int(t_sched_ns), int(now_ns))  # when the command goes out
        try:
            return self._pick(ex, t_sched_ns, now_ns, prev, t)
        except BaseException as e:
            if self.state != AUTONOMOUS or self._take is not None:
                self._fault(e, t)
            raise

    def _pick(self, ex: Any, t_sched_ns: int, now_ns: int, prev: np.ndarray, t: int) -> Pick:
        if self._episode_t0 is None:
            self._episode_t0 = t
        gap_s = self.period_s if self._prev_t is None else max(0, t - self._prev_t) / 1e9
        self._prev_t = t
        cap = tick_cap(self.cap, self._max_speed, gap_s, self.settings.step_margin)  # never above ``self.cap``
        want = self._take_request()
        if self.operator is not None and want is None:
            want = self.operator.poll(self.state, (t - self._episode_t0) / 1e9, (t - self._t_state) / 1e9)
        prev = np.asarray(prev, dtype=float)
        policy_pick: Pick | None = None
        for _ in range(len(STATES)):  # each pass either returns or moves to a later state
            st = self.state
            # the bound first, before any request, reading, match or row: nothing past it is taken
            if self._limit is not None and t - self._limit[0] > self._limit[1] * 1e9:
                self._timeout(st, self._limit[1], t, self._miss)
            if want == "takeover" and st in (AUTONOMOUS, WAIT_POLICY, BLEND_OUT):
                want = None
                self._start(t, prev)
                continue
            if want == "handback" and st in (SYNC, CUED, BLEND_IN):
                want = None
                self._go(WAIT_POLICY, t, "handback asked before the person had the arm: takeover cancelled")
                continue
            if want == "handback" and st in (TAKEOVER_START, CORRECTING):
                want = None
                self._go(HANDBACK, t, "handback asked")
                continue
            want = None  # a request that means nothing in this state is dropped
            self.tag = TAGS[st]
            if st == AUTONOMOUS:
                return ex.pick(t_sched_ns, now_ns, prev=prev)
            if st == SYNC:
                return self._sync(t)
            if st == CUED:
                out = self._cued(t, prev)
                if out is not None:
                    return out
                continue
            if st in _PERSON_DRIVES:
                r = self._read(t, check_jump=True)
                self._after_io(t)
                if not r.engaged:
                    self._go(WAIT_POLICY if st == BLEND_IN else HANDBACK, t, "the person released the leader")
                    continue
                desired = prev.copy()
                desired[self._idx] = r.values
                if st == BLEND_IN:
                    target = self._blend.next(t, desired, prev, cap)
                    if self._blend.done:
                        self._go(TAKEOVER_START, t, "blended into the person's control")
                    else:
                        self._miss = self._gap("the follower stayed", target, desired, "behind the leader")
                    return Pick(target, None, None)
                target, _ = toward(prev, desired, cap, self._lo, self._hi)
                if st == TAKEOVER_START:
                    self._go(CORRECTING, t, "the person drives")
                return Pick(target, None, None)
            if st == HANDBACK:
                self._go(WAIT_POLICY, t, "waiting for the policy")
                return Pick(None, None, None)
            if st == WAIT_POLICY:
                policy_pick = self._wait_policy(ex, t_sched_ns, now_ns, t, prev)
                if policy_pick is None or policy_pick.target is None:
                    return Pick(None, None, None, policy_pick.flags if policy_pick else (),
                                policy_pick.stale_call if policy_pick else None)
                self._blend = Blend(prev, t, self.settings.blend_s, self.cap, self._lo, self._hi)
                self._go(BLEND_OUT, t, "the policy's first rows are back")
                continue
            if st == BLEND_OUT:
                p = policy_pick if policy_pick is not None else ex.pick(t_sched_ns, now_ns, prev=prev)
                if p.target is None:  # no row for now (stale): hold, on the blend's clock
                    self._miss = "the policy gave no row to blend into"
                    return p
                target = self._blend.next(t, p.target, prev, cap)
                if self._blend.done:
                    self._go(AUTONOMOUS, t, "blended back into the policy")
                    self._end_take(t)
                else:
                    self._miss = self._gap("the follower stayed", target, p.target, "from the policy's row")
                return Pick(target, p.call_id, p.offset, p.flags, p.stale_call, p.deadline_ns)
        raise RuntimeError(f"takeover state machine did not settle in one tick (state {self.state})")

    # ------------------------------------------------------------ states

    def _start(self, t: int, prev: np.ndarray) -> None:
        if self._take is not None:  # asked again while the policy comes back: that take ends here
            self._end_take(t)
        self._clear_take_keep_torque()
        self._held = prev.copy()
        self._sync_t0 = t
        self._takes += 1
        self._take = self._takes
        self.unended.add(self._take)  # before its start is written: a failed write still leaves it listed
        self._emit("takeover_start", {"arm": self.arm}, t)
        writes = self.settings.leader_drive and self._torque is not True
        try:
            self._hold_leader(t, check_bound=False)  # before the sync record, so it names the torque written
        except BaseException:  # the take is in sync all the same, so the fault records from there
            with contextlib.suppress(Exception):  # a record that cannot be written never hides the write's error
                self._go(SYNC, t, "takeover asked", leader_drive=self.settings.leader_drive)
            raise
        self._go(SYNC, t, "takeover asked", leader_drive=self.settings.leader_drive)
        if writes:
            self._after_io(t)  # the torque write, against sync's bound

    def _hold_leader(self, t: int, *, check_bound: bool = True) -> None:
        """Leader drive on and its torque not known on: torque on, through System 0 (the leader holds where it is).
        Then the state's bound (``_after_io``), unless ``check_bound`` is False."""
        if self.settings.leader_drive and self._torque is not True:
            self._set_torque(True)
            if check_bound:
                self._after_io(t)

    def _set_torque(self, on: bool) -> None:
        """One leader torque write through System 0. Unknown (None) while it is out: a write that fails part way
        (some servos written) leaves it unknown, and the record says so. A refusal at System 0's gate
        (``StopLatched``, ``NotStarted``: off while latched or stopped, or on to a device swapped since build) wrote
        nothing, so the torque is as it was."""
        was, self._torque = self._torque, None
        try:
            self._s0.leader_torque(on)
        except (StopLatched, NotStarted):
            self._torque = was
            raise
        self._torque = on

    def _clear_take_keep_torque(self) -> None:
        torque = self._torque
        self._clear_take()
        self._torque = torque

    def _sync(self, t: int) -> Pick:
        held = self._held[self._idx]
        if self.settings.leader_drive:
            self._s0.sync_leader(tuple(float(x) for x in held))
            self._after_io(t)
        r = self._read(t, check_jump=False)
        self._after_io(t)
        err = np.abs(r.values - held)
        if float(err.max()) <= self.settings.match_tol:
            self._go(CUED, t, "matched", error=round(float(err.max()), 6), tol=self.settings.match_tol,
                     waited_s=round((t - self._sync_t0) / 1e9, 6))
            if self.on_cue is not None:
                self.on_cue()
        else:
            j = int(np.argmax(err))
            self._miss = self._sync_miss(f"{self._name(j)} is {float(err[j]):.4f} off")
        return Pick(None, None, None)

    def _sync_miss(self, detail: str) -> str:
        who = "the leader drive" if self.settings.leader_drive else "the person"
        return f"{who} did not bring the leader within {self.settings.match_tol} of the follower: {detail}"

    def _cued(self, t: int, prev: np.ndarray) -> Pick | None:
        """Hold through the cue; None once released (the same tick goes on to blend in)."""
        held = self._held[self._idx]
        if self.settings.leader_drive:
            self._s0.sync_leader(tuple(float(x) for x in held))
            self._after_io(t)
        r = self._read(t, check_jump=False)
        self._after_io(t)
        err = np.abs(r.values - held)
        if float(err.max()) > self.settings.match_tol:
            # back to sync on the same clock: the bound runs from the takeover start (``_bound_of``)
            self._go(SYNC, t, "the leader left the tolerance before release", error=round(float(err.max()), 6))
            j = int(np.argmax(err))
            self._miss = self._sync_miss(f"{self._name(j)} is {float(err[j]):.4f} off")
            return Pick(None, None, None)
        if (t - self._t_state) / 1e9 < self.settings.release_s:
            return Pick(None, None, None)
        if self.settings.leader_drive and not r.engaged:
            # torque goes off only into a person's hand: hold and wait for one, on the same bound
            self._miss = "the person never held the leader (no engaged reading), so it was never released"
            return Pick(None, None, None)
        if self.settings.leader_drive and self._torque is not False:
            self._set_torque(False)
            self._after_io(t)  # released, but nothing blends to it past the bound
        self._blend = Blend(prev, t, self.settings.blend_s, self.cap, self._lo, self._hi)
        self._go(BLEND_IN, t, "released")
        return None

    def _wait_policy(self, ex: Any, t_sched_ns: int, now_ns: int, t: int, prev: np.ndarray) -> Pick | None:
        """Reset the policy once nothing of it is in flight, then pick its rows. None while still waiting."""
        p = None
        if not self._reset_done:
            if not ex.in_flight:
                ex.reset()  # nothing in flight: no wait; the policy's state never crosses a handoff
                self._reset_done = True
                self._log("policy_reset", t)
                # the loop asks the policy after this tick (``due``)
        else:
            p = ex.pick(t_sched_ns, now_ns, prev=prev)
        self._miss = ("a policy call from before the takeover was still running" if not self._reset_done else
                      "the policy's first call after its reset gave no row for now")
        return p

    # ------------------------------------------------------------ helpers

    def _read(self, t: int, *, check_jump: bool) -> _Reading:
        if self._last is not None and t == self._last_tick_ns:
            return self._last  # one reading per tick: a second read in the same tick may repeat the first's time
        r = self.device.read()
        ns = reading_time_ns(getattr(r, "time_ns", None), self._last_time_ns)
        vals = getattr(r, "values", None)
        n = len(self._idx)
        if not isinstance(vals, (tuple, list)) or len(vals) != n:
            raise TeleopRefused("wrong_shape", f"leader reading is not {n} values: {vals!r}")
        v = reading_values(vals)  # finite real numbers only: a bool or a string is refused
        engaged = getattr(r, "engaged", None)
        if not isinstance(engaged, (bool, np.bool_)):
            raise TeleopRefused("wrong_shape", f"engaged is {engaged!r}, not a bool")
        if check_jump and self._last is not None:
            ticks = max(1.0, (t - self._last_tick_ns) / (self.period_s * 1e9))
            off = np.abs(v - self._last.values) - self._max_step[self._idx] * ticks
            if (off > 1e-9).any():
                j = int(np.argmax(off))
                raise TeleopRefused("jump", f"{self._name(j)} moves {abs(v[j] - self._last.values[j]):.4f} from the "
                                    f"last leader reading (bound {self._max_step[self._idx][j] * ticks:.4f}: "
                                    "System 0's max step per tick)")
        out = _Reading(v, bool(engaged), ns)
        self._last, self._last_time_ns = out, ns
        self._last_tick_ns = t
        return out

    def _after_io(self, t: int) -> None:
        """After a leader read or write in a state, and before anything it returned is acted on: the state's bound
        again, on a fresh clock (the tick's ``t`` was read before the I/O). Past it: ``TakeoverTimeout`` (``pick``
        holds, then records it); no match, no release, no follower move from it."""
        if self._limit is None:
            return
        since, limit_s = self._limit
        now = max(int(self._clock()), t)
        over = now - since - limit_s * 1e9
        if over > 0:
            self._timeout(self.state, limit_s, now,
                          f"{self._miss} (a leader read or write in {self.state} returned {over / 1e9:.3f} s past "
                          "the bound; nothing it returned was taken)")

    def _name(self, j: int) -> str:
        """The joint name of the ``j``-th leader joint (device order)."""
        return self._order[int(self._idx[j])]

    def _gap(self, lead: str, target: np.ndarray, want: np.ndarray, tail: str) -> str:
        d = np.abs(np.asarray(want, dtype=float) - target)
        j = int(np.argmax(d))
        return f"{lead} {float(d[j]):.4f} {tail} on {self._order[j]} (cap {float(self.cap[j]):.4f} per tick)"

    def _bound_of(self, state: str, t: int) -> tuple[int, float] | None:
        """The bound of ``state`` entered at ``t``: (from when, seconds). Sync and its cue are one bound, from the
        takeover start: a match, a cue or a drift back to sync never extends it. Every other waiting state counts
        from entering it. ``takeover_start`` and ``handback`` leave on the tick they run; ``autonomous`` has none."""
        st = self.settings
        if state == SYNC:
            return self._sync_t0, st.sync_s
        if state == CUED:
            return self._sync_t0, st.sync_s + st.release_s
        if state in (BLEND_IN, BLEND_OUT):
            return t, st.blend_s + st.settle_s
        if state == CORRECTING:
            return t, st.correct_s
        if state == WAIT_POLICY:
            return t, st.policy_s
        return None

    def _first_miss(self, state: str) -> str:
        """What ``state`` waits for, before its first tick says more."""
        if state == SYNC:
            return self._sync_miss("no leader reading yet")
        if state == CUED:
            return (f"the leader was not released within {self.settings.sync_s + self.settings.release_s} s of the "
                    f"takeover start (sync_s plus release_s: sync and its cue share one bound)")
        if state == BLEND_IN:
            return "the follower did not reach the leader"
        if state == CORRECTING:
            return "the person did not hand back"
        if state == WAIT_POLICY:
            return "a policy call from before the takeover was still running"
        if state == BLEND_OUT:
            return "the policy gave no row to blend into"
        return ""

    def _go(self, to: str, t: int, why: str, **extra: Any) -> None:
        """Enter ``to`` and record it. Into ``handback`` or ``wait_policy`` the person's hands are off the arm from
        here, and nothing reads the leader: its torque comes back on first (``_hold_leader``), so it never hangs
        free. Nothing it returns is taken, so a slow write is not held against the bound of the state it leaves. A
        torque write that fails raises in that state (``pick`` holds, then records it)."""
        if to in (HANDBACK, WAIT_POLICY):
            self._hold_leader(t, check_bound=False)  # nothing it returns is taken: no bound check after it
        frm = self.state
        self.state, self._t_state = to, t
        self._limit, self._miss = self._bound_of(to, t), self._first_miss(to)
        if to == WAIT_POLICY:
            self._reset_done = False
        self._log(to, t, frm=frm, why=why, leader_torque=self._torque_word(), **extra)
        self._emit("takeover_transition", {"arm": self.arm, "from": frm, "to": to, "why": why, **extra,
                                           "leader_torque": self._torque_word()}, t)

    def _torque_word(self) -> str:
        return "unknown" if self._torque is None else "on" if self._torque else "off"

    def _log(self, what: str, t: int, **kw: Any) -> None:
        self.log.append({"to": what, "t_ns": t, **kw})

    def _timeout(self, state: str, limit_s: float, t: int, detail: str) -> None:
        """Raise the timeout; ``pick`` holds System 0, then records it (``_fault``)."""
        raise TakeoverTimeout(state, limit_s, detail)

    def _fault(self, e: BaseException, t: int) -> None:
        """A tick raised while a takeover is on: hold System 0 and turn leader torque on if it may be off
        (``_leader_on_at_end``), then record a named transition with the cause, then end the take. A fault turns
        torque on before the hold, so a torque write that fails latches naming itself; a stop (``StopLatched``) or
        an interrupt holds first, at once, and torque goes on after. A record that cannot be written leaves the take
        listed in ``unended``, so the file is never marked whole. The caller raises ``e``; an interrupt that lands in
        the torque write while ``e`` is an error is raised here instead, once the take is ended in the file, with
        ``e`` as its context: a second Ctrl-C is never swallowed."""
        frm = self.state
        cause = f"{type(e).__name__}: {e}".rstrip(": ")
        stop = isinstance(e, StopLatched) or not isinstance(e, Exception)
        interrupt = None
        if not stop:
            interrupt = self._leader_on_at_end(t)
        try:
            self._s0.hold(f"takeover fault in {frm}: {cause}")
        finally:
            if stop:
                interrupt = self._leader_on_at_end(t)
        if isinstance(e, TakeoverTimeout):
            to, extra = "timed_out", {"limit_s": e.limit_s, "why": e.detail}
            self._log(to, t, frm=e.state, why=str(e))
        else:
            to = "stopped" if isinstance(e, StopLatched) or not isinstance(e, Exception) else "faulted"
            extra = {"why": cause, "error": type(e).__name__}
            self._log(to, t, frm=frm, why=cause)
        data = {"arm": self.arm, "from": e.state if isinstance(e, TakeoverTimeout) else frm, "to": to, **extra,
                "leader_torque": self._torque_word()}
        try:
            self._emit("takeover_transition", data, t)
            self._end_take(t)
        except Exception:  # noqa: BLE001 (the take stays in ``unended``: the file is never marked whole)
            pass
        if interrupt is not None and isinstance(e, Exception):
            raise interrupt

    def _leader_on_at_end(self, t: int) -> BaseException | None:
        """The take ends here (a fault, a stop, an interrupt, the episode's end): nothing reads the leader from now
        and the person may let it go, so torque goes on if it may be off (off, or unknown after a write that
        failed). System 0 takes torque on latched or not started (ADR 0022), so this holds whatever ended the take.
        A torque write that fails, or an interrupt that lands in it, holds the station itself (System 0) and leaves
        the torque unknown in the record. A refusal at System 0's gate (a device swapped since build) holds it too
        but wrote nothing, so the record keeps the torque as it was (``_set_torque``). Never raises: returns an
        interrupt (anything but an ``Exception``) caught in the write, for a caller with nothing else to raise."""
        if not self.settings.leader_drive or self._torque is True:
            return None
        try:
            self._hold_leader(t, check_bound=False)
        except Exception:  # noqa: BLE001 (System 0 held on it; the record says unknown)
            return None
        except BaseException as e:  # noqa: BLE001 (an interrupt: the hold, the record and the end still run)
            return e
        return None

    def episode_over(self, end_reason: str, t: int) -> None:
        """The episode ended (``TakeoverLoop._finish``). A take still on is ended in the file: when the episode
        ended on anything but its time running out and System 0 is not latched, hold it first; then leader torque
        on if it may be off (``_leader_on_at_end``: a stop, an interrupt or a fault the loop saw, or the episode's
        end, while the person drives), so the record names the torque written. No error is raised: one in the
        torque write leaves the torque unknown in the record, one in the hold or the record leaves the take in
        ``unended``. An interrupt is raised: one in the hold or the record at once (the torque write still runs
        after a hold), one in the torque write once the take is ended in the file."""
        if self._take is None:
            return
        interrupt = None
        try:
            try:
                if end_reason != "finished" and not self._s0.latched:
                    self._s0.hold(f"the episode ended ({end_reason}) during a takeover, in {self.state}")
            finally:  # even if the hold raised: the leader never stays limp
                interrupt = self._leader_on_at_end(t)
            latch = self._s0.latch.reason if self._s0.latched else ""
            why = f"the episode ended ({end_reason}) during the takeover" + (f": {latch}" if latch else "")
            self._log("ended", t, frm=self.state, why=why)
            self._emit("takeover_transition", {"arm": self.arm, "from": self.state, "to": "ended", "why": why,
                                               "leader_torque": self._torque_word()}, t)
            self._end_take(t)
        except Exception:  # noqa: BLE001 (the take stays in ``unended``: the file is never marked whole)
            pass
        if interrupt is not None:
            raise interrupt

    def _end_take(self, t: int) -> None:
        """Write ``takeover_end`` for the take on now; it leaves ``unended`` only once the file holds it."""
        take, self._take = self._take, None
        if take is not None and self._emit("takeover_end", {"arm": self.arm}, t):
            self.unended.discard(take)

    def _emit(self, type_: str, data: Mapping[str, Any], t: int) -> bool:
        """One event; True only if it reached the file."""
        return bool(self._emit_raw(type_, dict(data), t))


# ---------------------------------------------------------------- the loop wiring


class _PhaseWriter:
    """The loop's session writer, with each control step of the takeover's arm tagged by the tick that wrote it.

    A step the loop writes as its own control source (``policy``) gets the machine's source and phase; a stop latch
    frame (``safety_override``) keeps its source and gets the phase; anything else (auto-home ticks before the
    episode opens) is written as the loop gave it. A step whose source is not ``policy`` carries no policy call. A
    ``policy`` step with no call (a hold while no chunk is back) is written ``scripted_skill``: a policy frame names
    its call. Everything else goes to the writer untouched."""

    def __init__(self, raw: Any, machine: Takeover):
        self._raw, self._m = raw, machine

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)

    def control_step(self, role: str, t_ns: int, step: int, *, control_source: str, takeover_phase: str,
                     policy_call_id: str = "", chunk_offset: int | None = None, flags: Sequence[str] = (),
                     applied_time_ns: int | None = None) -> int:
        tag = self._m.tag
        if tag is not None and role == self._m.arm:
            if control_source == "policy":
                control_source, takeover_phase = tag
                if control_source != "policy":
                    policy_call_id, chunk_offset = "", None
                elif not policy_call_id:
                    control_source, chunk_offset = "scripted_skill", None
            elif control_source == "safety_override":
                takeover_phase = tag[1]
        return self._raw.control_step(role, t_ns, step, control_source=control_source, takeover_phase=takeover_phase,
                                      policy_call_id=policy_call_id, chunk_offset=chunk_offset, flags=flags,
                                      applied_time_ns=applied_time_ns)


class _TakeoverExecutor:
    """The loop's chunk executor with each tick's row chosen by the takeover. Policy calls start only while the
    policy drives or is coming back (``Takeover.policy_runs``). Everything else is the executor's own."""

    def __init__(self, inner: Any, machine: Takeover):
        self._inner, self._m = inner, machine

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def pick(self, t_sched_ns: int, now_ns: int, *, prev: np.ndarray) -> Pick:
        return self._m.pick(self._inner, t_sched_ns, now_ns, prev)

    def due(self) -> bool:
        return self._m.policy_runs and self._inner.due()

    def reset(self) -> None:
        self._m.episode_reset()
        self._inner.reset()

    def warm_up(self, inp: Any) -> float:
        self._m.episode_reset()
        return self._inner.warm_up(inp)


class TakeoverLoop(ControlLoop):
    """A ``ControlLoop`` whose arm a person can take over mid-episode (``takeover``). Same arguments otherwise; the
    loop's control source is the policy's."""

    def __init__(self, *, takeover: Takeover, writer: Any, **kw: Any):
        if kw.get("control_source", "policy") != "policy":
            raise LoadRefused("a takeover hands the arm between a policy and a person: the loop's source is policy")
        if not isinstance(takeover, Takeover):
            raise LoadRefused("takeover must be a Takeover")
        super().__init__(writer=_PhaseWriter(writer, takeover), **kw)
        takeover.bind(self)
        self.takeover = takeover
        self.executor = _TakeoverExecutor(self.executor, takeover)

    def _finish(self, result: Any, episode_open: bool, t0: int, first_step: int, lateness: list[int]) -> None:
        """A take still on when the episode ends is ended in the file first (``Takeover.episode_over``)."""
        try:
            self.takeover.episode_over(result.end_reason, self._now())
        finally:
            super()._finish(result, episode_open, t0, first_step, lateness)

    def mark_whole(self, interrupted: bool = False) -> bool:
        """As ``ControlLoop.mark_whole``, and never while a takeover has no ``takeover_end`` in the file: that is
        a named problem (``takeover_unended``), as for any record the file is missing."""
        left = sorted(self.takeover.unended)
        if left:
            self.w.problem("takeover_unended", f"takeovers {left} of this session have no takeover_end in the file")
            return False
        return super().mark_whole(interrupted)


# ---------------------------------------------------------------- what a recording shows


def handover_report(path: Any, max_step: Sequence[float]) -> dict[str, Any]:
    """From a session file alone: every phase change of every arm, the frames per phase and how many of them may
    train and the flags on them (``clamped``: System 0 changed a command), and the largest move per tick across
    every pair of ticks of one episode's control segment (the ``control_loop`` event's steps) where either tick is
    not autonomous: commanded, applied and measured, per joint, as a fraction of ``max_step`` times the ticks
    between the two (a skipped tick lets a joint move further)."""
    from rplat.data.loader import read_tracks
    from rplat.data.session import SessionReader, control_topic

    lim = np.asarray(max_step, dtype=float)
    reader = SessionReader(path)
    segs = [(e["data"]["first_step"], e["data"]["first_step"] + e["data"]["ticks"] + e["data"]["skipped"])
            for e in reader.events() if e["type"] == "control_loop"]

    def segment(step: int) -> int | None:
        return next((k for k, (lo, hi) in enumerate(segs) if lo <= step < hi), None)

    out: dict[str, Any] = {"arms": {}}
    for role, a in read_tracks(path).arms.items():
        n = len(a.phase)
        trains = a.trainable(0, n) if n else np.zeros(0, dtype=bool)
        phases: dict[str, dict[str, int]] = {}
        for ph, ok in zip(a.phase, trains):
            d = phases.setdefault(ph, {"frames": 0, "train": 0, "flags": {}})
            d["frames"] += 1
            d["train"] += int(ok)
        for m in reader.messages([control_topic(role)]):
            fl = phases.setdefault(m.data["takeover_phase"], {"frames": 0, "train": 0, "flags": {}})["flags"]
            for f in m.data["flags"]:
                fl[f] = fl.get(f, 0) + 1
        changes: list[dict[str, Any]] = []
        worst = {"commanded": 0.0, "applied": 0.0, "measured": 0.0}
        pairs = 0
        for i in range(1, n):
            s0, s1 = int(a.step[i - 1]), int(a.step[i])
            if a.phase[i] != a.phase[i - 1]:
                changes.append({"step": s1, "from": a.phase[i - 1], "to": a.phase[i]})
            if a.phase[i] == a.phase[i - 1] == "autonomous" or segment(s1) is None or segment(s0) != segment(s1):
                continue
            pairs += 1
            ticks = max(1, s1 - s0)
            for what, arr in (("commanded", a.action), ("applied", a.applied), ("measured", a.state)):
                if arr is None:
                    continue
                d = np.abs(arr[i] - arr[i - 1])
                if len(d) == len(lim) and np.isfinite(d).all():
                    worst[what] = max(worst[what], float((d / (lim * ticks)).max()))
        out["arms"][role] = {"changes": changes, "phases": phases, "pairs": pairs,
                             "max_step_fraction": {k: round(v, 4) for k, v in worst.items()}}
    return out


# ---------------------------------------------------------------- a whole session on a simulated station


@dataclass
class TakeoverResult:
    session: Any  # ``rplat.station.loop.SessionResult``
    transitions: list[dict[str, Any]] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {**self.session.to_dict(), "transitions": self.transitions, "handover": self.report}


def run_takeover_session(platform: Any, wiring: Any, *, workspace_id: str, operator: ScriptedOperator,
                         settings: TakeoverSettings, leader_waypoints: Sequence[Sequence[float]] = (),
                         leader_speed: float = 0.8, episodes: int = 1, seed: int = 0, episode_s: float = 20.0,
                         steps_per_call: int = 5, sim_time: bool = False, threaded: bool = True,
                         allow_fakes: bool = False) -> TakeoverResult:
    """Check the station, then run ``episodes`` episodes of the scripted baseline on a simulated station with the
    sim leader attached, the ``operator`` taking the arm over on its script, into one session file; seal it, index
    it, and read the handover back from the file (``handover_report``). The sim leader follows ``leader_waypoints``
    once it is released (the person's correction)."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import SafetyError, System0
    from rplat.safety.system0 import grant_sim_slack
    from rplat.schema import Event, InitialCondition, new_id
    from rplat.station import calibration as cal
    from rplat.station import health
    from rplat.station import snapshot as snap
    from rplat.station.discovery import SimStation, require_allowed
    from rplat.station.folder import station_folder
    from rplat.station.limits import limits_from_profile
    from rplat.station.loop import (
        FILE_FAILED,
        FILE_INDEXED,
        FILE_NOT_INDEXED,
        FILE_UNSEALED,
        LoopSettings,
        RealClock,
        RecordingFailed,
        SessionResult,
        SimClock,
        StationBlocked,
        Stopped,
        abandon_setup,
        end_session,
        ensure_checkpoint,
        ensure_task,
        index_pending,
        index_session,
        jitter,
        own_store,
        raise_interrupt,
        scripted_policy,
    )
    from rplat.station.startpose import StartPoseBlocked

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a whole number >= 1")
    if not isinstance(operator, ScriptedOperator):
        raise ValueError("operator must be a ScriptedOperator")
    if getattr(wiring, "policy", None):  # fail closed: never run the policy somewhere the config did not say
        raise ValueError("a takeover session runs its scripted policy in this process; the station config names a "
                         f"policy runtime ({dict(wiring.policy)}) that takeover does not honour yet")
    require_allowed("robot", wiring.robot, allow_fakes)
    require_allowed("teleop", "sim_leader", allow_fakes)
    meta, blob = platform.meta, platform.blob
    station = snap.ensure_station(meta, wiring.station, workspace_id, Index(platform.home / "index").locked())
    own_store(meta, station.id)
    folder = station_folder(platform, workspace_id, station.id)
    files = cal.CalibrationFile(folder / "calibration", station.id, workspace_id)
    device_cal = cal.SimCalibrationDevice(folder / "device")
    enrolled = snap.enroll_on_first_use(meta, blob, station, wiring, files, device_cal, allow_fakes,
                                        Index(platform.home / "index").locked())
    expected = snap.current_snapshot(meta, station)
    with SimStation(wiring, allow_fakes) as live:
        report = health.run_check(
            station=wiring.station, expected=expected, found=live.found(), sensors=live.sensors, blob=blob, files=files,
            device=device_cal, live_snapshot=lambda: snap.live_snapshot(
                meta, blob, station, live.found(), device_cal, wiring.control_hz, expected.version,
                safety_profile=live.safety_profile()))
    if not report.passed:
        raise StationBlocked(report)

    skipped: list[str] = []
    caught_up = index_pending(platform, skipped)
    clock: RealClock | SimClock = SimClock() if sim_time else RealClock()
    now_ns = lambda: clock.mono_ns() + clock.offset_ns  # noqa: E731
    rate = float(expected.control_hz)
    sim, leader, writer = None, None, None
    try:  # whatever fails while building (Ctrl-C included) leaves no live sim, no connected leader, no session file
        sim = SimStation(wiring, allow_fakes, clock=clock.seconds, camera_worker=clock.real).open()
        robot, sensors = sim.robot, sim.sensors
        limits = limits_from_profile(expected.safety_profile, robot.equipment())
        role = robot.equipment().arms[0].role
        leader = slots.create("teleop", "sim_leader", arm=role, waypoints=leader_waypoints, speed=leader_speed,
                              seed=seed, clock_ns=now_ns)
        leader.connect()
        # the sim person's leader rests at the start pose, a little inside the joint limits: a reading with its
        # tremor just past a limit is refused by System 0's leader sync ("a person moves it back first")
        lo, hi = np.asarray(limits.lo), np.asarray(limits.hi)
        own = [i for i, n in enumerate(limits.joint_order) if n.startswith(f"{role}/")]
        start_pose = np.asarray(expected.safety_profile["start_pose"], dtype=float)[own]
        leader.begin(np.clip(start_pose, lo[own] + 0.02, hi[own] - 0.02).tolist())
        task = ensure_task(meta, workspace_id, Index(platform.home / "index").locked())
        policy = scripted_policy(role, rate, 10, robot=robot)
        ck = ensure_checkpoint(meta, task, policy, "scripted", steps_per_call, Index(platform.home / "index").locked())
        session_id = new_id("ses")
        path = platform.home / "sessions" / f"{session_id}.mcap"
        path.parent.mkdir(parents=True, exist_ok=True)
        smeta = SessionMeta(session_id=session_id, workspace_id=workspace_id, station_id=station.id,
                            snapshot_id=expected.id, snapshot_digest=expected.digest, mode="sim",
                            planner_adapter="none", started_at_ns=now_ns())
        writer = SessionWriter(path, smeta, clock_ns=now_ns)
        out = SessionResult(session_id, str(path), station.id, expected.id, expected.digest, ck.id, rate,
                            enrolled=enrolled, caught_up=caught_up, catch_up_skipped=skipped)
        holder: dict[str, ControlLoop] = {}
        kw: dict[str, Any] = {} if clock.real else {"clock_ns": clock.mono_ns}
        s0 = System0(robot, limits, station_id=station.id, workspace_id=workspace_id, session_id=session_id,
                     teleop=leader, on_event=lambda e: holder["loop"].on_system0_event(e) if "loop" in holder else None,
                     **kw)
        grant_sim_slack(s0, (sensors,))  # every other device on the station: the sim slack needs them all fake
        machine = Takeover(leader, settings, operator=operator)
        loop = TakeoverLoop(robot=robot, system0=s0, policy=policy, writer=writer, profile=expected.safety_profile,
                            settings=LoopSettings(rate_hz=rate, steps_per_call=steps_per_call, episode_s=episode_s),
                            clock=clock, checkpoint=ck, sensors=sensors, instruction=task.instruction,
                            threaded=threaded, takeover=machine)
        holder["loop"] = loop
        start = [x for r, x in zip(limits.joint_order, loop.start_pose.pose) if r.startswith(f"{role}/")]
    except BaseException:
        abandon_setup(writer, sim, [("disconnecting the leader", leader.disconnect if leader is not None
                                     else (lambda: None))])
        raise
    interrupt: BaseException | None = None
    try:
        meta.put(Event(workspace_id=workspace_id, station_id=station.id, type="policy_selected", data={
            "session_id": session_id, "checkpoint_id": ck.id, "policy_adapter": ck.policy_adapter,
            "selected_by": "explicit", "promotion_id": None}))
        loop.setup()
        for i in range(episodes):
            ic = InitialCondition(seed=seed + i, arm_start={role: start})
            out.episodes.append(loop.run_episode(ic, source="sim", task_id=task.id, task_version=task.version))
    except (Stopped, StartPoseBlocked, SafetyError, PolicyError, RecordingFailed) as e:
        out.stopped = f"{type(e).__name__}: {e}"
    except BaseException as e:  # Ctrl-C or anything unexpected: the session is still sealed and indexed first
        interrupt = e
        out.stopped = f"interrupted: {type(e).__name__}: {e}".rstrip(": ")
    finally:
        ended = end_session(loop, writer, path, [("disconnecting the leader failed", leader.disconnect),
                                                 ("closing the simulator failed", sim.close)])
    interrupt = interrupt or ended.interrupt
    if ended.problems:
        out.stopped = out.stopped or "; ".join(ended.problems)
    closed = ended.closed
    if closed is not None and (closed.record_failure is not None or closed.abandoned):
        out.stopped = out.stopped or f"recording failed: {closed.record_failure}; abandoned calls {closed.abandoned}"
    out.file_state = FILE_NOT_INDEXED if ended.indexable else FILE_FAILED if ended.failed else FILE_UNSEALED
    res = TakeoverResult(out, list(machine.log))
    try:
        if ended.indexable:
            idx = Index(platform.home / "index")
            index_session(platform, path)
            out.file_state = FILE_INDEXED
            for ep in out.episodes:
                if ep.episode_id and ep.outcome != "unknown":
                    idx.set_outcome(ep.episode_id, ep.outcome)
            out.jitter = jitter(path)
            res.report = handover_report(path, limits.max_step)
    except BaseException as e:
        if isinstance(e, Exception) and interrupt is None:
            raise
        interrupt = interrupt or e
    if interrupt is not None:
        raise_interrupt(interrupt, out)
    return res
