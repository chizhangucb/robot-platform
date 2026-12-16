"""Monitors: cheap checks run on every control tick that say a station needs help, before anyone looks.

Three monitors, each fed one ``Tick`` per control step of one arm:

- ``StuckMonitor``: while the policy drives, no joint has moved more than ``min_motion`` from where it was for
  ``window_s``. Caught on the first tick at or past ``window_s`` after the arm last moved that far, so its time bound
  is ``window_s`` plus one control period. Before it fires it asks ``done`` (did the task already finish?): a policy
  that finished and holds still is not stuck. A ``done`` that raises counts as not done.
- ``FailingMonitor``: while the policy drives, System 0 keeps having to change or drop its rows: the share of ticks
  flagged ``clamped`` or ``stale`` over the last ``window_s`` reaches ``max_fraction`` (with at least ``min_ticks``
  ticks seen in the window). Fires once per bout, again only after the share fell under half the bar.
- ``DriftAlarm``: fires before a failure. The tracking error (how far the measured joints are from the last applied
  command, the largest joint) is smoothed (EWMA) and compared with a baseline: given (``DriftBaseline``, from runs
  known to be good) or learned from the first ``learn_ticks`` policy ticks the alarm sees. Past ``mean + z * std``
  for ``hold_s``: a warning. No baseline and nothing to learn from is refused when the alarm is built.

Only ticks where the policy drives (control source ``policy``, phase ``autonomous``) count. Any other tick (homing,
a takeover, a blend) starts the stuck and failing windows over; the drift alarm skips it.

Fail closed. A tick a monitor cannot read (a joint reading of the wrong length or not finite, a time that goes back)
raises ``MonitorFault``; ``MonitorTap`` turns any monitor exception into a ``monitor_fault`` alert, which escalates
like a stuck arm: a station nobody can watch waits for a person.

``MonitorTap`` feeds the monitors from what the control loop records: it stands in for the session writer, passes
every call through unchanged, and builds one ``Tick`` from each arm's commanded action, applied action, control step
and the latest joint reading. It never raises into the loop and never blocks: alerts go to ``on_alert``, which must
return at once (a queue's ``put``). It times its own work per tick (``costs_ns``).
"""
from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MONITORS = ("stuck", "failing", "drift", "monitor_fault")
FAILING_FLAGS = frozenset({"clamped", "stale"})


class MonitorFault(RuntimeError):
    """A tick a monitor cannot read. Named, never skipped."""


def _positive(v: Any, what: str, *, zero: bool = False) -> float:
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and (v >= 0 if zero else v > 0)
    if not ok:
        raise ValueError(f"{what} must be a finite number {'>= 0' if zero else '> 0'}, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class Tick:
    """One control step of one arm, as recorded. ``measured`` is the latest joint reading (taken after the previous
    tick's command), None before the first. Arrays are the arm's joints in its order."""

    t_ns: int
    measured: np.ndarray | None
    commanded: np.ndarray
    applied: np.ndarray | None
    control_source: str
    phase: str
    flags: tuple[str, ...] = ()

    @property
    def policy_drives(self) -> bool:
        return self.control_source == "policy" and self.phase == "autonomous"


@dataclass(frozen=True)
class Alert:
    """What a monitor saw: ``monitor`` (one of ``MONITORS``), ``severity`` (``warn``: worth a look; ``error``: needs
    help), when (station ns), in plain words (``cause``) and the numbers behind it."""

    monitor: str
    severity: str
    t_ns: int
    cause: str
    detail: Mapping[str, Any] = field(default_factory=dict)
    episode_id: str | None = None
    arm: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"monitor": self.monitor, "severity": self.severity, "t_ns": self.t_ns, "cause": self.cause,
                "detail": dict(self.detail), "episode_id": self.episode_id, "arm": self.arm}


def _joints(v: Any, n: int | None, what: str) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim != 1 or (n is not None and len(a) != n) or not np.isfinite(a).all():
        raise MonitorFault(f"{what} is not {n or 'some'} finite joint values: {v!r}")
    return a


class Monitor:
    """One check over ticks. ``on_tick`` returns an ``Alert`` or None; ``episode_reset`` at every episode start."""

    name = ""

    def on_tick(self, tick: Tick) -> Alert | None:
        raise NotImplementedError

    def episode_reset(self) -> None:
        pass


class StuckMonitor(Monitor):
    name = "stuck"

    def __init__(self, window_s: float = 2.0, min_motion: float = 0.01, done: Callable[[], bool] | None = None):
        self.window_ns = round(_positive(window_s, "window_s") * 1e9)
        self.min_motion = _positive(min_motion, "min_motion")
        self.done = done
        self.episode_reset()

    def episode_reset(self) -> None:
        self._anchor: np.ndarray | None = None
        self._t0 = 0
        self._last_t: int | None = None
        self._fired = False

    def on_tick(self, tick: Tick) -> Alert | None:
        t = int(tick.t_ns)
        if self._last_t is not None and t < self._last_t:
            raise MonitorFault(f"tick time went back from {self._last_t} to {t}")
        self._last_t = t
        if not tick.policy_drives or tick.measured is None:
            self._anchor = None  # someone else drives, or nothing read yet: the window starts over
            return None
        q = tick.measured
        if self._anchor is None or len(q) != len(self._anchor):
            self._anchor, self._t0, self._fired = q.copy(), t, False
            return None
        moved = float(np.max(np.abs(q - self._anchor)))
        if moved > self.min_motion:
            self._anchor, self._t0, self._fired = q.copy(), t, False
            return None
        still_ns = t - self._t0
        if self._fired or still_ns < self.window_ns:
            return None
        why = ""
        if self.done is not None:
            try:
                if self.done() is True:
                    self._t0 = t  # finished and holding: not stuck; asked again a window from now
                    return None
                why = " and the task is not done"
            except Exception as e:  # noqa: BLE001 (a check that fails is no proof of done)
                why = f" and the task check failed ({type(e).__name__}: {e})"
        self._fired = True  # once per still spell: it fires again only after the arm moved
        return Alert("stuck", "error", t, f"no joint moved more than {self.min_motion:g} for "
                     f"{still_ns / 1e9:.2f} s while the policy drove{why}",
                     {"still_s": round(still_ns / 1e9, 3), "window_s": self.window_ns / 1e9,
                      "min_motion": self.min_motion, "moved": round(moved, 6)})


class FailingMonitor(Monitor):
    name = "failing"

    def __init__(self, window_s: float = 1.0, max_fraction: float = 0.3, min_ticks: int = 10):
        self.window_ns = round(_positive(window_s, "window_s") * 1e9)
        f = _positive(max_fraction, "max_fraction")
        if f > 1:
            raise ValueError(f"max_fraction must be in (0, 1], got {max_fraction!r}")
        if isinstance(min_ticks, bool) or not isinstance(min_ticks, int) or min_ticks < 1:
            raise ValueError(f"min_ticks must be a whole number >= 1, got {min_ticks!r}")
        self.max_fraction, self.min_ticks = f, min_ticks
        self.episode_reset()

    def episode_reset(self) -> None:
        self._win: deque[tuple[int, bool]] = deque()
        self._bad = 0
        self._armed = True

    def on_tick(self, tick: Tick) -> Alert | None:
        t = int(tick.t_ns)
        if self._win and t < self._win[-1][0]:
            raise MonitorFault(f"tick time went back from {self._win[-1][0]} to {t}")
        if not tick.policy_drives:
            self._win.clear()  # someone else drove: a new window, and a new bout may fire
            self._bad = 0
            self._armed = True
            return None
        bad = bool(FAILING_FLAGS.intersection(tick.flags))
        self._win.append((t, bad))
        self._bad += bad
        while self._win and self._win[0][0] <= t - self.window_ns:
            self._bad -= self._win.popleft()[1]
        n = len(self._win)
        share = self._bad / n
        if not self._armed:
            if share < self.max_fraction / 2:
                self._armed = True
            return None
        if n < self.min_ticks or share < self.max_fraction:
            return None
        self._armed = False
        return Alert("failing", "error", t, f"System 0 had to change or drop {share:.0%} of the policy's last {n} "
                     f"rows ({self._bad} clamped or stale in {self.window_ns / 1e9:g} s)",
                     {"share": round(share, 4), "ticks": n, "flagged": self._bad})


@dataclass(frozen=True)
class DriftBaseline:
    """Tracking error (rad, largest joint) on runs known to be good: mean, standard deviation, how many ticks."""

    mean: float
    std: float
    n: int

    def __post_init__(self) -> None:
        _positive(self.mean, "baseline mean", zero=True)
        _positive(self.std, "baseline std", zero=True)
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n < 2:
            raise ValueError(f"a baseline needs at least 2 ticks, got n={self.n!r}")


class DriftAlarm(Monitor):
    name = "drift"

    def __init__(self, *, baseline: DriftBaseline | None = None, learn_ticks: int | None = None, z: float = 4.0,
                 hold_s: float = 1.0, alpha: float = 0.05, floor: float = 1e-3):
        if (baseline is None) == (learn_ticks is None):
            raise ValueError("a drift alarm needs exactly one of a baseline (from good runs) or learn_ticks (learn "
                             "it from the first policy ticks it sees)")
        if baseline is not None and not isinstance(baseline, DriftBaseline):
            raise ValueError("baseline must be a DriftBaseline")
        if learn_ticks is not None and (isinstance(learn_ticks, bool) or not isinstance(learn_ticks, int)
                                        or learn_ticks < 2):
            raise ValueError(f"learn_ticks must be a whole number >= 2, got {learn_ticks!r}")
        self.z, self.floor = _positive(z, "z"), _positive(floor, "floor")
        self.hold_ns = round(_positive(hold_s, "hold_s", zero=True) * 1e9)
        a = _positive(alpha, "alpha")
        if a > 1:
            raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
        self.alpha, self.learn_ticks = a, learn_ticks
        self.baseline = baseline
        self._n, self._mean, self._m2 = 0, 0.0, 0.0  # Welford, while learning
        self._ewma = baseline.mean if baseline is not None else 0.0
        self._prev: np.ndarray | None = None
        self._over_since: int | None = None
        self._armed = True
        self._last_t: int | None = None

    def episode_reset(self) -> None:
        self._prev = None  # the baseline and the smoothed error carry across episodes; a pose from before does not
        self._over_since = None

    @property
    def bar(self) -> float | None:
        b = self.baseline
        return None if b is None else b.mean + self.z * max(b.std, self.floor)

    def on_tick(self, tick: Tick) -> Alert | None:
        t = int(tick.t_ns)
        if self._last_t is not None and t < self._last_t:
            raise MonitorFault(f"tick time went back from {self._last_t} to {t}")
        self._last_t = t
        prev, self._prev = self._prev, tick.applied
        if not tick.policy_drives or prev is None or tick.measured is None or len(prev) != len(tick.measured):
            self._over_since = None
            return None
        e = float(np.max(np.abs(tick.measured - prev)))
        if self.baseline is None:
            self._n += 1
            d = e - self._mean
            self._mean += d / self._n
            self._m2 += d * (e - self._mean)
            if self._n >= self.learn_ticks:
                self.baseline = DriftBaseline(self._mean, math.sqrt(self._m2 / (self._n - 1)), self._n)
                self._ewma = self._mean
            return None
        self._ewma += self.alpha * (e - self._ewma)
        bar = self.bar
        if self._ewma <= bar:
            self._over_since = None
            if self._ewma < self.baseline.mean + self.z * max(self.baseline.std, self.floor) / 2:
                self._armed = True
            return None
        if self._over_since is None:
            self._over_since = t
        if not self._armed or t - self._over_since < self.hold_ns:
            return None
        self._armed = False
        return Alert("drift", "warn", t, f"the arm tracks its commands worse than on good runs: smoothed error "
                     f"{self._ewma:.4f} rad against a baseline of {self.baseline.mean:.4f} (bar {bar:.4f}) for "
                     f"{(t - self._over_since) / 1e9:.2f} s",
                     {"ewma": round(self._ewma, 6), "bar": round(bar, 6), "baseline_mean": self.baseline.mean,
                      "baseline_std": self.baseline.std, "baseline_n": self.baseline.n})


def drift_baseline(paths: Sequence[Any], arm: str) -> DriftBaseline:
    """The tracking error baseline of ``arm`` from recorded sessions (runs known to be good): every autonomous policy
    tick's measured joints against the applied command before it, as ``DriftAlarm`` measures it live."""
    from rplat.data.loader import read_tracks

    errs: list[float] = []
    for p in paths:
        a = read_tracks(p).arms.get(arm)
        if a is None or a.applied is None or a.state is None:
            raise ValueError(f"{p}: no applied actions and joint states for arm {arm!r}")
        for i in range(1, len(a.phase)):
            if a.phase[i] == a.phase[i - 1] == "autonomous":
                d = np.abs(np.asarray(a.state[i]) - np.asarray(a.applied[i - 1]))
                if np.isfinite(d).all():
                    errs.append(float(d.max()))
    if len(errs) < 2:
        raise ValueError(f"fewer than 2 autonomous ticks of arm {arm!r} in {len(paths)} sessions: no baseline")
    a = np.asarray(errs)
    return DriftBaseline(float(a.mean()), float(a.std(ddof=1)), len(errs))


def default_monitors(done: Callable[[], bool] | None = None, *, drift_learn_ticks: int = 100) -> list[Monitor]:
    """The three monitors with their default settings."""
    return [StuckMonitor(done=done), FailingMonitor(), DriftAlarm(learn_ticks=drift_learn_ticks)]


# ---------------------------------------------------------------- feeding them from the loop's records


class MonitorTap:
    """Stands in for the session writer of a control loop: every call goes to ``raw`` unchanged, and each control
    step of ``arm`` also runs ``monitors`` (``Tick`` from that step's commanded and applied actions and the latest
    joint reading). Alerts go to ``on_alert`` (it must return at once). Nothing here raises into the loop: a monitor
    that raises becomes a ``monitor_fault`` alert. ``costs_ns``: the monitors' cost of each tick, newest last."""

    def __init__(self, raw: Any, monitors: Sequence[Monitor], arm: str, on_alert: Callable[[Alert], None],
                 *, keep_costs: int = 100_000):
        names = [m.name for m in monitors]
        if not monitors or len(set(names)) != len(names) or not set(names) <= set(MONITORS):
            raise ValueError(f"monitors must be one each of {list(MONITORS[:3])}, got {names}")
        self._raw, self.monitors, self.arm, self.on_alert = raw, list(monitors), arm, on_alert
        self.episode_id: str | None = None
        self._measured: np.ndarray | None = None
        self._commanded: np.ndarray | None = None
        self._applied: np.ndarray | None = None
        self.costs_ns: deque[int] = deque(maxlen=keep_costs)
        self.alerts: list[Alert] = []
        self._faulted: set[str] = set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)

    # ------------------------------------------------------------ writer calls that carry what the monitors read

    def begin_episode(self, episode_id: str, **kw: Any) -> Any:
        out = self._raw.begin_episode(episode_id, **kw)
        self.episode_id = episode_id
        self._commanded = self._applied = None
        for m in self.monitors:
            self._guard(m, m.episode_reset)
        return out

    def end_episode(self, *a: Any, **kw: Any) -> Any:
        out = self._raw.end_episode(*a, **kw)
        self.episode_id = None
        return out

    def joint_states(self, role: str, t_ns: int, values: Any, **kw: Any) -> Any:
        out = self._raw.joint_states(role, t_ns, values, **kw)
        if role == self.arm:
            self._measured = self._keep(values)
        return out

    def action_commanded(self, role: str, t_ns: int, values: Any, **kw: Any) -> Any:
        out = self._raw.action_commanded(role, t_ns, values, **kw)
        if role == self.arm:
            self._commanded = self._keep(values)
        return out

    def action_applied(self, role: str, t_ns: int, values: Any, **kw: Any) -> Any:
        out = self._raw.action_applied(role, t_ns, values, **kw)
        if role == self.arm:
            self._applied = self._keep(values)
        return out

    def control_step(self, role: str, t_ns: int, step: int, **kw: Any) -> Any:
        out = self._raw.control_step(role, t_ns, step, **kw)
        if role == self.arm:
            self._tick(t_ns, kw)
            self._applied = None  # each step's applied action is its own: a tick with none has none
        return out

    # ------------------------------------------------------------ the monitors

    @staticmethod
    def _keep(values: Any) -> np.ndarray | None:
        try:
            return np.asarray(values, dtype=float)
        except (TypeError, ValueError):
            return np.full(1, np.nan)  # unreadable: the monitors refuse it by name on the next tick

    def _tick(self, t_ns: int, kw: Mapping[str, Any]) -> None:
        t0 = time.perf_counter_ns()
        try:
            n = None if self._commanded is None else len(self._commanded)
            tick = Tick(int(t_ns),
                        None if self._measured is None else _joints(self._measured, n, "the joint reading"),
                        _joints(self._commanded, None, "the commanded action") if self._commanded is not None
                        else np.zeros(0),
                        None if self._applied is None else _joints(self._applied, n, "the applied action"),
                        str(kw.get("control_source", "")), str(kw.get("takeover_phase", "")),
                        tuple(kw.get("flags") or ()))
        except Exception as e:  # noqa: BLE001 (an unreadable tick is a fault every monitor shares)
            self._fault("tap", e, int(t_ns))
            tick = None
        if tick is not None:
            for m in self.monitors:
                try:
                    a = m.on_tick(tick)
                except Exception as e:  # noqa: BLE001 (never into the loop: a fault alert instead)
                    self._fault(m.name, e, tick.t_ns)
                    continue
                if a is not None:
                    self._send(Alert(a.monitor, a.severity, a.t_ns, a.cause, a.detail, self.episode_id, self.arm))
        self.costs_ns.append(time.perf_counter_ns() - t0)

    def _guard(self, m: Monitor, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            self._fault(m.name, e, 0)

    def _fault(self, who: str, e: BaseException, t_ns: int) -> None:
        key = f"{who}:{type(e).__name__}"
        if key in self._faulted:
            return  # one alert per kind of fault: a broken monitor stays reported, not repeated every tick
        self._faulted.add(key)
        self._send(Alert("monitor_fault", "error", t_ns, f"monitor {who} could not read a tick: "
                         f"{type(e).__name__}: {e}", {"monitor": who}, self.episode_id, self.arm))

    def _send(self, a: Alert) -> None:
        self.alerts.append(a)
        try:
            self.on_alert(a)
        except Exception:  # noqa: BLE001 (the alert stays in self.alerts; the runner checks it at the end)
            pass
