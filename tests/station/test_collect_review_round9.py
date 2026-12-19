"""A07 round 9 review: a stop that came in under a scope ends arming under that scope (R3).

A stop signal latched only the System 0s that existed as its hooks were walked. On the off-main path the main thread
sits in ``join`` with the stop signals blocked, so nothing ends its scope: a System 0 built after the walk (the
episode thread building its rig) armed under the same handler and moved, 51 arm writes in a 1 s episode, latched only
when the scope ended. Now the latch path stores the handler's number as stopped before it walks the hooks (one store,
no lock, no I/O); ``covered`` is False for it, so a System 0 arming under it latches itself, and ``stop_path`` names
why, so an episode off the main thread refuses before it arms. A new scope arms again.

Each test failed on fbaa1c2 unless its docstring says it is a guard.
"""

import os
import signal
import threading
import time

import numpy as np
import pytest
import test_collect_review_round7 as round7
from collect_kit import LATCH_MS

from rplat import stop_signals
from rplat.adapters.robot.sim6 import HOME
from rplat.safety import StopLatched, reset_stations
from rplat.schema import InitialCondition, new_id

IC = InitialCondition(seed=0, arm_start={"follower": list(HOME)})


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def term_noted():
    """SIGTERM's own handler only notes it: the main thread goes on, as one waiting in ``join`` would."""
    got = []
    old = signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
    yield got
    signal.signal(signal.SIGTERM, old)


class _Walked:
    """A stop hook registered last: it runs once the stop's walk of every hook before it is done."""

    def __init__(self) -> None:
        self.ev = threading.Event()
        stop_signals.on_stop_signal(self.hook)

    def hook(self, name):
        self.ev.set()
        return None


def _older_armed():
    """An armed, idle System 0 at another station: the stop's walk latches it."""
    s0, robot = round7._fake_s0(new_id("sta"))
    s0.start()
    return s0


@pytest.mark.parametrize("older", [False, True], ids=["no_system0_at_the_stop", "an_older_system0_at_the_stop"])
def test_an_off_main_episode_built_after_a_stop_in_the_scope_never_arms(tmp_path, term_noted, older):
    """The live lane's repro (r9_prestop_offmain.py): the main thread holds the scope and waits in ``join``; SIGTERM
    comes and the stop thread walks its hooks; the episode thread then builds its rig and runs a teleop episode. It
    refuses before it arms: no arm write, its System 0 never armed."""
    old = _older_armed() if older else None
    walked = _Walked()
    box, out = {}, {}

    def worker():
        assert walked.ev.wait(30)
        rig = round7._rig(tmp_path, "built_after", episode_s=1.0)
        out["rig"] = rig
        round7._run(rig, box, "off")
        out["armed_ever"] = any(e["type"] == "motion_started" for e in rig.s0.events)

    th = threading.Thread(target=worker, name="episode")
    try:
        with stop_signals.watching():
            th.start()
            os.kill(os.getpid(), signal.SIGTERM)
            th.join(60)
    finally:
        rig = out.get("rig")
        if rig is not None:
            round7._close(rig)
        if old is not None:
            old.stop()
    assert term_noted == [signal.SIGTERM]
    assert old is None or old.latched
    assert rig is not None
    assert rig.s0.arm_writes == 0, f"{rig.s0.arm_writes} arm writes after the stop signal"
    assert out["armed_ever"] is False
    assert box["off"] == "NoStopPath", box
    assert "a stop signal came in under this stop handler" in box["off_msg"]


@pytest.mark.parametrize("older", [False, True], ids=["no_system0_at_the_stop", "an_older_system0_at_the_stop"])
def test_a_system0_made_after_a_stop_in_the_scope_latches_itself_as_it_arms(term_noted, older):
    """probe_r9.py's snapshot phase: under the main thread's scope a thread sends SIGTERM, waits for the walk (and for
    the older System 0 to latch), then makes a System 0 and starts it. ``start`` latches it and raises; the arm does
    not move."""
    old = _older_armed() if older else None
    walked = _Walked()
    out = {}

    def killer():
        os.kill(os.getpid(), signal.SIGTERM)
        assert walked.ev.wait(30)
        out["old_latched"] = None if old is None else old.latched
        s0, robot = round7._fake_s0(new_id("sta"))
        out["s0"] = s0
        q = float(robot.q[0])
        try:
            s0.start()
            target = np.asarray(robot.observe().joints, dtype=float)
            target[0] += 0.4
            s0.command(target)
            out["start"] = "armed and moved"
        except StopLatched as e:
            out["start"] = f"StopLatched: {e}"
        out["delta"] = abs(float(robot.q[0]) - q)

    th = threading.Thread(target=killer, name="killer")
    try:
        with stop_signals.watching():
            th.start()
            th.join(30)
    finally:
        if "s0" in out:
            out["s0"].stop()
        if old is not None:
            old.stop()
    assert out["old_latched"] in (None, True)
    assert out["start"].startswith("StopLatched"), out
    s0 = out["s0"]
    assert s0.latched and not s0.armed and s0.arm_writes == 0
    assert out["delta"] == 0.0
    sets = [e for e in s0.events if e["type"] == "stop_latch_set"]
    assert [e["by"] for e in sets] == ["system0"]
    assert "a stop signal came in under it" in sets[0]["reason"]


def test_a_system0_made_while_the_stop_walks_its_hooks_latches_itself_as_it_arms(term_noted):
    """The check then act between the latch path and ``start``: the stop thread is held inside its walk (after it read
    the hooks); meanwhile another thread makes a System 0 (registered too late for this walk) and starts it. It sees
    the stopped number as it arms and latches itself."""
    in_walk, go = threading.Event(), threading.Event()

    class _Held:
        def hook(self, name):
            if threading.current_thread().name == "rplat-stop-signals" and not in_walk.is_set():
                in_walk.set()
                go.wait(30)
            return None

    held = _Held()
    stop_signals.on_stop_signal(held.hook)
    out = {}

    def maker():
        try:
            assert in_walk.wait(30)
            s0, _ = round7._fake_s0(new_id("sta"))
            out["s0"] = s0
            s0.start()
            out["start"] = "armed"
        except StopLatched:
            out["start"] = "StopLatched"
        finally:
            go.set()

    th = threading.Thread(target=maker, name="maker")
    try:
        with stop_signals.watching():
            th.start()
            os.kill(os.getpid(), signal.SIGTERM)
            th.join(30)
    finally:
        go.set()
        if "s0" in out:
            out["s0"].stop()
    assert out["start"] == "StopLatched", out
    assert out["s0"].latched and not out["s0"].armed and out["s0"].arm_writes == 0


def test_a_stop_landing_as_the_handler_goes_in_counts_against_the_new_scope(term_noted, monkeypatch):
    """The same rule at the scope's start: SIGTERM lands on our handler right after it is put in place, before the
    scope is marked in place. It counts against the scope being entered, so nothing arms in that scope."""
    real = signal.signal

    def install(s, h):
        prev = real(s, h)
        if s == signal.SIGTERM and h is stop_signals._handler:
            signal.raise_signal(signal.SIGTERM)  # lands on our handler, on this (the main) thread
        return prev

    monkeypatch.setattr(signal, "signal", install)
    s0, robot = round7._fake_s0(new_id("sta"))  # made before the scope: the stop's walk latches it
    try:
        with stop_signals.watching():
            monkeypatch.undo()
            assert s0.latched
            later, _ = round7._fake_s0(new_id("sta"))  # made after the stop, in the same scope
            with pytest.raises(StopLatched):
                later.start()
            assert later.latched and not later.armed
            assert stop_signals.stop_path() is not None
    finally:
        monkeypatch.undo()
    assert term_noted == [signal.SIGTERM]


def test_a_new_scope_after_a_stopped_one_arms_and_runs_an_off_main_episode(tmp_path, term_noted):
    """The stop ends arming only under its own scope: ``stop_path`` names it there (this part failed on fbaa1c2), and
    the next ``watching()`` gets a new number, so an episode off the main thread built in it arms and runs to its end
    (this part is a guard)."""
    walked = _Walked()
    with stop_signals.watching():
        os.kill(os.getpid(), signal.SIGTERM)
        assert walked.ev.wait(30)
        assert stop_signals.stop_path() is not None
    rig = round7._rig(tmp_path, "next_scope", episode_s=0.2)
    box = {}
    try:
        with stop_signals.watching():
            assert stop_signals.stop_path() is None
            th = threading.Thread(target=round7._run, args=(rig, box, "off"), name="episode")
            th.start()
            th.join(60)
    finally:
        round7._close(rig)
    assert box["off"] == "returned", box
    assert rig.s0.arm_writes > 0 and not rig.s0.latched


def test_an_armed_off_main_episode_stopped_by_a_signal_ends_as_stopped_not_as_a_lost_stop_path(tmp_path, term_noted):
    """Guard (failed on this round's first commit, c50ebbb: the round 7 timing test caught it): an episode off the main
    thread armed under the scope, SIGTERM at an arm write. Its next tick finds the scope stopped; the episode ends as
    ``Stopped`` with the signal's reason, as before, not ``NoStopPath``, and no write follows the latch."""
    rig = round7._rig(tmp_path, "off", episode_s=1.0)
    stuck, release = threading.Event(), threading.Event()
    seen = {}

    def before():
        if rig.s0.armed and not stuck.is_set():
            seen["writes"] = rig.s0.arm_writes
            stuck.set()
            assert release.wait(30)

    round7._on_write(rig.robot, before)
    box = {}
    try:
        with stop_signals.watching():
            th = threading.Thread(target=round7._run, args=(rig, box, "off"), name="episode")
            th.start()
            assert stuck.wait(30)
            os.kill(os.getpid(), signal.SIGTERM)
            end = time.monotonic() + 5.0
            while not rig.s0.latched and time.monotonic() < end:
                time.sleep(0.001)
            release.set()
            th.join(60)
    finally:
        release.set()
        round7._close(rig)
    assert box["off"] == "Stopped", box
    assert "operator stop: SIGTERM" in box["off_msg"]
    assert rig.s0.arm_writes == seen["writes"]
    assert term_noted == [signal.SIGTERM]


def test_a_stop_during_a_main_thread_episode_still_latches_first_and_raises_its_interrupt(tmp_path):
    """Guard: the main thread path is unchanged. An episode on the main thread, SIGINT from another thread at an arm
    write: System 0 latched by the signal within the bound, no write after it, the interrupt raised on the main
    thread."""
    rig = round7._rig(tmp_path, "main", episode_s=1.0)
    seen = {}

    def before():
        if rig.s0.armed and rig.s0.arm_writes == 5 and "t_kill" not in seen:
            seen["writes"] = rig.s0.arm_writes
            seen["t_kill"] = time.monotonic_ns()
            threading.Thread(target=os.kill, args=(os.getpid(), signal.SIGINT)).start()
            end = time.monotonic() + 1.0
            while not rig.s0.latched and time.monotonic() < end:
                pass

    round7._on_write(rig.robot, before)
    try:
        with pytest.raises(KeyboardInterrupt):
            rig.loop.run_episode(IC)
    finally:
        round7._close(rig)
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert [e["by"] for e in sets] == ["signal"]
    ms = (sets[0]["t_ns"] - seen["t_kill"]) / 1e6
    print(f"\nSIGINT to a main thread episode, load average {os.getloadavg()[0]:.2f}: latch after {ms:.3f} ms")
    assert ms < LATCH_MS
    assert rig.s0.arm_writes == seen["writes"]
