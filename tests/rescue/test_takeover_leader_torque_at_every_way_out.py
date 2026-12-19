"""Leader torque comes back on at every way out while the person drives (CHI-1409).

The person holds the leader with its torque off (``correcting``). Whatever ends the take from there (a stop, a stop
signal, a stop from another thread, an interrupt, a loop-side fault, the episode's end) leaves System 0 latched or
stopped, and before this it refused torque on, so a real leader with no hand on it fell. System 0 now takes torque on
latched or stopped (ADR 0022): every way out writes it once, and the take's last record names it."""

import os
import signal
import threading

import pytest
from takeover_kit import ScriptedOperator, rig, watch_torque

from rplat import stop_signals
from rplat.safety import StopLatched
from rplat.station.executor import PolicyError
from rplat.station.loop import RecordingFailed, Stopped

TORQUE = "torque_leader"  # the leader's torque write, named as a string: only System 0 calls it (tests/rules)


def in_correcting(r, n=3):
    """True from the ``n``-th time it is asked while the machine is in ``correcting``."""
    seen = {"n": 0}

    def now():
        if r.machine.state == "correcting":
            seen["n"] += 1
        return seen["n"] >= n

    return now


def on_read(r, fn):
    """``fn()`` once, inside the leader reading of the third correcting tick (the tick is running)."""
    real, when, done = r.device.read, in_correcting(r), []

    def read():
        if when() and not done:
            done.append(1)
            fn()
        return real()

    r.device.read = read


def on_robot(r, name, error):
    """The loop's ``robot.<name>`` raises ``error`` from the third correcting call on (the loop side, not a tick)."""
    real, when = getattr(r.robot, name), in_correcting(r)

    def call(*a, **kw):
        if when():
            raise error
        return real(*a, **kw)

    setattr(r.robot, name, call)


def stop_from_another_thread(r):
    th = threading.Thread(target=r.s0.hold, args=("operator stop from the console thread",))
    th.start()
    th.join(2.0)


def raise_(e):
    raise e


def recording_fails(r):
    real, when = r.writer.control_step, in_correcting(r)

    def control_step(*a, **kw):
        if when():
            raise OSError("disk full")
        return real(*a, **kw)

    r.writer.control_step = control_step


def policy_worker_dies(r):
    inner = r.loop.executor._inner
    real, when = inner.check, in_correcting(r)

    def check():
        if when():
            raise PolicyError("the policy worker stopped")
        return real()

    inner.check = check


WAYS = {
    # way out: (set it up, what the run raises, the take's last record)
    "operator_stop": (lambda r: on_read(r, lambda: r.s0.hold("operator stop")), Stopped, "ended"),
    # the tick itself raises the stop: ``_fault`` holds first, then torque on, then records stopped
    "stop_in_the_tick": (
        lambda r: on_read(r, lambda: (r.s0.hold("stop"), raise_(StopLatched("stop")))),
        Stopped,
        "stopped",
    ),
    "stop_from_another_thread": (lambda r: on_read(r, lambda: stop_from_another_thread(r)), Stopped, "ended"),
    # the handler latches at once; its interrupt lands in the tick or in the loop's next held write
    "stop_signal": (
        lambda r: on_read(r, lambda: os.kill(os.getpid(), signal.SIGINT)),
        KeyboardInterrupt,
        ("stopped", "ended"),
    ),
    "keyboard_interrupt": (lambda r: on_read(r, lambda: raise_(KeyboardInterrupt())), KeyboardInterrupt, "stopped"),
    "interrupt_in_the_loop": (lambda r: on_robot(r, "observe", KeyboardInterrupt()), KeyboardInterrupt, "ended"),
    "robot_observe_failure": (lambda r: on_robot(r, "observe", OSError("arm bus gone")), OSError, "ended"),
    "tick_write_error": (lambda r: on_robot(r, "act", OSError("arm bus gone mid write")), OSError, "ended"),
    "recording_failed": (recording_fails, RecordingFailed, "ended"),
    "dead_policy_worker": (policy_worker_dies, PolicyError, "ended"),
    "episode_end": (lambda r: None, None, "ended"),
}


@pytest.mark.parametrize("way", list(WAYS))
def test_every_way_out_while_the_person_drives_turns_leader_torque_back_on(tmp_path, monkeypatch, way):
    setup, raised, last = WAYS[way]
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=3.0 if way == "episode_end" else 6.0)
    seen = watch_torque(r, monkeypatch)
    setup(r)
    with stop_signals.watching() if way == "stop_signal" else _nothing():
        if raised is None:
            assert r.run()[0].end_reason == "finished"
        else:
            with pytest.raises(raised):
                r.run()
    assert "correcting" in [e["to"] for e in r.machine.log]  # the person had it, torque off
    assert seen["writes"] == [True, False, True]  # on at the start, off at release, on once at the way out
    to, word, real = seen["at"][-1]
    assert to in (last if isinstance(last, tuple) else (last,)) and (word, real) == ("on", True)  # names it
    assert r.device.torque is True and not r.s0.armed
    assert r.s0.latched is (way != "episode_end")  # torque on changed nothing else: a stop stays a stop
    assert not r.machine.unended or way == "recording_failed"  # a failed recording cannot hold the take's end


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_a_torque_on_that_fails_at_the_way_out_is_in_the_session_file(tmp_path, monkeypatch):
    """The episode ends while the person drives and the torque on there fails: System 0 holds on it and its
    ``leader_torque_failed`` event reaches the session file through the loop; the ended record says unknown."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=3.0)
    seen = watch_torque(r, monkeypatch)
    real = getattr(r.device, TORQUE)

    def torque(on):
        if len(seen["writes"]) >= 3:  # the way out's torque on (the first two: on at the start, off at release)
            raise OSError("leader bus gone")
        return real(on)

    setattr(r.device, TORQUE, torque)
    assert r.run()[0].end_reason == "finished"
    assert seen["writes"] == [True, False, True] and seen["at"][-1][:2] == ("ended", "unknown")
    assert r.s0.latched and r.s0.latch.reason.startswith("leader torque failed: OSError")
    failed = [e["data"] for e in r.read().events() if e["type"] == "leader_torque_failed"]
    assert len(failed) == 1 and failed[0]["on"] is True and "leader bus gone" in failed[0]["reason"], failed


def test_an_interrupt_while_the_loop_waits_for_the_stop_event_still_ends_the_take(tmp_path, monkeypatch):
    """CHI-1449: a stop while the person drives, then a second Ctrl-C while the loop waits for the stop event to be
    told (``_tell_stop(wait=True)``). The episode still finishes: the take ends in the file and leader torque goes
    back on, and the interrupt is raised after that."""
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 99.0), episode_s=6.0)
    seen = watch_torque(r, monkeypatch)
    on_read(r, lambda: r.s0.hold("operator stop"))
    real = r.loop._tell_stop

    def tell_stop(wait=False):
        if wait:
            raise KeyboardInterrupt()
        return real(wait)

    r.loop._tell_stop = tell_stop
    with pytest.raises(KeyboardInterrupt):
        r.run()
    assert "correcting" in [e["to"] for e in r.machine.log]
    assert seen["writes"] == [True, False, True] and seen["at"][-1] == ("ended", "on", True)
    assert r.device.torque is True and r.s0.latched and not r.s0.armed and not r.machine.unended
