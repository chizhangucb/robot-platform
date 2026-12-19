"""S1 (CHI-1069 item 1, CHI-1010 item 1): System 0 armed outside the control loop goes through its stop scope.

``rplat.safety.proof`` and the sim generator (``adapters/data_source/sim_generator.py``) armed System 0 themselves,
with no stop handler in place: a Ctrl-C raised its interrupt with the latch never set (the rollout's ``finally`` then
stopped System 0 normally), a SIGTERM ended the process, off the main thread they armed with no stop path at all, and
a generator stayed armed across each ``yield`` while its caller ran. Now both arm through ``stop_signals.armed``, the
control loop's contract: latch first, hold on any exception, off the main thread only under a main thread scope,
one episode at a time. Each test failed on db4f7c8 unless its docstring says it is a guard.
"""

import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

import rplat.safety.proof as proof
import rplat.safety.system0 as s0mod
from rplat import assets, stop_signals
from rplat.adapters.data_source import sim_generator as sg
from rplat.adapters.robot.sim6 import ASSET, HOME

KILL_AT = 5  # the command a stop signal comes in on
ACTIONS = [list(HOME)] * 20


def _spy(monkeypatch, where, sig=None):
    """Every System 0 the code under test builds, and a stop signal sent to this process on its ``KILL_AT``th
    command, before that command reaches System 0: the stop thread latches within the wait (as the round 5 sweep
    waits), then the main thread's handler runs in the spin. With no stop handler in place the interrupt is raised
    in the wait, the latch never set."""
    made = []

    class Spy(s0mod.System0):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = 0
            made.append(self)

        def command(self, target, **kw):
            self.calls += 1
            if sig is not None and self.calls == KILL_AT:
                os.kill(os.getpid(), sig)
                end = time.monotonic() + 1.0
                while not self.latched and time.monotonic() < end:
                    pass
                for _ in range(100_000):  # bytecodes: the main thread's handler runs here
                    pass
            return super().command(target, **kw)

    monkeypatch.setattr(where, "System0", Spy)
    return made


def test_a_ctrl_c_during_a_sim_replay_latches_system0_before_the_interrupt_and_holds(monkeypatch):
    made = _spy(monkeypatch, s0mod, signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        sg.replay_actions({"seed": 0}, ACTIONS)
    (s0,) = made
    assert s0.latched and s0.latch.reason == "operator stop: SIGINT"
    assert not s0.armed and s0.holds
    assert s0.arm_writes == KILL_AT - 1  # nothing reached the arm after the latch


def test_a_ctrl_c_during_the_system0_proof_latches_before_the_interrupt(monkeypatch):
    made = _spy(monkeypatch, proof, signal.SIGINT)
    with pytest.raises(KeyboardInterrupt):
        proof.live(hz=200.0, ticks=40, watchdog_s=0.5)
    (s0,) = made
    assert s0.latched and s0.latch.reason == "operator stop: SIGINT"
    assert not s0.armed and s0.arm_writes == KILL_AT - 1


def test_the_rollout_generator_is_never_armed_while_its_caller_runs(monkeypatch):
    made = _spy(monkeypatch, s0mod)
    seen = []
    for rolled in sg.iter_rollouts([0, 1, 2], steps=6):
        seen.append((rolled.seed, made[0].armed, stop_signals.cover()))
    assert [s for s, _, _ in seen] == [0, 1, 2]
    assert [a for _, a, _ in seen] == [False] * 3  # stopped before each yield
    assert [c for _, _, c in seen] == [None] * 3  # and its stop scope ended there: none spans a yield
    assert made[0].counts["commands"] == 18 and not made[0].latched


def _off_main(fn):
    box = {}

    def run():
        try:
            box["result"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = type(e).__name__
            box["message"] = str(e)

    th = threading.Thread(target=run)
    th.start()
    th.join(120)
    return box


@pytest.mark.parametrize("what", ["replay", "rollouts", "recorded_start", "proof"])
def test_off_the_main_thread_with_no_stop_path_nothing_arms(monkeypatch, what):
    where = proof if what == "proof" else s0mod
    made = _spy(monkeypatch, where)
    run = {
        "replay": lambda: sg.replay_actions({"seed": 0}, ACTIONS),
        "rollouts": lambda: list(sg.iter_rollouts([0], steps=6)),
        "recorded_start": lambda: sg.recorded_start({"seed": 0}, asset_pins={ASSET: assets.pins().get(ASSET)}),
        "proof": lambda: proof.live(hz=200.0, ticks=10, watchdog_s=0.5),
    }[what]
    box = _off_main(run)
    assert box.get("error") == "NoStopPath", box
    assert "no stop handler is in place" in box["message"]
    assert made and all(s.arm_writes == 0 and not s.armed and s.counts["commands"] == 0 for s in made)


def test_off_the_main_thread_under_a_main_thread_scope_a_replay_runs():
    """Guard: with the main thread's scope open (the stop thread taking the signals), an off-main replay arms and
    runs, and is stopped normally at its end."""
    with stop_signals.watching():
        box = _off_main(lambda: sg.replay_actions({"seed": 0}, ACTIONS[:6]))
    assert "error" not in box, box
    assert len(box["result"].frames) == 6


SIGTERM_SCRIPT = textwrap.dedent("""
    import json, os, signal, sys, time
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # as from a shell, whatever the test process inherited
    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    import rplat.safety.system0 as s0mod
    from rplat import assets, stop_signals
    from rplat.adapters.data_source import sim_generator as sg
    from rplat.adapters.robot.sim6 import HOME
    made = []

    class Spy(s0mod.System0):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = 0
            made.append(self)

        def command(self, target, **kw):
            self.calls += 1
            if self.calls == 5:
                os.kill(os.getpid(), signal.SIGTERM)
                end = time.monotonic() + 1.0
                while not self.latched and time.monotonic() < end:
                    pass
                for _ in range(100_000):
                    pass
            return super().command(target, **kw)

    s0mod.System0 = Spy
    out = {}
    try:
        sg.replay_actions({"seed": 0}, [list(HOME)] * 20)
        out["ended"] = "returned"
    except BaseException as e:
        out["ended"] = type(e).__name__
        out["exit_code"] = stop_signals.exit_code(e)
    s0 = made[0]
    out.update(latched=s0.latched, reason=s0.latch.reason, armed=s0.armed, writes=s0.arm_writes)
    print(json.dumps(out))
""")


def test_sigterm_during_a_sim_replay_latches_and_ends_it_like_a_ctrl_c():
    """SIGTERM at its default action, no ``as_interrupt``: latched first, then the replay ends with ``Terminated``
    (an interrupt) and the process goes on to report it. Before, the process was killed with nothing latched."""
    r = subprocess.run(
        [sys.executable, "-c", SIGTERM_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {
        "ended": "Terminated",
        "exit_code": 128 + signal.SIGTERM,
        "latched": True,
        "reason": "operator stop: SIGTERM",
        "armed": False,
        "writes": 4,
    }, out


def test_a_held_block_alone_keeps_sigterm_default_action():
    """Guard: only a ``watching`` scope (an armed run) turns SIGTERM into an interrupt; a held block on its own keeps
    the default action, as before (tests/station/test_collect_review_round4.py proves the order)."""
    script = textwrap.dedent("""
        import os, signal
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        from rplat import assets, stop_signals
        with stop_signals.held():
            os.kill(os.getpid(), signal.SIGTERM)
        print("survived")
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == -signal.SIGTERM and "survived" not in r.stdout


WINDOW_SCRIPT = textwrap.dedent("""
    import json, signal, sys
    sig = getattr(signal, sys.argv[1])
    signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    from rplat import stop_signals
    from rplat.safety.proof import fake_station
    real, shot = stop_signals._hand_to_taker, []

    def window():  # the handler is in place, the stop thread not yet told: the last step of putting it in
        if not shot:
            shot.append(True)
            signal.raise_signal(sig)
        real()

    stop_signals._hand_to_taker = window
    robot, s0 = fake_station(2.0)
    out = {}
    try:
        with stop_signals.armed(s0, what="probe"):
            s0.command(robot.observe().joints)
        out["ended"] = "returned"
    except BaseException as e:
        out["ended"] = type(e).__name__
        out["exit_code"] = stop_signals.exit_code(e)
    out.update(shot=bool(shot), latched=s0.latched, armed=s0.armed, writes=s0.arm_writes)
    print(json.dumps(out))
""")


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP"])
def test_sigterm_while_the_scope_puts_its_handler_in_ends_the_run_like_a_ctrl_c(sig):
    """A SIGTERM or SIGHUP that lands once the scope's handler is in, before the scope is done going in: latched,
    nothing armed, and the run ends with ``Terminated``. Before, the scope took it for the default action and the
    process was killed on the way in."""
    r = subprocess.run(
        [sys.executable, "-c", WINDOW_SCRIPT, sig],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {
        "ended": "Terminated",
        "exit_code": 128 + getattr(signal, sig),
        "shot": True,
        "latched": True,
        "armed": False,
        "writes": 0,
    }, out


FINALIZER_SCRIPT = textwrap.dedent("""
    import gc, json, os, signal, time
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    from rplat import stop_signals
    from rplat.safety.proof import fake_station

    def busy(s):
        t = time.perf_counter()
        while time.perf_counter() - t < s:
            pass

    class F:
        def __del__(self):  # the handler runs here: Python drops what a finalizer raises ("Exception ignored")
            os.kill(os.getpid(), signal.SIGTERM)
            busy(0.05)

    robot, s0 = fake_station(2.0)
    out = {"body_ran_on": False}
    try:
        with stop_signals.armed(s0, what="probe"):
            F()
            busy(0.2)
            out["body_ran_on"] = True
        out["ended"] = "returned"
    except BaseException as e:
        out["ended"] = type(e).__name__
        out["exit_code"] = stop_signals.exit_code(e)
    out.update(latched=s0.latched, armed=s0.armed)
    print(json.dumps(out))
""")


def test_a_sigterm_dropped_inside_a_finalizer_still_ends_the_run_at_the_scope_end():
    """Round 1: the converted SIGTERM raised inside a ``__del__`` (or rplat's own weakref hooks) was dropped by
    Python, so the scope ended normally and the process lived on with rc 0 (main: killed, 143). The latch held;
    now the scope's end raises ``Terminated`` again. Failed on 1744f71."""
    r = subprocess.run(
        [sys.executable, "-c", FINALIZER_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {
        "body_ran_on": True,
        "ended": "Terminated",
        "exit_code": 128 + signal.SIGTERM,
        "latched": True,
        "armed": False,
    }, out


AS_INTERRUPT_FINALIZER_SCRIPT = FINALIZER_SCRIPT.replace(
    'with stop_signals.armed(s0, what="probe"):',
    'with stop_signals.as_interrupt(), stop_signals.armed(s0, what="probe"):',
)


def test_under_as_interrupt_a_sigterm_dropped_inside_a_finalizer_still_ends_the_run():
    """Round 2: ``collect``, ``round``, ``agent``, ``demo`` and the sync worker put SIGTERM on ``as_interrupt``
    first, so its handler was not the one round 1 kept: a SIGTERM inside a finalizer was still lost there (the sync
    worker kept running). Failed on 1f6072d."""
    assert AS_INTERRUPT_FINALIZER_SCRIPT != FINALIZER_SCRIPT
    r = subprocess.run(
        [sys.executable, "-c", AS_INTERRUPT_FINALIZER_SCRIPT],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).resolve().parents[2],
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out == {
        "body_ran_on": True,
        "ended": "Terminated",
        "exit_code": 128 + signal.SIGTERM,
        "latched": True,
        "armed": False,
    }, out


def test_a_library_hook_chaining_to_ours_never_loops():
    """Round 2: a library that chained its unraisable hook to the scope's wrapper and left it in place made the next
    scope save that hook as the one to report through, which led back to the wrapper: every later finalizer error
    ended in a RecursionError. Now one is reported once, plainly. Failed on 1f6072d."""
    script = textwrap.dedent("""
        import gc, io, sys
        from rplat.stop_signals import watching

        class Boom:
            def __del__(self):
                raise ValueError("plain finalizer error")

        with watching():
            prev = sys.unraisablehook
            def lib_hook(u, prev=prev):
                prev(u)
            sys.unraisablehook = lib_hook  # a library's, chained to the hook it found, never taken out
        with watching():
            Boom()
            gc.collect()
        Boom()
        gc.collect()
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "RecursionError" not in r.stderr, r.stderr[-2000:]
    assert r.stderr.count("ValueError: plain finalizer error") == 2, r.stderr[-2000:]
