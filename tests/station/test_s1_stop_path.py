"""S1 (CHI-1010 item 1, CHI-1069 item 2): the control loop's stop path outside a held write, and the frozen heap.

1. SIGTERM at its default action, sent while an episode is armed but outside any held write (the tick's wait), with
   no ``as_interrupt`` around the run (``rplat rescue run``, a library caller): the latch was set, then the default
   action killed the process and the session was never sealed. Now inside the episode's ``watching`` scope it ends
   the run like a Ctrl-C: latched first, ``Terminated`` raised, the file sealed and marked whole.
2. Episodes that overlap (one starts on a thread before another ends) never brought the frozen heap count to 0, so
   the heap stayed frozen, and growing, until none ran. Now once ``MAX_FROZEN_EPISODES`` have frozen it since its
   last thaw, the next waits, before it arms, for the running ones to end, and the heap is thawed and collected.

Each test failed on db4f7c8 unless its docstring says it is a guard.
"""

import gc
import json
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
import test_collect_review_round7 as round7

from rplat import stop_signals
from rplat.data.session import SessionReader
from rplat.safety import reset_stations
from rplat.station import loop as loop_mod

HERE = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


# ---------------------------------------------------------------- 1. SIGTERM outside a held write


SCRIPT = textwrap.dedent("""
    import json, os, signal, sys, tempfile, time
    from pathlib import Path
    sys.path[:0] = [sys.argv[1], str(Path(sys.argv[1]).parent)]
    point, at = sys.argv[2], int(sys.argv[3])
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # as from a shell, whatever the test process inherited
    signal.pthread_sigmask(signal.SIG_SETMASK, [])
    from loop_kit import rig
    from rplat import stop_signals
    from rplat.adapters.robot.sim6 import HOME
    from rplat.data.session import SessionReader
    from rplat.schema import InitialCondition

    r = rig(Path(tempfile.mkdtemp(dir=sys.argv[4])), episode_s=1.0)
    seen = {"calls": 0}
    obj, name = (r.clock, "sleep_until") if point == "tick_wait" else (r.loop.executor, "check")
    real = getattr(obj, name)

    def spy(*a, **k):
        seen["calls"] += 1
        if seen["calls"] == at:
            seen["armed"], seen["holding"] = r.s0.armed, stop_signals.holding()
            os.kill(os.getpid(), signal.SIGTERM)
            end = time.monotonic() + 1.0
            while not r.s0.latched and time.monotonic() < end:
                pass
            for _ in range(100_000):  # bytecodes: the main thread's handler runs here
                pass
        return real(*a, **k)

    setattr(obj, name, spy)
    out = {}
    try:
        r.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        out["ended"] = "returned"
    except BaseException as e:
        out["ended"] = type(e).__name__
        out["exit_code"] = stop_signals.exit_code(e)
    out.update(armed_at_signal=seen.get("armed"), holding_at_signal=seen.get("holding"), latched=r.s0.latched,
               reason=r.s0.latch.reason, armed_after=r.s0.armed)
    r.loop.close()
    out["whole"] = r.loop.mark_whole(interrupted=True)
    r.writer.close()
    rd = SessionReader(r.path)
    out["sealed"] = rd.sealed
    out["stops"] = [e["data"]["reason"] for e in rd.events() if e["type"] == "stop_latch"]
    print(json.dumps(out))
""")


@pytest.mark.parametrize(
    "point,at",
    [("tick_wait", 1), ("tick_wait", 8), ("tick_wait", 30), ("worker_check", 5)],
    ids=["first_wait", "tick_8_wait", "tick_30_wait", "worker_check"],
)
def test_sigterm_outside_a_held_write_latches_and_stops_the_episode_like_a_ctrl_c(tmp_path, point, at):
    r = subprocess.run(
        [sys.executable, "-c", SCRIPT, str(HERE), point, str(at), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert r.returncode == 0, (r.returncode, r.stderr[-3000:])
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["armed_at_signal"] is True and out["holding_at_signal"] is False, out  # armed, outside a write
    assert out == {
        **out,
        "ended": "Terminated",
        "exit_code": 143,
        "latched": True,
        "reason": "operator stop: SIGTERM",
        "armed_after": False,
        "whole": True,
        "sealed": True,
        "stops": ["operator stop: SIGTERM"],
    }, out


# ---------------------------------------------------------------- 2. the frozen heap under overlapping episodes


def _spy_freezes(monkeypatch, *rigs):
    """The control loop's freezes and thaws in order: (what, any of ``rigs`` armed)."""
    seq = []
    real = {"freeze": gc.freeze, "unfreeze": gc.unfreeze}

    def spy(name):
        def fn(*a, **k):
            if sys._getframe(1).f_globals.get("__name__") == "rplat.station.loop":
                seq.append((name, any(r.s0.armed for r in rigs)))
            return real[name](*a, **k)

        return fn

    monkeypatch.setattr(gc, "freeze", spy("freeze"))
    monkeypatch.setattr(gc, "unfreeze", spy("unfreeze"))
    return seq


def _longest_frozen_run(seq):
    run = best = 0
    for what, _ in seq:
        run = run + 1 if what == "freeze" else 0
        best = max(best, run)
    return best


def test_overlapping_episodes_thaw_the_heap_within_the_bound(tmp_path, monkeypatch):
    """A long episode on the main thread stays armed while short episodes run one after another on a thread. Before,
    every short one froze the heap again and none thawed it (the count never reached 0). Now the one past the bound
    waits, before it arms, for the long one to end, and the heap is thawed and collected first."""
    bound, shorts = 3, 5
    monkeypatch.setattr(loop_mod, "MAX_FROZEN_EPISODES", bound, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_since_thaw", 0, raising=False)
    long, short = round7._rig(tmp_path, "long"), round7._rig(tmp_path, "short")
    seq = _spy_freezes(monkeypatch, long, short)
    box, done = {}, threading.Event()

    def run_shorts():
        try:
            for i in range(shorts):
                round7._run(short, box, f"short{i}")
        finally:
            done.set()

    th = threading.Thread(target=run_shorts, name="short-episodes")

    def before():  # each of the long episode's arm writes: it stays armed until the shorts are done or one waits
        if not th.is_alive() and not done.is_set():
            th.start()
        end = time.monotonic() + 20
        while not done.is_set() and getattr(loop_mod._FrozenHeap, "_waiting", 0) == 0 and time.monotonic() < end:
            time.sleep(0.002)

    round7._on_write(long.robot, before)
    try:
        with stop_signals.watching():  # the main thread's scope: the shorts off it arm only under one
            round7._run(long, box, "long")
            th.join(60)
    finally:
        monkeypatch.undo()
        round7._close(long, short)
        gc.unfreeze()
    assert {k: v for k, v in box.items() if not k.endswith("_msg")} == {
        "long": "returned",
        **{f"short{i}": "returned" for i in range(shorts)},
    }, box
    assert [s for s in seq if s[0] == "unfreeze" and s[1]] == [], seq  # never thawed while anything was armed
    assert _longest_frozen_run(seq) <= bound, seq
    assert sum(1 for s in seq if s[0] == "freeze") == shorts + 1
    assert getattr(loop_mod._FrozenHeap, "_users", 0) == 0


def test_with_a_system0_armed_outside_any_episode_the_next_episode_does_not_wait_and_says_why(tmp_path, monkeypatch):
    """Past the bound with a System 0 armed outside any episode, the heap cannot be thawed: the episode does not wait
    for it (it is no episode), and its file says why the heap stayed frozen. Before, nothing said so."""
    monkeypatch.setattr(loop_mod, "MAX_FROZEN_EPISODES", 2, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_since_thaw", 2, raising=False)
    rig, other = round7._rig(tmp_path, "r"), round7._rig(tmp_path, "other")
    box = {}
    try:
        other.s0.start()  # armed outside any episode
        t0 = time.monotonic()
        round7._run(rig, box, "r")
        took = time.monotonic() - t0
    finally:
        other.s0.stop()
        monkeypatch.undo()
        round7._close(rig, other)
        gc.unfreeze()
    assert box == {"r": "returned"}, box
    assert took < 10, took
    events = [e for e in SessionReader(rig.path).events() if e["type"] == "heap_frozen"]
    assert len(events) == 1 and "armed outside any episode" in events[0]["data"]["why"], events


def test_episodes_starting_together_never_pass_the_frozen_bound_between_them(monkeypatch):
    """Several episodes reach ``make_room`` together, one slot under the bound. Before, each read the count before
    any had frozen, all were let through, and the heap froze past the bound (Grok self-check: 8 let through from 7,
    frozen to 15). Now the check and the count are one step: past the bound an episode waits, and one let through
    when the wait runs out says why."""
    bound, n = 2, 4
    monkeypatch.setattr(loop_mod, "MAX_FROZEN_EPISODES", bound, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_since_thaw", bound - 1, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_admitted", 0, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_users", 0, raising=False)
    got, lock, all_in = [], threading.Lock(), threading.Event()

    def episode():
        heap = loop_mod._FrozenHeap()
        why = heap.make_room(timeout_s=0.5)
        with lock:
            got.append(why)
            if len(got) == n:
                all_in.set()
        all_in.wait(10)  # none freezes before every one was let through or gave up waiting
        try:
            with heap:
                pass
        finally:
            heap.release()
            loop_mod._FrozenHeap.thaw_if_last()

    threads = [threading.Thread(target=episode, name=f"ep{i}") for i in range(n)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
    finally:
        gc.unfreeze()
    assert len(got) == n, got
    plain = [w for w in got if w is None]
    assert len(plain) <= bound, got  # one the bound already held, one after thawing it
    assert all("still ran after 0.5 s" in w for w in got if w is not None), got
    assert (loop_mod._FrozenHeap._users, loop_mod._FrozenHeap._admitted) == (0, 0)


def test_an_interrupt_right_after_the_episode_is_counted_gives_its_place_back(tmp_path, monkeypatch):
    """Round 1: an interrupt landing between ``make_room`` counting the episode and the ``try`` that gives the
    place back left it counted for good; after 8 every episode waited 30 s with a wrong reason. Now the count and
    its release are both inside the episode's scope and ``try``. Failed on 1744f71."""
    monkeypatch.setattr(loop_mod._FrozenHeap, "_since_thaw", 0, raising=False)
    monkeypatch.setattr(loop_mod._FrozenHeap, "_admitted", 0, raising=False)
    real = loop_mod._FrozenHeap.make_room

    def counted_then_interrupted(*a, **k):
        real(*a, **k)
        raise KeyboardInterrupt("landed right after the count")

    monkeypatch.setattr(loop_mod._FrozenHeap, "make_room", counted_then_interrupted)
    rig, box = round7._rig(tmp_path, "r"), {}
    try:
        for i in range(3):
            round7._run(rig, box, f"r{i}")
    finally:
        monkeypatch.setattr(loop_mod._FrozenHeap, "make_room", real)
        round7._close(rig)
        gc.unfreeze()
    assert {k: v for k, v in box.items() if not k.endswith("_msg")} == {f"r{i}": "KeyboardInterrupt" for i in range(3)}
    assert (loop_mod._FrozenHeap._admitted, loop_mod._FrozenHeap._since_thaw, loop_mod._FrozenHeap._users) == (0, 0, 0)
