"""A07 round 6 review: a stop waited on a real disk write, and the one write that can follow a latch was unnamed.

1. A Python signal handler runs only on the main thread, between bytecodes. A chunk close is a real ``write()`` on
   the main thread while armed, so the latch waited for the whole write (21 to 238 ms under disk load). Round 5's
   stall tests waited on an ``Event``, which a signal cuts short, so they missed it. Now the main thread blocks the
   stop signals while a scope is open and a stop thread takes them from the wakeup fd and latches at once, whatever
   the main thread is doing. The stalls here are waits the kernel does not cut short for a signal: a pthread mutex
   wait in C (``ctypes``, the interpreter lock let go, as in a disk write) and a ``threading.Lock`` wait. A pipe
   or FIFO wait would not show it: the kernel ends it with ``EINTR`` and Python runs the handler at once.
2. A signal after System 0's final gate and before ``robot.act`` lets that one write out after the latch (ADR 0007
   now says exactly what is guaranteed). The stop event names whether a write was in flight at the latch, and
   for which control step.
3. ``rplat collect``: SIGTERM and SIGHUP stop a run like a Ctrl-C (sealed and indexed, exit 128 + signal), and a
   Ctrl-C during the command's imports lands after them, never inside a C module's init.

Each test here failed before the fix.
"""

import contextlib
import ctypes
import ctypes.util
import gc
import inspect
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
from collect_kit import LATCH_MS, teleop_rig

from rplat import stop_signals
from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.data.index import Index
from rplat.data.session import SessionReader, applied_topic, control_topic
from rplat.safety import System0, reset_stations
from rplat.safety.latch import StopLatch
from rplat.schema import InitialCondition
from rplat.station.loop import Stopped

STALL_MS = 150.0
STOPS = [signal.SIGINT, signal.SIGTERM]
STOP_IDS = ["SIGINT", "SIGTERM"]


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def term_noted():
    """SIGTERM with a handler of its own (as a station might set), so a test process is not ended by it."""
    got = []
    old = signal.signal(signal.SIGTERM, lambda s, f: got.append(s))
    yield got
    signal.signal(signal.SIGTERM, old)


def _close(rig):
    rig.loop.close()
    rig.writer.close()
    rig.driver.device.disconnect()
    rig.robot.disconnect()


# ---------------------------------------------------------------- 1. a stop never waits on the main thread


_libc = ctypes.CDLL(ctypes.util.find_library("c"))


def _c_mutex_wait(ms):
    """A wait the kernel does not cut short for a signal: a pthread mutex another thread holds for ``ms``, taken in C
    with the interpreter lock let go (as a disk write does). Returns when the wait ended (monotonic ns)."""
    m = ctypes.create_string_buffer(256)
    assert _libc.pthread_mutex_init(m, None) == 0
    held = threading.Event()

    def holder():
        _libc.pthread_mutex_lock(m)
        held.set()
        time.sleep(ms / 1000)
        _libc.pthread_mutex_unlock(m)

    th = threading.Thread(target=holder)
    th.start()
    held.wait()
    _libc.pthread_mutex_lock(m)  # blocks here, in C, until the holder lets go
    done = time.monotonic_ns()
    _libc.pthread_mutex_unlock(m)
    th.join()
    return done


def _py_lock_wait(ms):
    lock = threading.Lock()
    lock.acquire()
    threading.Timer(ms / 1000, lock.release).start()
    lock.acquire()  # a lock wait: on macOS a condition wait the kernel does not end for a signal
    done = time.monotonic_ns()
    lock.release()
    return done


def _pure_python(ms):
    end = time.monotonic_ns() + int(ms * 1e6)
    n = 0
    while time.monotonic_ns() < end:
        n += 1
    return time.monotonic_ns()


def _c_mutex_wait_while_a_thread_spins(ms):
    """The C wait, with another thread running pure Python meanwhile: the stop thread must win the interpreter lock
    from it (Python's default switch interval alone lets it wait 5 ms a turn)."""
    stop = threading.Event()
    spinner = threading.Thread(target=lambda: [None for _ in iter(stop.is_set, True)])
    spinner.start()
    try:
        return _c_mutex_wait(ms)
    finally:
        stop.set()
        spinner.join()


STALLS = {
    "c_mutex": _c_mutex_wait,
    "c_mutex_and_a_spinning_thread": _c_mutex_wait_while_a_thread_spins,
    "py_lock": _py_lock_wait,
    "pure_python": _pure_python,
}


def _stalled_stop(tmp_path, sig, stall):
    """One episode on sim6 whose first armed control-step write stalls on the main thread, inside the held tick, in
    ``stall``; another thread sends ``sig`` (process directed, like a terminal or ``kill``) 5 ms into it. Returns
    the latch time from the signal (ms, the latch's own stamp), when the stall ended, the arm writes before the
    signal and in all, how the episode ended and whether the stop is in the file."""
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2)
    original = rig.writer._fw.add
    channel = rig.writer._streams[control_topic("follower")].channel
    seen = {}

    def stop():
        time.sleep(0.005)
        seen["writes"] = rig.s0.arm_writes  # the loop is in the stall: no command in flight
        seen["t_kill"] = time.monotonic_ns()
        os.kill(os.getpid(), sig)

    def add(ch, *a):
        if ch == channel and rig.s0.armed and "t_kill" not in seen and "stalled" not in seen:
            seen["stalled"] = True
            th = threading.Thread(target=stop)
            th.start()
            seen["t_end"] = STALLS[stall](STALL_MS)
            th.join()
        return original(ch, *a)

    rig.writer._fw.add = add
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        seen["ended"] = "finished"
    except (KeyboardInterrupt, Stopped) as e:
        seen["ended"] = type(e).__name__
    finally:
        _close(rig)
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert sets, "the latch was never set"
    events = [e for e in SessionReader(rig.path).events() if e["type"] == "stop_latch"]
    return {
        "ms": (sets[0]["t_ns"] - seen["t_kill"]) / 1e6,
        "before_end": sets[0]["t_ns"] < seen["t_end"],
        "stall_ms": (seen["t_end"] - seen["t_kill"]) / 1e6,
        "reason": sets[0]["reason"],
        "writes_before": seen["writes"],
        "writes": rig.s0.arm_writes,
        "ended": seen["ended"],
        "file": events,
    }


@pytest.mark.parametrize("stall", list(STALLS))
@pytest.mark.parametrize("sig", STOPS, ids=STOP_IDS)
def test_a_stop_signal_latches_within_10_ms_whatever_the_main_thread_is_waiting_in(tmp_path, term_noted, sig, stall):
    name = signal.Signals(sig).name
    runs = []
    for i in range(3):
        (tmp_path / f"r{i}").mkdir()
        runs.append(_stalled_stop(tmp_path / f"r{i}", sig, stall))
    load = os.getloadavg()
    ms = sorted(r["ms"] for r in runs)
    print(
        f"\n{name} in a {STALL_MS:.0f} ms {stall} stall on the main thread, load average {load[0]:.2f}: latch "
        f"after {ms[0]:.3f} / {ms[len(ms) // 2]:.3f} / {ms[-1]:.3f} ms (min / median / max); the stall went on "
        f"{min(r['stall_ms'] for r in runs):.1f} ms after the signal"
    )
    for r in runs:
        assert r["ms"] < LATCH_MS, f"the latch waited {r['ms']:.1f} ms for the {stall} stall"
        assert r["before_end"], "latched only once the stall ended"
        assert r["reason"] == f"operator stop: {name}"
        assert r["writes"] == r["writes_before"], "the arm got a write after the stop latch"
        assert len(r["file"]) == 1, "one stop_latch event in the session file, written after the stalled write"
        assert r["file"][0]["data"]["write_in_flight"] is None  # the loop sat in a record write, no arm write
    if sig == signal.SIGTERM:  # the station's own SIGTERM handler still ran, once per run, after the stall
        assert term_noted == [signal.SIGTERM] * len(runs)
        assert {r["ended"] for r in runs} == {"Stopped"}
    else:
        assert {r["ended"] for r in runs} == {"KeyboardInterrupt"}


_SENDER = textwrap.dedent("""
    import os, signal, sys, time
    print("ready", flush=True)
    sys.stdin.read(1)
    time.sleep(0.005)
    t = time.monotonic_ns()
    os.kill(os.getppid(), int(sys.argv[1]))
    print(t, flush=True)
""")


def _stop_in_a_full_collection(tmp_path, sig):
    """One episode on sim6 with a big heap made before it (3 million lists, as a long run or a big test session has),
    whose first armed control-step write runs a full garbage collection on the main thread, then a 150 ms C wait. A
    separate process sends ``sig`` 5 ms after the collection starts: no thread of ours could, as the collection holds
    the interpreter lock. Returns the latch time from the signal and how long the collection took (ms)."""
    ballast = [[] for _ in range(3_000_000)]  # noqa: F841 (alive through the episode)
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2)
    sender = subprocess.Popen(
        [sys.executable, "-c", _SENDER, str(int(sig))], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert sender.stdout.readline().strip() == "ready"
    original = rig.writer._fw.add
    channel = rig.writer._streams[control_topic("follower")].channel
    seen = {}

    def add(ch, *a):
        if ch == channel and rig.s0.armed and "gc_ms" not in seen:
            sender.stdin.write("g")
            sender.stdin.flush()
            t0 = time.monotonic_ns()
            gc.collect()
            seen["gc_ms"] = (time.monotonic_ns() - t0) / 1e6
            _c_mutex_wait(STALL_MS)
        return original(ch, *a)

    rig.writer._fw.add = add
    try:
        with contextlib.suppress(KeyboardInterrupt, Stopped):
            rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
    finally:
        _close(rig)
        t_kill = int(sender.communicate(timeout=10)[0].strip())
    sets = [e for e in rig.s0.events if e["type"] == "stop_latch_set"]
    assert sets, "the latch was never set"
    return (sets[0]["t_ns"] - t_kill) / 1e6, seen["gc_ms"]


@pytest.mark.parametrize("sig", STOPS, ids=STOP_IDS)
def test_a_stop_during_a_full_garbage_collection_latches_within_10_ms(tmp_path, term_noted, sig):
    """A full collection holds the interpreter lock, so the stop thread too. Each episode freezes the heap it starts
    with, so a collection inside it walks only what the episode made and is short."""
    runs = []
    for i in range(3):
        (tmp_path / f"r{i}").mkdir()
        runs.append(_stop_in_a_full_collection(tmp_path / f"r{i}", sig))
    print(
        f"\n{signal.Signals(sig).name} in a full collection with a 3 million object heap, load average "
        f"{os.getloadavg()[0]:.2f}: latch after {', '.join(f'{ms:.3f}' for ms, _ in runs)} ms; the collections took "
        f"{', '.join(f'{g:.1f}' for _, g in runs)} ms"
    )
    for ms, gc_ms in runs:
        assert ms < LATCH_MS, f"the latch waited {ms:.1f} ms for a {gc_ms:.1f} ms collection"


def test_each_episode_freezes_the_heap_whatever_an_earlier_one_left(tmp_path):
    """No count to leak: an episode whose exit never ran (an interrupt) leaves the heap frozen, and the next one still
    freezes it, and thaws it when it ends."""
    gc.freeze()  # as an earlier episode cut short would leave it
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2)
    original = rig.writer._fw.add
    seen = []

    def add(ch, *a):
        if rig.s0.armed and not seen:
            seen.append(gc.get_freeze_count())
        return original(ch, *a)

    rig.writer._fw.add = add
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
    finally:
        _close(rig)
        frozen_after = gc.get_freeze_count()
        gc.unfreeze()
    assert seen and seen[0] > 1000  # armed with the heap frozen
    # thawed at the end (CPython 3.12 counts a few hundred objects as frozen after a collection that follows a thaw,
    # the same few hundred every time, never the heap)
    assert frozen_after < seen[0] // 10, (frozen_after, seen[0])


@pytest.mark.timing
def test_an_episode_starts_without_walking_the_heap():
    """CI: a stop on one of an episode's first lines latched 190 ms late, because the episode began with a full
    collection of the test process's heap, one C call that holds the interpreter lock. Freezing needs no walk: with
    3 million objects alive, the start takes well under a millisecond, and everything is frozen."""
    from rplat.station.loop import _FrozenHeap

    ballast = [[i] for i in range(3_000_000)]  # noqa: F841 (alive through the measurement)
    gc.unfreeze()
    heap = _FrozenHeap()
    try:
        t0 = time.perf_counter()
        heap.__enter__()
        took_ms = (time.perf_counter() - t0) * 1e3
        frozen = gc.get_freeze_count()
    finally:
        heap.__exit__(None, None, None)  # round 7: the episode count goes back too
        gc.unfreeze()
    print(f"\nepisode heap freeze with 3 million objects, load average {os.getloadavg()[0]:.2f}: {took_ms:.3f} ms")
    assert frozen > 3_000_000
    assert took_ms < 5.0, took_ms


def test_two_episodes_on_two_threads_put_the_switch_interval_back(tmp_path):
    """CI found every test after round 2's two concurrent collects running at a 0.5 ms switch interval: each episode
    saved the interval it found and put that back, so the one that started second saved the first one's 0.5 ms and,
    ending last, left it for good. The interval is lowered while any episode runs and put back when the last ends.

    Round 7: an episode off the main thread arms only inside a main thread scope (its stop path), so the two run
    inside ``watching()``. That scope lowers the interval itself; the test sets its own inside it (as a station's
    code may) so the episodes' lowering and putting back still show."""
    outer = sys.getswitchinterval()
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    rigs = [
        teleop_rig(tmp_path / name, SimLeader(waypoints=[(0.2,) * 6]), episode_s=s)
        for name, s in (("a", 0.3), ("b", 0.8))
    ]
    errs = []

    def run(rig):
        try:
            rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        except BaseException as e:  # noqa: BLE001
            errs.append(f"{type(e).__name__}: {e}")

    scope = stop_signals.watching()
    scope.__enter__()
    sys.setswitchinterval(0.002)
    before = sys.getswitchinterval()
    try:
        a = threading.Thread(target=run, args=(rigs[0],))
        a.start()
        deadline = time.monotonic() + 10
        while sys.getswitchinterval() == before and a.is_alive() and time.monotonic() < deadline:
            time.sleep(0.001)
        lowered = sys.getswitchinterval()
        b = threading.Thread(target=run, args=(rigs[1],))
        b.start()
        a.join(60)
        during_b = sys.getswitchinterval() if b.is_alive() else None
        b.join(60)
        after = sys.getswitchinterval()
    finally:
        scope.__exit__(None, None, None)
        for rig in rigs:
            _close(rig)
        sys.setswitchinterval(outer)
    assert errs == []
    assert lowered < before  # the first episode lowered it
    assert during_b in (None, lowered)  # still lowered while the second runs
    assert after == before


def test_garbage_from_before_an_episode_is_freed_by_the_episodes_end(tmp_path):
    """CI ran out of memory (``fork``: ENOMEM) once episodes froze the heap without a collection: each one froze the
    last one's garbage again before any full collection ran, so cycles piled up over hundreds of runs. The heap is
    collected at the episode's end, after the stop handler is put back and System 0 has disarmed."""
    import weakref

    class Node:
        pass

    a, b = Node(), Node()
    a.other, b.other = b, a  # a cycle: only a collection frees it
    gone = weakref.ref(a)
    gc.collect()  # alive here, so it moves to the oldest generation, where only a full collection looks
    del a, b
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2)
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        freed = gone() is None
    finally:
        _close(rig)
    assert freed


def test_a_stop_signal_inside_a_trace_function_never_leaves_the_handler_in_place():
    """Found by the round 5 sweep (its tracer is a trace function): a signal whose handler ran inside the tracer, on
    the line event of a ``with stop_signals.watching()`` statement's exit, raised there, and Python then skipped
    that ``__exit__``: the handler stayed in place and the stop signals stayed blocked. Inside a trace function the
    effect now waits for the next drain, the scope's own exit, which raises it once the handler is put back."""

    def body():
        with stop_signals.watching():
            x = 1
        return x

    with_line, seen = body.__code__.co_firstlineno + 1, []

    def local(frame, event, arg):
        if event == "line" and frame.f_lineno == with_line:
            seen.append(1)
            if len(seen) == 2:  # the with's exit: the signal, and the handler runs in this loop
                os.kill(os.getpid(), signal.SIGINT)
                t0 = time.monotonic()
                while time.monotonic() - t0 < 1.0 and not stop_signals._st.came:
                    pass
        return local

    sys.settrace(lambda frame, event, arg: local if frame.f_code is body.__code__ else None)
    try:
        with pytest.raises(KeyboardInterrupt):
            body()
    finally:
        sys.settrace(None)
        left = stop_signals._st.installed
        if left:  # put it right for the tests after this one
            for s, h in stop_signals._st.old.items():
                signal.signal(s, h)
            if stop_signals._st.mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, stop_signals._st.mask)
            if stop_signals._st.wake is not None:
                signal.set_wakeup_fd(stop_signals._st.wake)
            stop_signals._st.__init__()
    assert len(seen) == 2
    assert not left
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_an_episodes_warm_up_starts_a_new_take_not_the_last_episodes(tmp_path):
    """The warm-up call is the first call of an episode, before the loop's own policy reset, so a collection run
    resets the teleop driver before each episode. Before, the warm-up met the last episode's take: the scripted expert
    keeps moving between episodes, and a long enough gap (CI: 0.211 rad against a 0.200 rad bound) was refused as a
    jump, so the next episode never started. Real time, with a 1.5 s gap after the first episode."""
    from rplat.platform import Platform
    from rplat.station import snapshot as snap
    from rplat.station.collect import collect_sim_session
    from rplat.station.discovery import SimWiring

    out = collect_sim_session(
        Platform.ephemeral(tmp_path / "home"),
        SimWiring(control_hz=50.0),
        teleop="scripted_expert",
        episodes=2,
        episode_s=1.5,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        on_episode=lambda res: time.sleep(1.5),
    )
    assert out.stopped is None, out.stopped
    assert out.committed == 2


def test_the_main_thread_takes_stop_signals_again_once_the_scope_ends():
    """While a scope is open the main thread blocks the stop signals and the wakeup fd is the stop thread's; after,
    both are as they were, and a byte meant for an earlier wakeup fd is passed on to it."""
    before = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    r, w = os.pipe()
    os.set_blocking(w, False)
    old = signal.set_wakeup_fd(w)
    try:
        with stop_signals.watching():
            inside = signal.pthread_sigmask(signal.SIG_BLOCK, [])
            assert set(stop_signals.STOP_SIGNALS) <= inside
            cur = signal.set_wakeup_fd(-1)
            signal.set_wakeup_fd(cur)
            assert cur == stop_signals._taker.w  # the stop thread's, not the earlier one
            with stop_signals.held():
                assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == inside
            os.write(stop_signals._taker.w, bytes((int(signal.SIGCHLD),)))  # as the C handler writes it
            os.set_blocking(r, True)
            assert os.read(r, 1) == bytes((int(signal.SIGCHLD),))  # passed on by the stop thread
        assert signal.pthread_sigmask(signal.SIG_BLOCK, []) == before
        assert signal.set_wakeup_fd(w) == w
    finally:
        signal.set_wakeup_fd(old)
        os.close(r)
        os.close(w)


def test_the_threads_rplat_starts_leave_stop_signals_to_the_stop_thread(tmp_path, monkeypatch):
    """The policy worker and System 0's watchdog block the stop signals on themselves, so the kernel never gives one
    to a thread that may be busy (two hops: its handler, then the stop thread)."""
    blocked = {}
    real = stop_signals.off_this_thread

    def note():
        real()
        blocked[threading.current_thread().name] = set(stop_signals.STOP_SIGNALS) <= signal.pthread_sigmask(
            signal.SIG_BLOCK, []
        )

    monkeypatch.setattr(stop_signals, "off_this_thread", note)
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.2, threaded=True)
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
    finally:
        _close(rig)
    assert blocked == {"policy-calls": True, "system0-watchdog": True}


# ---------------------------------------------------------------- 2. the write past the final gate is named


def _line_of(code, text, after=None):
    """The line of ``code`` whose source holds ``text`` (after the line holding ``after``)."""
    import inspect

    lines, first = inspect.getsourcelines(code)
    seen = after is None
    for i, src in enumerate(lines):
        if not seen:
            seen = after in src
            continue
        if text in src:
            return first + i
    raise AssertionError(f"{text!r} not in {code.co_name}")


ACT = _line_of(System0.command, "self.robot.act(a.copy())")
GATE = _line_of(System0.command, "self._write_gate(t_write)")


def _toctou(tmp_path, sig, line, nth=20):
    """probe_toctou's method: a process-directed ``sig`` when System 0's ``command`` reaches ``line`` on its
    ``nth`` call, waiting there until the latch is set (so it lands on that line). Returns what the arm took after
    the latch, System 0's write count at the latch and after, the control step that tick was for, and the stop
    events in the session file."""
    rig = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6]), episode_s=0.6)
    code = System0.command.__code__
    seen, calls, acts = {}, [0], []
    name = "act"  # a spy on System 0's own arm write (as round 2's motor-write test does), never a write of ours
    original = getattr(rig.robot, name)

    def spy(a):
        assert inspect.currentframe().f_back.f_globals["__name__"] == "rplat.safety.system0"
        acts.append(rig.s0.latched)
        return original(a)

    setattr(rig.robot, name, spy)

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        if event == "call":
            calls[0] += 1
        if calls[0] != nth:
            return None

        def line(frame, event, arg):
            if event == "line" and frame.f_lineno == line_no and "t_kill" not in seen:
                seen["t_kill"] = time.monotonic_ns()
                seen["step"] = rig.loop._step
                os.kill(os.getpid(), sig)
                end = time.monotonic() + 1.0
                while not rig.s0.latched and time.monotonic() < end:
                    pass
                seen["writes_at_latch"] = rig.s0.arm_writes
                seen["acts_at_latch"] = len(acts)
            return line

        return line

    line_no = line
    sys.settrace(trace)
    try:
        rig.loop.run_episode(InitialCondition(seed=0, arm_start={"follower": list(HOME)}))
        seen["ended"] = "finished"
    except (KeyboardInterrupt, Stopped) as e:
        seen["ended"] = type(e).__name__
    finally:
        sys.settrace(None)
        _close(rig)
    rd = SessionReader(rig.path)
    seen["events"] = [e["data"] for e in rd.events() if e["type"] == "stop_latch"]
    seen["applied_steps"] = [m.data for m in rd.messages([control_topic("follower")]) if m.data.get("applied_time")]
    seen["applied"] = len(list(rd.messages([applied_topic("follower")])))
    seen["acts_after_latch"] = len(acts) - seen["acts_at_latch"]
    seen["writes"] = rig.s0.arm_writes
    return seen


@pytest.mark.parametrize("sig", STOPS, ids=STOP_IDS)
def test_a_stop_past_the_final_gate_lets_that_one_write_out_and_the_stop_event_names_it(tmp_path, term_noted, sig):
    s = _toctou(tmp_path, sig, ACT)
    assert s["acts_after_latch"] == 1, "the one write already past its final gate goes out, and no other"
    assert s["writes"] == s["writes_at_latch"] == s["applied"]  # counted before the call, recorded after it
    assert s["events"] == [
        {
            "reason": f"operator stop: {signal.Signals(sig).name}",
            "by": "signal",
            "write_in_flight": {"arm_write": s["writes_at_latch"], "step": s["step"]},
        }
    ]
    assert s["step"] in {d["step"] for d in s["applied_steps"]}  # and that step's applied action is in the file


@pytest.mark.parametrize("sig", STOPS, ids=STOP_IDS)
def test_a_stop_at_the_final_gate_refuses_the_write_and_names_none(tmp_path, term_noted, sig):
    """The gate refuses the write, nothing reaches the arm, and the event names no write in flight: since round 8 the
    write itself decides, and one its gate refused was never in flight (round 6 named it from before the gate)."""
    s = _toctou(tmp_path, sig, GATE)
    assert s["acts_after_latch"] == 0
    assert s["writes"] == s["writes_at_latch"] == s["applied"]
    assert s["events"][0]["write_in_flight"] is None


def test_a_stop_with_no_write_in_flight_says_so(tmp_path, term_noted):
    s = _toctou(tmp_path, signal.SIGINT, _line_of(System0.command, "now = self._clock_ns()"))
    assert s["acts_after_latch"] == 0
    assert s["events"][0]["write_in_flight"] is None


def test_two_threads_setting_the_latch_at_once_tell_the_listeners_once():
    """A deterministic interleaving: the stop thread is paused right after it claimed the set (the claim is the set),
    before it built its event; the control thread sets the latch meanwhile. Both return with it set, with the first
    one's reason, the set is counted once (CHI-1130 round 2: a second count was a second set no one told), and one
    event goes out."""
    latch = StopLatch()
    events = []
    latch.subscribe(lambda e: events.append(e))
    paused, go = threading.Event(), threading.Event()
    code = StopLatch._trip.__code__
    claim = _line_of(StopLatch._trip, "if self._sets.setdefault(n, me) is not me")
    out = {}

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None

        def line(frame, event, arg):
            if event == "line" and frame.f_lineno == claim + 2:  # past the claim and the loser's return
                paused.set()
                go.wait(5)
            return line

        return line

    def first():
        sys.settrace(trace)
        out["tell"] = latch._trip("operator stop: SIGINT", "signal", detail=lambda: {"write_in_flight": None}).tell
        sys.settrace(None)

    th = threading.Thread(target=first)
    th.start()
    assert paused.wait(5)
    latch.set("watchdog: no command")  # the second setter
    assert latch.is_set and latch.trips == 1 and latch.reason == "operator stop: SIGINT"
    assert events == []  # the first one tells
    go.set()
    th.join(5)
    out["tell"]()
    assert latch.trips == 1  # one set, counted once
    assert [e["reason"] for e in events] == ["operator stop: SIGINT"]
    assert events[0]["write_in_flight"] is None


# ---------------------------------------------------------------- 3. `rplat collect`: every stop seals


def _rplat(home, *args, env=None, sitedir=None):
    e = {**os.environ, "RPLAT_HOME": str(home), "RPLAT_ALLOW_FAKES": "1", **(env or {})}
    if sitedir is not None:
        e["PYTHONPATH"] = os.pathsep.join([str(sitedir), e.get("PYTHONPATH", "")]).rstrip(os.pathsep)

    def pre():
        for s in stop_signals.STOP_SIGNALS:
            signal.signal(s, signal.SIG_DFL)  # as from a terminal, whatever pytest inherited
        signal.pthread_sigmask(signal.SIG_SETMASK, [])

    cmd = [sys.executable, "-c", "from rplat.cli import main; main()", "collect", "--station", "sim6", *args]
    return subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, preexec_fn=pre)


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_sigterm_and_sighup_stop_rplat_collect_like_a_ctrl_c_and_the_session_is_sealed_and_indexed(tmp_path, sig):
    home = tmp_path / "home"
    p = _rplat(home, "--teleop", "scripted_expert", "-n", "5", "--episode-s", "4")
    sessions = home / "sessions"
    end = time.monotonic() + 120
    while time.monotonic() < end and p.poll() is None and not list(sessions.glob("*.mcap")):
        time.sleep(0.05)
    time.sleep(2.0)  # into the run: an episode under way
    assert p.poll() is None, p.communicate()
    p.send_signal(sig)
    out, err = p.communicate(timeout=120)
    name = signal.Signals(sig).name
    assert p.returncode == 128 + sig, (p.returncode, err[-2000:])
    assert "is sealed and indexed" in err, err[-2000:]
    assert "stopped:" in out
    (path,) = sessions.glob("*.mcap")
    rd = SessionReader(path)
    assert rd.sealed
    stops = [e["data"] for e in rd.events() if e["type"] == "stop_latch"]
    assert [s["reason"] for s in stops] in ([], [f"operator stop: {name}"])  # latched if it came while armed
    assert [r["session_id"] for r in Index(home / "index").rows("session")] == [rd.meta.session_id]


def test_a_ctrl_c_during_the_commands_imports_exits_cleanly(tmp_path):
    """The Ctrl-C lands as MuJoCo starts to import (its native init turns an interrupt that lands inside it into
    ``ImportError: initialization failed``; before, MuJoCo was imported when the station check built the arm). It
    waits for the imports and exits 130 with one line, no traceback."""
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text(
        textwrap.dedent("""
        import os, signal, sys

        class Kick:
            done = False

            def find_spec(self, name, path=None, target=None):
                if name == "mujoco" and not Kick.done and "rplat.cli" in sys.modules:
                    Kick.done = True
                    os.kill(os.getpid(), signal.SIGINT)
                return None

        sys.meta_path.insert(0, Kick())
    """)
    )
    p = _rplat(tmp_path / "home", "--teleop", "scripted_expert", "-n", "1", sitedir=site)
    out, err = p.communicate(timeout=120)
    assert p.returncode == 130, (p.returncode, err[-3000:])
    assert "ImportError" not in err and "Traceback" not in err, err[-3000:]
    assert "interrupted before the run started" in err
    assert not list(Path(tmp_path / "home").glob("sessions/*.mcap"))


def test_an_error_raised_from_an_interrupt_ends_the_command_like_the_interrupt():
    """A stop that lands inside a lazy native import comes back as ``ImportError: initialization failed`` raised from
    the ``KeyboardInterrupt``: the command reads it as the stop it was."""
    try:
        try:
            raise stop_signals.Terminated(signal.SIGTERM)
        except KeyboardInterrupt as k:
            raise ImportError("initialization failed") from k
    except ImportError as e:
        assert stop_signals.interrupted(e) and stop_signals.exit_code(e) == 143
    assert not stop_signals.interrupted(ImportError("no module")) and stop_signals.exit_code(KeyboardInterrupt()) == 130
