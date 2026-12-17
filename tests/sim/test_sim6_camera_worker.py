"""The sim camera worker (CHI-1155): sim6's cameras drawn and encoded in a process of their own, on their own clock.

What it must keep: a frame shows the scene state taken at its capture time, byte for byte what the caller's thread
would have drawn from that state; a read never waits for the worker; a worker that hangs or dies fails the next read
by name; the worker never outlives its sensors, its parent, or a stop.
"""
import io
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest
from _helpers.interrupts import interrupt_at_line

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, Sim6Arm
from rplat.adapters.sensors import sim as simsens

ROLES = ("overhead", "front", "wrist")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie still answers kill(0): ask the parent
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return False


def _gone_within(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.02)
    return not _alive(pid)


@pytest.fixture
def cell():
    r = Sim6Arm()
    r.connect()
    return r


@pytest.fixture
def worker_sensors(cell):
    s = slots.create("sensors", "sim", robot=cell, worker=True)
    s.open()
    yield s
    pid = s._worker._proc.pid if s._worker is not None else None
    s.close()
    if pid is not None:
        try:
            os.kill(pid, signal.SIGCONT)
        except ProcessLookupError:
            pass


def _pid(s) -> int:
    return s._worker._proc.pid


def _move(cell, k: int) -> None:
    """Pose the cell's arm directly (no motor write: only System 0 calls ``act``) and move its sim time on."""
    cell.data.qpos[cell._qadr] = np.asarray(HOME) + np.array([0.4, 0.2, -0.2, 0.3, 0.5, 0.2]) * np.sin(k / 7)
    cell.data.time += 0.02
    cell._mj.mj_forward(cell.model, cell.data)


def test_a_frame_is_the_state_taken_at_its_capture_time_drawn_byte_for_byte(cell, worker_sensors):
    """Each frame carries the capture time and sim time of the scene state it was drawn from, never the time it was
    read, and its pictures equal what the caller's thread draws from that same state.

    Frames land on the worker's clock, so what one read returned is never compared with a later look at
    ``latest_frame`` (a newer frame may have replaced it): every check is against what the same read returned, or
    against the post it was drawn from."""
    draw = slots.create("renderer", "flat")
    w = worker_sensors._worker
    taken: dict[int, tuple[dict, int]] = {}  # frame number -> (scene state, capture time) as posted
    opening = w.latest.capture_ns  # the frame ``open`` drew before any read
    real_post = w.post

    def post(capture_ns, state):
        n = real_post(capture_ns, state)
        taken[n] = (state, capture_ns)
        return n

    w.post = post
    for k in range(40):
        _move(cell, k)
        got = worker_sensors.read()
        samples = [got[f"cam_{r}"] for r in ROLES]
        assert len({s.capture_time_ns for s in samples}) == 1 and len({s.receive_time_ns for s in samples}) == 1
        assert all(s.receive_time_ns >= s.capture_time_ns for s in samples)
        # the capture time is one a state was posted with, and no later than this read's own
        assert samples[0].capture_time_ns in {opening, *(t for _, t in taken.values())}
        assert samples[0].capture_time_ns <= got["follower/joint_states"].capture_time_ns
        time.sleep(0.005)
    assert worker_sensors.wait_for_frame(5.0)
    f = worker_sensors.latest_frame  # read once: every check below is of this one frame
    state, capture_ns = taken[f.n]
    assert f.capture_ns == capture_ns
    assert f.sim_time == state["time"] == float(cell.data.time)
    copy = Sim6Arm.drawing(cell.model)
    copy.show(state)
    for i, role in enumerate(ROLES):
        want = draw.render(copy, role, 160, 120)
        assert np.array_equal(f.images[i], want), role
    # and a frame read later keeps its own capture time: the reads after it are not its capture. With the worker
    # stopped, no newer frame can land between the read and this look
    os.kill(_pid(worker_sensors), signal.SIGSTOP)
    try:
        assert f.capture_ns < worker_sensors._now_ns()
        again = worker_sensors.read()
        assert again["cam_front"].capture_time_ns == f.capture_ns
        assert again["follower/joint_states"].capture_time_ns > f.capture_ns
    finally:
        os.kill(_pid(worker_sensors), signal.SIGCONT)


def test_a_drawing_copy_matches_the_live_cell_and_refuses_a_state_that_does_not_fit(cell):
    _move(cell, 3)
    copy = Sim6Arm.drawing(cell.model)
    copy.show(cell.scene_state())
    draw = slots.create("renderer", "flat")
    for role in ROLES:
        assert np.array_equal(draw.render(copy, role, 160, 120), draw.render(cell, role, 160, 120))
    state = cell.scene_state()
    with pytest.raises(ValueError, match="keys"):
        copy.show({k: v for k, v in state.items() if k != "data.geom_xpos"})
    with pytest.raises(ValueError, match="does not fit"):
        copy.show({**state, "data.qpos": state["data.qpos"][:-1]})
    with pytest.raises(Exception, match="not connected|never moves"):
        copy.observe()


def test_the_worker_jpeg_is_the_frames_own_at_the_loops_quality(worker_sensors):
    from PIL import Image

    smp = worker_sensors.read()["cam_overhead"]
    got = worker_sensors.encoded("cam_overhead", smp, 90)
    buf = io.BytesIO()
    Image.fromarray(smp.data).save(buf, format="JPEG", quality=90)
    assert got == buf.getvalue()
    assert worker_sensors.encoded("cam_overhead", smp, 80) is None  # another quality: the caller encodes
    other = simsens.SensorSample("cam_overhead", smp.capture_time_ns, smp.receive_time_ns, smp.data.copy())
    assert worker_sensors.encoded("cam_overhead", other, 90) is None  # not this worker's picture
    assert worker_sensors.encoded("follower/joint_states", smp, 90) is None


def test_a_read_never_waits_for_a_hung_worker_and_one_hung_too_long_fails_by_name(cell, worker_sensors, monkeypatch):
    monkeypatch.setattr(simsens, "WORKER_STALL_S", 0.5)
    first = worker_sensors.read()["cam_front"]
    os.kill(_pid(worker_sensors), signal.SIGSTOP)
    took = []
    for k in range(10):
        _move(cell, k)
        t = time.perf_counter()
        got = worker_sensors.read()["cam_front"]
        took.append(time.perf_counter() - t)
        assert got.capture_time_ns <= worker_sensors._now_ns()
        time.sleep(0.02)
    assert max(took) < 0.05, took  # never a wait on the worker
    assert got.capture_time_ns >= first.capture_time_ns  # the newest frame it finished, as it was
    time.sleep(0.6)
    with pytest.raises(RuntimeError, match="has not answered"):
        worker_sensors.read()


def test_a_worker_that_dies_fails_the_next_read_by_name(cell, worker_sensors):
    pid = _pid(worker_sensors)
    os.kill(pid, signal.SIGKILL)
    end = time.monotonic() + 5
    while worker_sensors._worker.failure is None and time.monotonic() < end:
        _move(cell, 1)
        try:
            worker_sensors.read()
        except RuntimeError:
            break
        time.sleep(0.02)
    with pytest.raises(RuntimeError, match="exited with status"):
        worker_sensors.read()


def test_close_ends_the_worker_even_mid_frame_and_twice_is_fine(cell, worker_sensors):
    pid = _pid(worker_sensors)
    worker_sensors.read()
    os.kill(pid, signal.SIGSTOP)  # stuck in the middle of a frame: it never reads its pipe again
    _move(cell, 2)
    worker_sensors.read()
    t = time.monotonic()
    worker_sensors.close()
    assert time.monotonic() - t < 3 * simsens.WORKER_EXIT_S + 1.0
    assert _gone_within(pid, 3.0)
    worker_sensors.close()
    with pytest.raises(RuntimeError, match="not open"):
        worker_sensors.read()


def test_a_worker_that_cannot_draw_the_cell_fails_open_and_leaves_no_process(cell, monkeypatch):
    seen = []
    real = simsens._Process.spawn

    def spy(self):
        started = real(self)
        seen.append(self.proc.pid)
        return started

    monkeypatch.setattr(simsens._Process, "spawn", spy)
    s = slots.create("sensors", "sim", robot=cell, renderer="fake", worker=True)  # the fake reads observe(): refused
    with pytest.raises(RuntimeError, match="no frame"):
        s.open()
    assert seen and _gone_within(seen[0], 3.0)
    with pytest.raises(RuntimeError, match="not open"):
        s.read()


def test_the_worker_is_out_of_reach_of_the_terminals_stop_signals(worker_sensors):
    """A Ctrl-C at the terminal goes to the whole foreground process group: the worker is in a group of its own, so
    only its parent ends it. It stays in its parent's session, so its group is orphaned when its parent dies (the
    kernel then wakes a stopped worker: see the stopped-parent-death test)."""
    pid = _pid(worker_sensors)
    assert os.getpgid(pid) == pid != os.getpgid(0)
    assert os.getsid(pid) == os.getsid(0)


def test_the_worker_ends_when_its_parent_dies(tmp_path):
    script = textwrap.dedent("""
        import sys, time
        from rplat import slots
        s = slots.create("sensors", "sim", worker=True)
        s.open()
        print(s._worker._proc.pid, flush=True)
        time.sleep(60)
    """)
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        pid = int(parent.stdout.readline())
        assert _alive_any(pid)
        parent.kill()
        parent.wait(5)
        assert _gone_any(pid, 5.0)
    finally:
        parent.kill()


def _alive_any(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _gone_any(pid: int, seconds: float) -> bool:
    """For a process that is not our child: gone, or a zombie its new parent has not reaped yet."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive_any(pid):
            return True
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not state or state.startswith("Z"):
            return True
        time.sleep(0.05)
    return False


def test_worker_mode_is_asked_for_by_name_only():
    with pytest.raises(TypeError):
        slots.create("sensors", "sim", worker="yes")
    with pytest.raises(ValueError):
        slots.create("sensors", "sim", jpeg_quality=0)
    s = slots.create("sensors", "sim")
    assert s.worker is False and s.latest_frame is None and s.wait_for_frame(0.1) is False


def test_sensors_dropped_without_close_end_their_worker():
    """The worker's thread keeps the worker object alive, so the sensors themselves end it when they are collected."""
    import gc

    s = slots.create("sensors", "sim", worker=True)
    s.open()
    pid = _pid(s)
    del s
    gc.collect()
    assert _gone_within(pid, 3 * simsens.WORKER_EXIT_S + 1.0)


def test_the_worker_ends_itself_once_its_parent_is_gone_even_with_its_pipe_open():
    """A drawing that never returns never reads the end of its pipe: the worker also watches its parent. Here its
    pipes stay open and the parent it is told of is not its parent (as when its parent died and it was adopted)."""
    from rplat.adapters.sensors import _sim_worker

    c_in, p_out = os.pipe()
    p_in, c_out = os.pipe()
    gone = subprocess.Popen(["true"])
    gone.wait()
    proc = subprocess.Popen([sys.executable, "-P", "-m", "rplat.adapters.sensors._sim_worker", str(c_in), str(c_out),
                             str(gone.pid)], pass_fds=(c_in, c_out), start_new_session=True)
    try:
        proc.wait(_sim_worker.PARENT_CHECK_S * 4 + 5.0)  # started, saw its parent is not the one named, ended
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        for fd in (c_in, p_out, p_in, c_out):
            os.close(fd)


# ---------------------------------------------------------------- round 1: no worker outlives its owner, ever

class _Spawned(subprocess.Popen):
    """Every camera worker process started while it is in place (``subprocess.Popen`` is replaced by it)."""

    seen: list[subprocess.Popen] = []

    def __init__(self, args, *a, **kw):
        super().__init__(args, *a, **kw)
        if "rplat.adapters.sensors._sim_worker" in list(args):
            _Spawned.seen.append(self)


@pytest.fixture
def spawned(monkeypatch):
    _Spawned.seen = []
    monkeypatch.setattr(subprocess, "Popen", _Spawned)
    yield _Spawned.seen
    for p in _Spawned.seen:
        if p.poll() is None:
            p.kill()
            p.wait(5)


def _all_ended(procs, seconds: float = 3.0) -> list[int]:
    """The pids among ``procs`` still running after ``seconds`` (a stopped one counts as running)."""
    left = []
    for p in procs:
        try:
            p.wait(seconds)
        except subprocess.TimeoutExpired:
            left.append(p.pid)
    return left


def _courier_threads(seconds: float = 3.0) -> list[str]:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        alive = [t.name for t in threading.enumerate() if t.name == "sim-cameras"]
        if not alive:
            return []
        time.sleep(0.02)
    return alive


def test_a_ctrl_c_at_any_line_of_open_leaves_no_worker_running(cell, spawned):
    """Round 1 (Codex): a Ctrl-C right after the worker started, before the sensors held it, left it running past
    close and collection. Here the interrupt lands at every line of ``open`` in turn, the worker's start included,
    until one ``open`` runs to its end: after each, ``close`` and no worker process or thread is left."""
    import gc
    import weakref

    files = {simsens.__file__, weakref.__file__}
    k = 0
    while True:
        k += 1
        assert k < 400, "open never ran to its end"
        s = slots.create("sensors", "sim", robot=cell, worker=True)
        tracer, seen = interrupt_at_line(k, files)
        before = sys.gettrace()
        sys.settrace(tracer)
        try:
            s.open()
            interrupted = False
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(before)
        if interrupted:
            with pytest.raises(RuntimeError, match="not open"):
                s.read()
        s.close()
        del s
        gc.collect()
        assert _all_ended(spawned) == [], f"a worker outlived an interrupt at line {k}"
        assert _courier_threads() == [], f"a courier thread outlived an interrupt at line {k}"
        if not interrupted:
            break
    assert k > 10 and len(spawned) >= 2  # the interrupts landed before and after the worker started


@pytest.mark.parametrize("where", ["after the thread started", "inside Thread.start"])
def test_a_real_ctrl_c_as_the_worker_starts_leaves_no_worker(cell, spawned, monkeypatch, where):
    """The Codex repro: a real SIGINT to this process the moment the worker's thread starts (and one landing inside
    ``Thread.start``, once the thread runs but before ``start`` returns). ``open`` raises it; no worker is left."""
    import gc
    import threading as th

    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    if where == "after the thread started":
        real = th.Thread.start

        def start(self):
            real(self)
            if self.name == "sim-cameras":
                os.kill(os.getpid(), signal.SIGINT)

        monkeypatch.setattr(th.Thread, "start", start)
    else:
        real_new = getattr(th, "_start_new_thread", None)
        if real_new is None:
            pytest.skip("this Python starts threads another way")

        def start_new(*a):
            got = real_new(*a)
            if any(t.name == "sim-cameras" for t in th._limbo.values()):
                raise KeyboardInterrupt("injected inside Thread.start")
            return got

        monkeypatch.setattr(th, "_start_new_thread", start_new)
    try:
        s = slots.create("sensors", "sim", robot=cell, worker=True)
        with pytest.raises(KeyboardInterrupt):
            s.open()
            time.sleep(1.0)  # the signal's handler runs at the next bytecode; this only bounds a miss
    finally:
        signal.signal(signal.SIGINT, old)
    s.close()
    del s
    gc.collect()
    assert len(spawned) <= 1
    assert _all_ended(spawned) == []
    assert _courier_threads() == []


def test_a_thread_or_a_process_that_cannot_start_fails_open_and_leaves_nothing(cell, spawned, monkeypatch):
    import threading as th

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    s = slots.create("sensors", "sim", robot=cell, worker=True)
    with monkeypatch.context() as m:
        m.setattr(th.Thread, "start", no_thread)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            s.open()
    assert spawned == [] and _courier_threads() == []

    def no_process(self, *a, **kw):
        raise OSError(24, "Too many open files")

    fds = len(os.listdir("/dev/fd"))
    monkeypatch.setattr(_Spawned, "__init__", no_process)
    s = slots.create("sensors", "sim", robot=cell, worker=True)
    with pytest.raises(RuntimeError, match="Too many open files"):
        s.open()
    assert _courier_threads() == []
    assert len(os.listdir("/dev/fd")) <= fds  # its four pipe ends closed


def test_a_stopped_worker_ends_when_its_parent_dies():
    """Round 1 (live lane): a worker stopped (SIGSTOP) when its parent was killed never ran its parent watch again.
    Its group is orphaned when the parent dies, and the kernel wakes a stopped one (SIGHUP, ignored, then SIGCONT);
    on Linux the kernel kills it outright. The parent here is a session leader, so no reaper shares its session."""
    script = textwrap.dedent("""
        import time
        from rplat import slots
        s = slots.create("sensors", "sim", worker=True)
        s.open()
        print(s._worker._proc.pid, flush=True)
        time.sleep(60)
    """)
    parent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                              start_new_session=True)
    pid = None
    try:
        pid = int(parent.stdout.readline())
        os.kill(pid, signal.SIGSTOP)
        time.sleep(0.1)
        assert _alive_any(pid)
        parent.kill()
        parent.wait(5)
        assert _gone_any(pid, 3.0), "a stopped worker outlived its parent"
    finally:
        parent.kill()
        parent.wait(5)
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("released", ["while close waits", "after close returned"])
def test_a_close_that_lands_while_the_thread_starts_the_worker_still_ends_it(cell, spawned, monkeypatch, released):
    """Check then act, in a fixed order: ``close`` lands while the thread is about to start the process. Released
    while close still waits, the thread starts it, sees the stop and ends it; released after close returned, the
    process never starts (start and end are one lock)."""
    real = simsens._Process.spawn
    gate = threading.Event()

    def held(self):
        assert gate.wait(10)
        return real(self)

    monkeypatch.setattr(simsens._Process, "spawn", held)
    w = simsens._CameraWorker(cell, "flat", (120, 160), ["overhead", "front", "wrist"], 90, time.monotonic_ns)
    w.start()
    assert w._began.wait(5)
    if released == "while close waits":
        threading.Timer(0.1, gate.set).start()
        w.close()
        assert len(spawned) == 1
    else:
        w.close()
        assert w._thread.is_alive() and spawned == []  # still held: close ended what there was, which is nothing
        gate.set()
        w._thread.join(5)
        assert spawned == []
    assert _all_ended(spawned) == [] and _courier_threads() == []


def _close_interrupted_at(s, k: int, files: set[str]) -> bool:
    """``s.close()`` with a Ctrl-C at the ``k``-th line it runs on this thread in ``files``: True if it landed."""
    tracer, _ = interrupt_at_line(k, files)
    before = sys.gettrace()
    sys.settrace(tracer)
    try:
        s.close()
        return False
    except KeyboardInterrupt:
        return True
    finally:
        sys.settrace(before)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")  # one lands in a finalizer
@pytest.mark.parametrize("then", ["dropped unclosed", "closed again", "stopped, dropped unclosed"])
def test_a_ctrl_c_at_any_line_of_close_still_ends_the_worker(cell, spawned, monkeypatch, then):
    """Round 2 (Codex): ``close`` let go of the worker and its finalizer before the worker's thread was told to stop,
    so a Ctrl-C at the first line of the worker's ``close`` left it running past every later close and collection.
    Here the interrupt lands at every line of ``close`` in turn (the sensors', the worker's, the end of its process
    and the finalizer's), until one ``close`` runs to its end. After each, the sensors are dropped unclosed or closed
    again, and within 1.5 s no worker process or thread is left. Before closing again (the sensors still held, this
    process alive): once close asked the worker to stop (its first statement), the worker is gone within 1.5 s with
    no further call (live lane: a Ctrl-C between the stop flag and the wake left an idle thread waiting forever);
    before that, the sensors still hold it and its finalizer. A stopped worker (SIGSTOP) takes ``close`` down the
    path that kills it."""
    import gc
    import weakref

    if then.startswith("stopped"):  # past close's 0.5 s join, so close kills it, yet short enough for ~30 runs
        monkeypatch.setattr(simsens, "WORKER_EXIT_S", 0.6)
    files = {simsens.__file__, weakref.__file__}
    k = 0
    while True:
        k += 1
        assert k < 400, "close never ran to its end"
        s = slots.create("sensors", "sim", robot=cell, worker=True)
        s.open()
        mine = spawned[-1:]
        if then.startswith("stopped"):
            os.kill(mine[0].pid, signal.SIGSTOP)
        interrupted = _close_interrupted_at(s, k, files)
        t = time.monotonic()
        if then == "closed again":
            w = s._worker
            if w is None or w._stopping:
                assert _all_ended(mine, 1.5) == [], f"a worker outlived a stop asked at line {k} of close"
                assert _courier_threads(1.5) == []
            else:
                assert s._ender is not None and s._ender.alive, f"close let go of a running worker at line {k}"
            t = time.monotonic()
            s.close()
        del s
        gc.collect()
        assert _all_ended(mine, 1.5) == [], f"a worker outlived a Ctrl-C at line {k} of close"
        assert _courier_threads(1.5) == [], f"a courier thread outlived a Ctrl-C at line {k} of close"
        assert time.monotonic() - t < 4.0  # no close hangs: a stopped worker waits its WORKER_EXIT_S, then is killed
        if not interrupted:
            break
    assert k > 20  # every line of the sensors' close, the worker's close and the end of its process


def test_a_ctrl_c_that_cuts_short_the_finalizers_close_still_ends_the_worker(cell, spawned, monkeypatch):
    """The last owner gone: sensors dropped unclosed whose finalizer is cut short by a Ctrl-C (Python reports it
    and goes on, the finalizer spent). The worker's thread sees its sensors are gone and ends the worker itself."""
    import gc

    real = simsens._CameraWorker.close
    cut = []

    def close(self):
        if not cut:
            cut.append(self)
            raise KeyboardInterrupt("injected at the first line of the finalizer's close")
        return real(self)

    monkeypatch.setattr(simsens._CameraWorker, "close", close)
    s = slots.create("sensors", "sim", robot=cell, worker=True)
    s.open()
    mine = spawned[-1:]
    seen = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: seen.append(u.exc_type))
    del s
    gc.collect()
    assert cut and seen == [KeyboardInterrupt]
    del cut[:]
    assert _all_ended(mine, 1.5) == [], "a worker outlived sensors whose finalizer was cut short"
    assert _courier_threads(1.5) == []


@pytest.mark.parametrize("how", ["closed", "killed at once", "stopped, so killed past its wait"])
def test_a_ctrl_c_at_any_line_of_the_end_of_the_process_leaves_it_to_the_next_end(spawned, monkeypatch, how):
    """The end of the worker process on its own: a Ctrl-C at every line of ``_Process.end`` in turn never marks it
    done while the process runs, and the next end (the worker's thread, ``close`` or the interpreter's exit)
    finishes it: the process is gone, its pipes closed, and no process starts after."""
    monkeypatch.setattr(simsens, "WORKER_EXIT_S", 0.2)
    k = 0
    while True:
        k += 1
        assert k < 200, "end never ran to its end"
        p = simsens._Process()
        assert p.spawn()
        fds = [c.fileno() for c in p.conns]
        if how.startswith("stopped"):
            os.kill(p.proc.pid, signal.SIGSTOP)
        tracer, _ = interrupt_at_line(k, {simsens.__file__})
        before = sys.gettrace()
        sys.settrace(tracer)
        try:
            p.end(kill=how == "killed at once")
            interrupted = False
        except KeyboardInterrupt:
            interrupted = True
        finally:
            sys.settrace(before)
        if interrupted:
            p.end()
        assert _all_ended([p.proc], 0.5) == [], f"the process outlived a Ctrl-C at line {k} of its end"
        assert all(c.closed for c in p.conns)
        assert not p.spawn()  # ended: no process starts from here on
        for fd in fds:
            with pytest.raises(OSError):
                os.fstat(fd)
        if not interrupted:
            break
    assert k > 8
