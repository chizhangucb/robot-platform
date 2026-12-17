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
import time

import numpy as np
import pytest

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
    read, and its pictures equal what the caller's thread draws from that same state."""
    draw = slots.create("renderer", "flat")
    taken = {}
    for k in range(40):
        _move(cell, k)
        got = worker_sensors.read()
        taken[worker_sensors._worker.posted] = (cell.scene_state(), worker_sensors._now_ns())
        f = worker_sensors.latest_frame
        assert [got[f"cam_{r}"].capture_time_ns for r in ROLES] == [f.capture_ns] * 3
        assert all(got[f"cam_{r}"].receive_time_ns >= f.capture_ns for r in ROLES)
        time.sleep(0.005)
    assert worker_sensors.wait_for_frame(5.0)
    f = worker_sensors.latest_frame
    state, _ = taken[f.n]
    assert f.sim_time == state["time"] == float(cell.data.time)
    copy = Sim6Arm.drawing(cell.model)
    copy.show(state)
    for i, role in enumerate(ROLES):
        want = draw.render(copy, role, 160, 120)
        assert np.array_equal(f.images[i], want), role
    # and a frame read later keeps its own capture time: the reads after it are not its capture
    assert f.capture_ns < worker_sensors._now_ns()
    assert worker_sensors.read()["cam_front"].capture_time_ns == f.capture_ns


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
    real = simsens._CameraWorker.__init__

    def spy(self, *a, **kw):
        real(self, *a, **kw)
        seen.append(self._proc.pid)

    monkeypatch.setattr(simsens._CameraWorker, "__init__", spy)
    s = slots.create("sensors", "sim", robot=cell, renderer="fake", worker=True)  # the fake reads observe(): refused
    with pytest.raises(RuntimeError, match="no frame"):
        s.open()
    assert seen and _gone_within(seen[0], 3.0)
    with pytest.raises(RuntimeError, match="not open"):
        s.read()


def test_the_worker_is_out_of_reach_of_the_terminals_stop_signals(worker_sensors):
    """A Ctrl-C at the terminal goes to the whole foreground process group: the worker is in a session of its own,
    so only its parent ends it."""
    pid = _pid(worker_sensors)
    assert os.getsid(pid) == pid != os.getsid(0)
    assert os.getpgid(pid) != os.getpgid(0)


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
