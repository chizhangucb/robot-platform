"""The control loop with sim cameras on their own clock (CHI-1155).

A session on real time draws sim6's cameras in a worker process: the tick reads the newest finished frame and never
draws. The recording stays true: a frame read again is recorded once, under its own capture time; a frame from the
past is refused; the episode still commits with every camera caught up; a stop never waits for the worker; the worker
is gone when the run ends, however it ends. A session on sim time keeps drawing on the loop's thread, the same every
run.
"""
import os
import signal
import subprocess
import time

import pytest
from _helpers.interrupts import interrupt_at_line
from loop_kit import ROLE, rig

from rplat import slots
from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.sensors import sim as simsens
from rplat.data.gate import gate_session
from rplat.data.session import COMMITS, SessionReader, camera_topic
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import InitialCondition
from rplat.station import discovery
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import SensorsFailed, Stopped, run_sim_session

CAMS = ("cam_overhead", "cam_front", "cam_wrist")


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture
def workers(monkeypatch):
    """Every camera worker process started in the test, by pid."""
    pids = []
    real = simsens._Process.spawn

    def spy(self):
        started = real(self)
        if started:
            pids.append(self.proc)
        return started

    monkeypatch.setattr(simsens._Process, "spawn", spy)
    yield pids
    for p in pids:
        if p.poll() is None:
            p.kill()


def _session(tmp_path, **kw):
    kw = {"episodes": 2, "episode_s": 0.6, "policy_name": "scripted", **kw}
    return run_sim_session(Platform.ephemeral(tmp_path / "home"), SimWiring(control_hz=50.0),
                           workspace_id=snap.LOCAL_WORKSPACE_ID, allow_fakes=True, **kw)


def _camera_times(path) -> dict[str, list[int]]:
    rd = SessionReader(path)
    return {c: [m.log_time_ns for m in rd.messages([camera_topic(c)])] for c in CAMS}


def test_a_real_time_session_draws_its_cameras_in_a_worker_and_records_them_true(tmp_path, workers):
    r = _session(tmp_path)
    assert r.stopped is None and len(r.episodes) == 2 and len(workers) == 1
    assert workers[0].poll() is not None  # the run ended: so did its worker
    times = _camera_times(r.path)
    for c, ts in times.items():
        assert len(ts) > 20 and ts == sorted(set(ts)), c  # each frame once, in capture order
    rd = SessionReader(r.path)
    commits = [e for e in rd.events() if e["topic"] == COMMITS and e["type"] == "episode_commit"]
    assert len(commits) == 2 and all(e["data"]["late_streams"] == [] for e in commits), commits
    rep = gate_session(r.path)
    # the recording is true: in order, stamped at capture, fresh, whole. How many frames a second the worker draws
    # is the machine's (``stream_rate`` names a camera that delivered less than its nominal rate, as it would a
    # real one): not asserted here, where other jobs may share the machine
    status = {c.name: c.status for c in rep.checks}
    assert {k: v for k, v in status.items() if k != "stream_rate"} == {
        "repeated_frames": "pass", "frame_age": "pass", "missing_fields": "pass", "timestamp_order": "pass",
        "warm_up": "pass"}, rep.render()


def test_a_sim_time_session_draws_on_the_loops_thread_the_same_every_run(tmp_path, workers):
    a = _session(tmp_path / "a", sim_time=True, threaded=False, episodes=1)
    b = _session(tmp_path / "b", sim_time=True, threaded=False, episodes=1)
    assert workers == []

    def frames(path):
        rd = SessionReader(path)
        return [bytes(m.data["data"]) for m in rd.messages([camera_topic("cam_front")])]

    assert frames(a.path) == frames(b.path) and len(frames(a.path)) > 20


def test_the_four_real_time_session_runners_and_only_they_ask_for_the_worker():
    import inspect

    from rplat.rescue import escalation, takeover
    from rplat.station import collect, loop

    for mod in (loop, collect, takeover, escalation):
        src = inspect.getsource(mod)
        assert "SimStation(wiring, allow_fakes, clock=clock.seconds, camera_worker=clock.real)" in src, mod.__name__
    assert inspect.signature(discovery.SimStation).parameters["camera_worker"].default is False


class _OwnClock:
    """Wraps the sim sensors so every camera hands over its last frame again on every other read, as a camera on its
    own clock does when the loop reads faster than it captures."""

    def __init__(self, inner, back_in_time_at: int | None = None):
        self.inner, self.n, self.last, self.back = inner, 0, None, back_in_time_at

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def read(self):
        self.n += 1
        got = self.inner.read()
        if self.last is not None and self.n % 2 == 0:
            got = {**got, **{k: v for k, v in self.last.items() if k in CAMS}}
        if self.back is not None and self.n == self.back:
            first = self.first
            got = {**got, **{k: first[k] for k in CAMS}}
        if self.n == 1:
            self.first = got
        self.last = got
        return got


def test_a_frame_read_again_is_recorded_once_under_its_own_capture_time(tmp_path):
    r = rig(tmp_path, sensors=True, episode_s=0.4)
    r.loop.sensors = _OwnClock(r.loop.sensors)
    r.loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: list(HOME)}))
    r.loop.close()
    r.writer.close()
    times = _camera_times(r.path)
    steps = len(list(r.read().messages([f"/arm/{ROLE}/joint_states"])))
    for c, ts in times.items():
        assert ts == sorted(set(ts)) and steps // 2 - 2 <= len(ts) <= steps // 2 + 2, (c, len(ts), steps)
    rep = gate_session(r.path)
    assert [c.status for c in rep.checks if c.name == "timestamp_order"] == ["pass"], rep.render()
    # every observation a chunk names is a message in the file
    rd = r.read()
    recorded = {(m.topic, m.log_time_ns, m.sequence) for c in CAMS for m in rd.messages([camera_topic(c)])}
    named = [o for m in rd.messages(["/policy/chunk"]) for o in zip(m.data["obs_topics"], m.data["obs_log_time"],
                                                                     m.data["obs_sequence"]) if o[0].startswith("/camera")]
    assert all(tuple(o) in recorded for o in named)


def test_a_frame_from_before_one_already_recorded_ends_the_episode_held(tmp_path):
    r = rig(tmp_path, sensors=True, episode_s=0.4)
    r.loop.sensors = _OwnClock(r.loop.sensors, back_in_time_at=9)
    with pytest.raises(SensorsFailed, match="came after one captured"):  # one named line at a command
        r.loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: list(HOME)}))
    assert r.s0.latched  # held: an abnormal exit


def test_a_stop_never_waits_for_the_camera_worker(tmp_path, workers):
    """A stop latch during an episode: the episode ends at once, its commit does not wait for a camera (it lists the
    cameras that had not caught up instead), and the worker is never asked to finish a frame."""
    r = rig(tmp_path, sensors=True, episode_s=2.0)
    sens = slots.create("sensors", "sim", robot=r.robot, rate_hz=50.0, clock=r.clock.seconds, worker=True)
    sens.open()
    waited = []
    real_wait = sens.wait_for_frame
    sens.wait_for_frame = lambda t: waited.append(t) or real_wait(t)
    r.loop.sensors = sens
    os.kill(workers[0].pid, signal.SIGSTOP)  # a worker stuck mid frame: a stop must not care
    n = [0]
    real_read = r.loop._read

    def read(record=True):
        n[0] += 1
        if n[0] == 30:
            r.s0.latch.set("a stop button")
        return real_read(record)

    r.loop._read = read
    t = time.monotonic()
    try:
        with pytest.raises(Stopped):
            r.loop.run_episode(InitialCondition(seed=0, arm_start={ROLE: list(HOME)}))
        assert waited == []  # never asked to finish a frame after the stop
        # the commit's own wait (here on a sim clock that stands still: its 2 s wall deadline), never the worker's
        assert time.monotonic() - t < 4.0
    finally:
        os.kill(workers[0].pid, signal.SIGCONT)
        sens.close()
    assert workers[0].poll() is not None


def test_a_ctrl_c_mid_session_seals_the_file_and_ends_the_worker(tmp_path, workers, monkeypatch):
    from rplat.station import loop as L

    n = [0]
    real_read = L.ControlLoop._read

    def read(self, record=True):
        n[0] += 1
        if n[0] == 40:
            os.kill(os.getpid(), signal.SIGINT)
        return real_read(self, record)

    monkeypatch.setattr(L.ControlLoop, "_read", read)
    with pytest.raises(KeyboardInterrupt):
        _session(tmp_path, episodes=3, episode_s=2.0)
    assert len(workers) == 1 and workers[0].poll() is not None
    sessions = list((tmp_path / "home" / "sessions").glob("*.mcap"))
    assert len(sessions) == 1 and SessionReader(sessions[0]).sealed


def test_a_hung_camera_worker_ends_the_episode_held_by_name_and_the_run_still_ends_clean(tmp_path, workers,
                                                                                         monkeypatch):
    monkeypatch.setattr(simsens, "WORKER_STALL_S", 0.3)
    from rplat.station import loop as L

    n = [0]
    real_read = L.ControlLoop._read

    def read(self, record=True):
        n[0] += 1
        if n[0] == 25:
            os.kill(workers[0].pid, signal.SIGSTOP)
        return real_read(self, record)

    monkeypatch.setattr(L.ControlLoop, "_read", read)
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="has not answered"):
        _session(tmp_path, episodes=2, episode_s=3.0)
    assert time.monotonic() - t < 20
    assert workers[0].poll() is not None  # killed by the close, stopped as it was
    sessions = list((tmp_path / "home" / "sessions").glob("*.mcap"))
    assert len(sessions) == 1 and SessionReader(sessions[0]).sealed
    ends = [e["data"]["reason"] for e in SessionReader(sessions[0]).events() if e["type"] == "episode_end"]
    assert ends == ["aborted"]


def test_a_stop_during_the_end_of_episode_frame_wait_ends_that_wait_at_once():
    """The episode's end waits for the worker's frame of that moment in short steps: a stop that lands meanwhile ends
    the wait within a step, never after ``FRESH_FRAME_WAIT_S``."""
    import threading
    from types import SimpleNamespace

    from rplat.station import loop as L

    s0 = SimpleNamespace(latched=False)
    asked = []

    def wait_for_frame(timeout_s):  # a worker that never finishes the frame
        asked.append(timeout_s)
        time.sleep(timeout_s)
        return False

    stub = SimpleNamespace(s0=s0, sensors=SimpleNamespace(worker=True, wait_for_frame=wait_for_frame))
    threading.Timer(0.05, lambda: setattr(s0, "latched", True)).start()
    t = time.monotonic()
    assert L.ControlLoop._fresh_frame(stub) is False
    assert time.monotonic() - t < 0.05 + 5 * L.FRESH_FRAME_STEP_S + 0.05 < L.FRESH_FRAME_WAIT_S
    assert asked and max(asked) <= L.FRESH_FRAME_STEP_S


@pytest.mark.parametrize("command", ["collect", "run"])
def test_a_camera_that_fails_mid_run_is_one_named_line_at_the_command_not_a_traceback(tmp_path, monkeypatch, command):
    """Round 1: a camera worker that died printed a full traceback through ``rplat collect``. Now the loop names a
    failed sensor read (``SensorsFailed``) and the command says it in one line, with the session's state."""
    from typer.testing import CliRunner

    from rplat.cli import build_app

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    n = [0]
    real = simsens.SimSensors.read

    def read(self):
        n[0] += 1
        if n[0] > 30:
            raise RuntimeError("sim cameras: the camera worker exited with status -9")
        return real(self)

    monkeypatch.setattr(simsens.SimSensors, "read", read)
    args = (["collect", "--station", "sim6", "--teleop", "scripted_expert"] if command == "collect"
            else ["run", "--station", "sim6", "--policy", "scripted"])
    r = CliRunner().invoke(build_app(), [*args, "-n", "1", "--episode-s", "2", "--sim-time"])
    assert r.exit_code == 1, r.output
    assert not isinstance(r.exception, RuntimeError), r.exception
    assert "Traceback" not in r.output
    line = next(x for x in r.output.splitlines() if "sensors failed" in x)
    assert line == "stopped, the station's sensors failed: sim cameras: the camera worker exited with status -9"
    assert "sealed" in r.output


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")  # one lands in a finalizer
def test_a_ctrl_c_at_any_line_of_the_stations_close_in_a_session_leaves_no_worker_and_no_hang(tmp_path, workers,
                                                                                             monkeypatch):
    """Round 2 (Codex): a Ctrl-C at the first line of the camera worker's close, as the session closed its station,
    left the worker running after the session, a collection and 1.5 s. Here it lands at every line of the station's
    close in turn (the station's, the sensors', the worker's, the end of its process), until one session closes it
    whole: each session ends (raising the interrupt) within its bound, its file sealed and indexed, and within 1.5 s
    of a collection the worker is gone."""
    import gc
    import sys
    import weakref

    from rplat.data.index import Index

    files = {simsens.__file__, weakref.__file__, discovery.__file__}
    real = discovery.SimStation.close
    at = [0]
    landed = []

    def close(self):
        if getattr(self.sensors, "_worker", None) is None:  # no worker (the station's checks): closed as it is
            return real(self)
        tracer, _ = interrupt_at_line(at[0], files)
        before = sys.gettrace()
        sys.settrace(tracer)
        try:
            return real(self)
        except KeyboardInterrupt:
            landed.append(at[0])
            raise
        finally:
            sys.settrace(before)

    monkeypatch.setattr(discovery.SimStation, "close", close)
    k = 0
    while True:
        k += 1
        assert k < 400, "the station's close never ran to its end"
        at[0] = k
        home = tmp_path / f"k{k}"
        t = time.monotonic()
        try:
            run_sim_session(Platform.ephemeral(home), SimWiring(control_hz=50.0), workspace_id=snap.LOCAL_WORKSPACE_ID,
                            allow_fakes=True, episodes=1, episode_s=0.1, policy_name="scripted")
        except KeyboardInterrupt:
            assert landed[-1:] == [k]
        took = time.monotonic() - t
        gc.collect()
        assert len(workers) == k
        try:
            workers[-1].wait(1.5)
        except subprocess.TimeoutExpired:
            pytest.fail(f"a worker outlived its session after a Ctrl-C at line {k} of the station's close")
        assert took < 15, f"the session took {took:.1f} s after a Ctrl-C at line {k} of the station's close"
        sessions = list((home / "sessions").glob("*.mcap"))
        assert len(sessions) == 1 and SessionReader(sessions[0]).sealed
        assert len(Index(home / "index").rows("session")) == 1
        if landed[-1:] != [k]:
            break
    assert k > 25  # every line of the station's close, the sensors', the worker's and the end of its process
