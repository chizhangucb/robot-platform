"""A07 round 1 review: every probe from the review as a test that failed before its fix.

Teleop readings are checked against where the arm is, by joint name (findings 1, 2); reading times are finite and
strictly increasing (3); a session is sealed, cleaned up and indexed on every exit path, Ctrl-C included (6 to 9);
the outcome label can be checked from the raw file (10).
"""

import re
import threading

import numpy as np
import pytest
from collect_kit import teleop_rig
from loop_kit import ROLE

from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.teleop._path import JOINTS, Stamper
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.data.index import Index
from rplat.data.session import SessionReader, SessionWriter
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import ActionPart, ActionSpec, InitialCondition
from rplat.slots import TeleopReading
from rplat.station import snapshot as snap
from rplat.station.collect import TeleopDriver, TeleopRefused, collect_sim_session
from rplat.station.discovery import SimStation, SimWiring
from rplat.station.executor import LoadRefused, PolicyError
from rplat.station.loop import FILE_INDEXED, FILE_NOT_INDEXED, SessionInterrupted, run_sim_session

REVERSED = tuple(reversed(JOINTS))


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


def spec(names=JOINTS, **kw):
    part = {"arm": ROLE, "space": "joint_position", "reference": "absolute", "units": "rad", "components": names}
    return ActionSpec(parts=[ActionPart(**{**part, **kw})])


class Probe:
    """Lane 3's probe: reads HOME (in its own spec order) for ``good`` reads, then misbehaves as ``mode`` says."""

    def __init__(self, mode="none", good=6, names=JOINTS, engaged=True):
        self.mode, self.good, self.names, self.engaged = mode, good, tuple(names), engaged
        self._stamp = Stamper()
        self.n = 0
        self.begun_with = None

    def action_spec(self):
        return spec(self.names)

    def connect(self):
        pass

    def disconnect(self):
        pass

    def begin(self, pose):
        self.begun_with = [float(x) for x in pose]

    def home(self):
        return [HOME[JOINTS.index(n)] for n in self.names]  # HOME by name, in this device's order

    def read(self):
        self.n += 1
        t = self._stamp.now()
        v = self.home()
        if self.n <= self.good:
            return TeleopReading(time_ns=t, values=tuple(v), engaged=self.engaged)
        m = self.mode
        if m == "jump":
            v[0] += 1.5  # 1.5 rad on the pan between two reads
        elif m == "order":
            v = list(reversed(v))  # values in another order than the device's own spec
        elif m == "moon":
            v[0] = 100.0
        elif m == "nan_time":
            return TeleopReading(time_ns=float("nan"), values=tuple(v), engaged=True)
        elif m == "inf_time":
            return TeleopReading(time_ns=float("inf"), values=tuple(v), engaged=True)
        elif m == "bool_time":
            return TeleopReading(time_ns=True, values=tuple(v), engaged=True)
        elif m == "release_after_jump":
            v[0] = 100.0
            return TeleopReading(time_ns=t, values=tuple(v), engaged=self.n == self.good + 1)
        return TeleopReading(time_ns=t, values=tuple(v), engaged=self.engaged)


def drive(tmp_path, dev, episode_s=1.0, **kw):
    """Run one teleop episode; returns (rig, error, every arm write after the first bad read)."""
    r = teleop_rig(tmp_path, dev, episode_s=episode_s, **kw)
    mark: dict = {}
    real_read = dev.read

    def read():  # note how many commands the arm had got when the first bad reading is taken
        if dev.n >= dev.good and "i" not in mark:
            mark["i"] = len(r.robot.sent)
        return real_read()

    dev.read = read
    err = None
    try:
        r.loop.run_episode(ic())
    except PolicyError as e:
        err = e
    r.loop.close()
    r.writer.close()
    writes = [np.asarray(a, dtype=float) for a in list(r.robot.sent)[mark.get("i", len(r.robot.sent)) :]]
    return r, err, writes


def reason(err):
    """The named reason of a teleop refusal, as the stop carries it: raised by the driver, or wrapped by the executor
    as a failed call (``policy call ... failed: TeleopRefused: teleop reading refused (<reason>): ...``)."""
    if isinstance(err, TeleopRefused):
        return err.reason
    m = re.search(r"teleop reading refused \((\w+)\)", str(err or ""))
    return m.group(1) if m else None


def ends(r):
    return [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"]


# ---------------------------------------------------------------- finding 1: a jump or an order mix-up is refused


@pytest.mark.parametrize("mode", ["jump", "order", "moon"])
def test_a_reading_too_far_from_the_last_target_stops_with_a_named_reason_and_moves_nothing(tmp_path, mode):
    r, err, after = drive(tmp_path, Probe(mode))
    assert reason(err) == "jump", err
    assert "bound" in str(err) and r.s0.latched
    assert ends(r) == ["aborted"]
    assert all(np.abs(w - np.asarray(HOME)).max() < 1e-9 for w in after)  # nothing followed the bad reading


def test_a_jump_after_a_released_deadman_is_refused_when_it_engages(tmp_path):
    r, err, after = drive(tmp_path, Probe("release_after_jump"))
    assert reason(err) == "jump"
    assert all(np.abs(w - np.asarray(HOME)).max() < 1e-9 for w in after)


def test_the_first_engaged_reading_must_be_where_the_follower_is(tmp_path):
    class Off(Probe):
        def read(self):
            r = super().read()
            v = list(r.values)
            v[2] += 0.5  # a leader that was never brought to the follower
            return TeleopReading(r.time_ns, tuple(v), True)

    r, err, _ = drive(tmp_path, Off(good=0))
    assert reason(err) == "off_pose" and "follower pose" in str(err)
    assert ends(r) == []  # refused before the first chunk: the episode never started


def test_one_calls_budget_is_system0_max_speed_over_the_call_capped_by_max_step_times_ticks(tmp_path):
    r = teleop_rig(tmp_path, Probe(), steps_per_call=3)
    lim = r.s0.limits
    want = np.minimum(np.asarray(lim.max_speed)[:6] * 3 / 50.0, np.asarray(lim.max_step)[:6] * 3)
    assert np.allclose(r.driver.budget, want)
    r.loop.close()
    r.writer.close()


def test_a_jump_in_collect_ends_aborted_and_is_never_labelled_a_demo(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = collect_sim_session(
        p,
        SimWiring(control_hz=50.0),
        teleop=Probe("jump", good=20),
        episodes=2,
        episode_s=1.0,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
    )
    assert out.stopped and "jump" in out.stopped and out.committed == 0
    eps = Index(p.home / "index").episodes(out.session_id)
    assert [e.end_reason for e in eps] == ["aborted"] and eps[0].labels == () and eps[0].outcome == "unknown"
    assert all(not v for v in out.labels.values())


@pytest.mark.parametrize(
    "bad,why",
    [
        ({"components": JOINTS[:5]}, "joint_names"),
        ({"components": (*JOINTS[:5], "elbow")}, "joint_names"),
        ({"arm": "leader"}, "joint_names"),
        ({"reference": "delta"}, "joint_names"),
        ({"space": "joint_velocity"}, "joint_names"),
        ({"units": "deg"}, "joint_names"),
    ],
)
def test_a_device_whose_joints_cannot_be_matched_by_name_is_refused(bad, why):
    class Dev(Probe):
        def action_spec(self):
            return spec(**bad)

    with pytest.raises(LoadRefused, match=why):
        TeleopDriver(
            Dev(),
            arm=ROLE,
            joints=JOINTS,
            horizon=4,
            dt=0.02,
            clock_ns=lambda: 0,
            max_step=dict.fromkeys(JOINTS, 0.1),
            max_speed=dict.fromkeys(JOINTS, 3.0),
            steps_per_call=2,
        )


def test_a_device_with_two_parts_is_refused():
    class Dev(Probe):
        def action_spec(self):
            one = spec().parts[0]
            return ActionSpec(parts=[one, one.model_copy(update={"arm": "other"})])

    with pytest.raises(LoadRefused, match="parts"):
        TeleopDriver(
            Dev(),
            arm=ROLE,
            joints=JOINTS,
            horizon=4,
            dt=0.02,
            clock_ns=lambda: 0,
            max_step=dict.fromkeys(JOINTS, 0.1),
            max_speed=dict.fromkeys(JOINTS, 3.0),
            steps_per_call=2,
        )


@pytest.mark.parametrize("max_step", [{}, dict.fromkeys(JOINTS, float("nan")), dict.fromkeys(JOINTS, 0.0)])
def test_a_driver_without_a_step_limit_for_every_joint_is_refused(max_step):
    with pytest.raises(ValueError, match="max_step"):
        TeleopDriver(
            Probe(),
            arm=ROLE,
            joints=JOINTS,
            horizon=4,
            dt=0.02,
            clock_ns=lambda: 0,
            max_step=max_step,
            max_speed=dict.fromkeys(JOINTS, 3.0),
            steps_per_call=2,
        )


# ---------------------------------------------------------------- finding 2: joints by name everywhere


def test_a_released_deadman_holds_the_follower_pose_by_name_with_a_reversed_spec(tmp_path):
    dev = Probe(names=REVERSED, engaged=False, good=10**9)
    r, err, _ = drive(tmp_path, dev, episode_s=0.4)
    assert err is None and not r.s0.latched
    human = [f for f in SessionReader(r.path).frames() if f.control_source == "human"]
    assert human and all(np.abs(np.asarray(f.commanded) - np.asarray(HOME)).max() < 0.01 for f in human)
    assert all(np.abs(np.asarray(f.applied) - np.asarray(HOME)).max() < 0.01 for f in human)
    assert np.allclose(dev.begun_with, dev.home(), atol=0.01)  # begin got the pose in the device's own order


def test_a_reversed_spec_device_that_reads_in_its_own_order_is_followed_by_name(tmp_path):
    class Moves(SimLeader):
        def action_spec(self):
            return spec(REVERSED)

        def begin(self, pose):
            super().begin(pose)
            self.begun = tuple(pose)

    target = dict(zip(JOINTS, (0.1, 0.05, 1.3, 0.35, 0.05, 0.02)))
    dev = Moves(waypoints=[tuple(target[n] for n in REVERSED)], speed=0.5, tremor=0.0)
    r = teleop_rig(tmp_path, dev, episode_s=1.5)
    res = r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert res.end_reason == "finished"
    assert np.allclose(dev.begun, [HOME[JOINTS.index(n)] for n in REVERSED], atol=0.01)
    last = [f for f in SessionReader(r.path).frames() if f.control_source == "human"][-1]
    assert np.allclose(last.applied, [target[n] for n in JOINTS], atol=0.01)  # each joint went to its own target


# ---------------------------------------------------------------- finding 3: reading times


@pytest.mark.parametrize("mode", ["nan_time", "inf_time", "bool_time"])
def test_a_reading_time_that_is_not_a_finite_whole_number_stops_the_source(tmp_path, mode):
    r, err, after = drive(tmp_path, Probe(mode))
    assert reason(err) == "time_not_finite", err
    assert ends(r) == ["aborted"] and r.s0.latched
    assert all(np.abs(w - np.asarray(HOME)).max() < 1e-9 for w in after)


def test_nan_times_from_the_first_reading_never_refresh_the_stall_timer(tmp_path):
    r, err, _ = drive(tmp_path, Probe("nan_time", good=0))
    assert reason(err) == "time_not_finite"
    assert r.driver.reads == 0 and ends(r) == []


def test_a_reading_time_that_goes_back_is_refused(tmp_path):
    class Back(Probe):
        def read(self):
            r = super().read()
            return TeleopReading(r.time_ns - (10**9 if self.n > 6 else 0), r.values, True)

    r, err, _ = drive(tmp_path, Back())
    assert reason(err) == "time_not_increasing"


# ---------------------------------------------------------------- the eight bad-teleop probes: named, no command


class Raises(Probe):
    def read(self):
        if self.n >= self.good:
            self.n += 1
            raise OSError("leader bus read failed")
        return super().read()


class Bad(Probe):
    def __init__(self, what):
        super().__init__()
        self.what = what

    def read(self):
        r = super().read()
        if self.n <= self.good:
            return r
        v = list(r.values)
        if self.what == "nan":
            v[1] = float("nan")
        elif self.what == "inf":
            v[2] = float("inf")
        elif self.what == "shape":
            v = v[:5]
        elif self.what == "stall":
            return TeleopReading(1, tuple(v), True)  # a frozen source repeats an old time
        return TeleopReading(r.time_ns, tuple(v), True)


@pytest.mark.parametrize(
    "dev,reason",
    [
        (Raises(), "leader bus read failed"),
        (Bad("stall"), "time_not_increasing"),
        (Bad("nan"), "not_finite"),
        (Bad("inf"), "not_finite"),
        (Bad("shape"), "wrong_shape"),
        (Probe("jump"), "jump"),
        (Probe("order"), "jump"),
        (Probe("nan_time"), "time_not_finite"),
    ],
)
def test_every_bad_teleop_probe_stops_with_a_named_reason_and_sends_no_command(tmp_path, dev, reason):
    r, err, after = drive(tmp_path, dev)
    assert err is not None and reason in str(err), err
    assert ends(r) == ["aborted"] and r.s0.latched
    assert all(np.abs(w - np.asarray(HOME)).max() < 1e-9 for w in after)


def test_a_source_that_stops_answering_is_caught_by_the_stall_guard(tmp_path):
    gate = threading.Event()

    class Stalls(Probe):
        def read(self):
            if self.n >= self.good:
                gate.wait(1.0)
            return super().read()

    r, err, after = drive(tmp_path, Stalls(), episode_s=3.0, stall_s=0.2, threaded=True, real=True)
    gate.set()
    assert reason(err) == "stalled"
    assert all(np.abs(w - np.asarray(HOME)).max() < 1e-9 for w in after)


# ---------------------------------------------------------------- findings 6 to 9: lifetimes


class Tracked:
    """Counts simulator opens and closes, and teleop device connects, for one test."""

    def __init__(self, monkeypatch):
        self.opened, self.closed, self.devices = [], set(), []
        o, c, k = SimStation.open, SimStation.close, SimLeader.connect

        def op(s):
            self.opened.append(s)
            return o(s)

        def cl(s):
            self.closed.add(id(s))
            return c(s)

        def co(d):
            self.devices.append(d)
            return k(d)

        monkeypatch.setattr(SimStation, "open", op)
        monkeypatch.setattr(SimStation, "close", cl)
        monkeypatch.setattr(SimLeader, "connect", co)

    def leaked(self):
        return [s for s in self.opened if id(s) not in self.closed]

    def connected(self):
        return [d for d in self.devices if d.connected]


def collect1(home, **kw):
    kw = {"teleop": "sim_leader", "episodes": 1, "episode_s": 0.2, "sim_time": True, "threaded": False, **kw}
    return collect_sim_session(
        Platform.ephemeral(home),
        SimWiring(control_hz=50.0),
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        **kw,
    )


def files(home):
    idx = Index(home / "index")
    keys = {r["raw_log_key"] for r in idx.rows("session")}
    return (
        [
            (p.name, SessionReader(p).sealed, f"sessions/{p.name}" in keys)
            for p in sorted((home / "sessions").glob("*.mcap"))
        ]
        if (home / "sessions").exists()
        else []
    )


def test_ctrl_c_while_sealing_still_closes_the_sim_and_the_device_and_indexes_the_sealed_file(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)
    real = SessionWriter.close

    def seal_then_ctrl_c(self):
        real(self)
        raise KeyboardInterrupt()

    monkeypatch.setattr(SessionWriter, "close", seal_then_ctrl_c)
    with pytest.raises(SessionInterrupted) as got:
        collect1(tmp_path / "home")
    assert t.leaked() == [] and t.connected() == []
    assert [(s, i) for _, s, i in files(tmp_path / "home")] == [(True, True)]
    assert got.value.result.file_state == FILE_INDEXED and got.value.result.path in str(got.value)


def test_a_seal_whose_chmod_fails_is_sealed_indexed_and_only_warned_about(tmp_path, monkeypatch):
    import os

    real = os.chmod

    def chmod(path, mode):
        if str(path).endswith(".mcap"):
            raise PermissionError(1, "Operation not permitted", str(path))
        return real(path, mode)

    monkeypatch.setattr(os, "chmod", chmod)
    with pytest.warns(UserWarning, match="read-only"):
        out = collect1(tmp_path / "home")
    assert out.stopped is None and out.committed == 1 and out.file_state == FILE_INDEXED
    assert [(s, i) for _, s, i in files(tmp_path / "home")] == [(True, True)]


def test_ctrl_c_during_an_episode_seals_and_indexes_the_session_and_says_where_it_is(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)

    def ctrl_c(_res):
        raise KeyboardInterrupt()

    with pytest.raises(SessionInterrupted) as got:
        collect1(tmp_path / "home", episodes=3, on_episode=ctrl_c)
    res = got.value.result
    assert t.leaked() == [] and t.connected() == []
    assert [(s, i) for _, s, i in files(tmp_path / "home")] == [(True, True)]
    assert res.file_state == FILE_INDEXED and res.committed == 1 and res.labels  # the finished episode is labelled
    assert isinstance(got.value, KeyboardInterrupt) and res.path in str(got.value)


def test_ctrl_c_while_indexing_leaves_it_for_the_next_collect(tmp_path, monkeypatch):
    real = Index.ingest
    calls = {"n": 0}

    def ingest(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise KeyboardInterrupt()
        return real(self, *a, **k)

    monkeypatch.setattr(Index, "ingest", ingest)
    with pytest.raises(SessionInterrupted) as got:
        collect1(tmp_path / "home")
    first = got.value.result
    assert first.file_state == FILE_NOT_INDEXED and "next collect" in str(got.value)
    assert [(s, i) for _, s, i in files(tmp_path / "home")] == [(True, False)]
    again = collect1(tmp_path / "home")
    assert again.caught_up == [first.session_id]
    assert all(i for _, _, i in files(tmp_path / "home"))


def test_ctrl_c_while_cleaning_up_a_refused_setup_still_removes_the_file_and_closes_the_sim(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)

    def ctrl_c(self):
        raise KeyboardInterrupt()

    monkeypatch.setattr(SessionWriter, "abandon", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        collect1(tmp_path / "home", horizon=2, steps_per_call=2)  # refused by the executor after the file exists
    assert t.leaked() == [] and t.connected() == []
    assert files(tmp_path / "home") == []


def test_a_session_writer_that_fails_in_its_constructor_leaves_no_file(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)
    real = SessionWriter.add_stream

    def fail(self, topic, **kw):
        monkeypatch.setattr(SessionWriter, "add_stream", real)
        raise RuntimeError("disk full while registering streams")

    monkeypatch.setattr(SessionWriter, "add_stream", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        collect1(tmp_path / "home")
    assert files(tmp_path / "home") == [] and t.leaked() == [] and t.connected() == []


def test_ctrl_c_in_an_a06_run_also_seals_indexes_and_closes(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)

    def ctrl_c(_res):
        raise KeyboardInterrupt()

    with pytest.raises(SessionInterrupted) as got:
        run_sim_session(
            Platform.ephemeral(tmp_path / "home"),
            SimWiring(control_hz=50.0),
            episodes=2,
            policy_name="scripted",
            episode_s=0.3,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
            on_episode=ctrl_c,
        )
    assert t.leaked() == []
    assert [(s, i) for _, s, i in files(tmp_path / "home")] == [(True, True)]
    assert got.value.result.file_state == FILE_INDEXED


def test_a_refused_a06_setup_leaves_no_file_and_no_live_sim(tmp_path, monkeypatch):
    t = Tracked(monkeypatch)
    with pytest.raises(ValueError, match="steps_per_call"):  # refused after the simulator is open
        run_sim_session(
            Platform.ephemeral(tmp_path / "home"),
            SimWiring(control_hz=50.0),
            episodes=1,
            policy_name="scripted",
            steps_per_call=5,
            horizon=2,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
        )
    assert t.leaked() == [] and files(tmp_path / "home") == []


# ---------------------------------------------------------------- finding 10: an outcome can be checked from the file


def test_the_outcome_label_can_be_checked_from_the_raw_file(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = collect_sim_session(
        p,
        SimWiring(control_hz=50.0),
        teleop="scripted_expert",
        episodes=2,
        episode_s=8.0,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
    )
    assert out.committed == 2
    idx = Index(p.home / "index")
    for e in SessionReader(out.path).events():
        if e["type"] != "episode_end":
            continue
        ev = e["data"]["outcome_evidence"]
        assert len(ev["ball_pos"]) == 3 and len(ev["tray_pos"]) == 3 and ev["ball_speed"] >= 0
        assert ev["outcome"] == ("success" if ev["in_tray"] else "failure")
        assert idx.episode(e["episode_id"]).outcome == ev["outcome"]  # the label is what the file says


def test_with_defaults_an_a06_episode_end_records_nothing_new_but_its_outcome_evidence(tmp_path):
    """S3 round 2: ``rplat run`` records the outcome it reads (``task_success()``) as ``outcome_evidence``, so a run
    cut before its outcomes reach the index gets them back from catch-up. Nothing else new is recorded."""
    out = run_sim_session(
        Platform.ephemeral(tmp_path / "home"),
        SimWiring(control_hz=50.0),
        episodes=1,
        policy_name="scripted",
        episode_s=0.3,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
    )
    data = [e["data"] for e in SessionReader(out.path).events() if e["type"] == "episode_end"]
    assert data and all(set(d) <= {"episode_id", "reason", "outcome_evidence"} for d in data)
    assert all(
        d["outcome_evidence"] == {"outcome": o.outcome} for d, o in zip(data, out.episodes) if "outcome_evidence" in d
    )
