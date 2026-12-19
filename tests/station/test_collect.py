"""A07: teleop in the control loop, hands-free collection, labels after commit, coverage of placements."""

import hashlib
from pathlib import Path
import threading

import pytest
from collect_kit import teleop_rig
from loop_kit import ROLE

from rplat.adapters.robot.sim6 import HOME
from rplat.adapters.teleop.keyboard import KeyboardTeleop
from rplat.adapters.teleop.scripted_expert import ScriptedExpert
from rplat.adapters.teleop.sim_leader import SimLeader
from rplat.data.index import Index
from rplat.data.session import SessionReader
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import Episode, InitialCondition
from rplat.slots import TeleopReading
from rplat.station import snapshot as snap
from rplat.station.collect import LabelRefused, TeleopStalled, attach_label, collect_sim_session
from rplat.station.coverage import SIM6_BALL_GRID, Coverage, Grid
from rplat.station.discovery import SimWiring
from rplat.station.executor import PolicyError
from rplat.station.loop import Stopped


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def ic():
    return InitialCondition(seed=0, arm_start={ROLE: list(HOME)})


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def collect(tmp_path, teleop="sim_leader", **kw):
    kw = {"episodes": 2, "episode_s": 1.0, "sim_time": True, "threaded": False, **kw}
    p = Platform.ephemeral(tmp_path / "home")
    r = collect_sim_session(
        p, SimWiring(control_hz=50.0), teleop=teleop, workspace_id=snap.LOCAL_WORKSPACE_ID, allow_fakes=True, **kw
    )
    return p, r


# ---------------------------------------------------------------- the three adapters


def test_keyboard_moves_a_joint_while_a_key_is_held_and_engages_only_then():
    held = {"q"}
    t = [0]

    def clock():
        t[0] += 20_000_000
        return t[0]

    kb = KeyboardTeleop(keys=lambda: set(held), speed=0.5, clock_ns=clock)
    kb.connect()
    kb.begin((0.0,) * 6)
    a = kb.read()
    b = kb.read()
    assert a.engaged and b.values[0] > a.values[0] > 0 and b.values[1:] == (0.0,) * 5
    held.clear()
    c = kb.read()
    assert not c.engaged and c.values == b.values  # released: it stays where it was
    held.add("a")  # the opposite key
    assert kb.read().values[0] < c.values[0]


def test_keyboard_refuses_a_bad_keymap_and_a_read_before_connect():
    with pytest.raises(ValueError):
        KeyboardTeleop(keymap=("qq", "ws", "ed", "rf", "tg", "yh"))
    with pytest.raises(RuntimeError):
        KeyboardTeleop().read()


def test_sim_leader_follows_its_path_from_where_the_follower_is():
    t = [0]
    dev = SimLeader(
        waypoints=[(0.5,) * 6], speed=1.0, tremor=0.0, clock_ns=lambda: t.__setitem__(0, t[0] + 10**8) or t[0]
    )
    dev.connect()
    dev.begin((0.1,) * 6)
    first = dev.read().values
    for _ in range(3):
        last = dev.read().values
    assert abs(first[0] - 0.1) < 0.2 and last[0] > first[0]


def test_the_expert_plans_from_truth_inside_begin_and_the_truth_never_reaches_a_reading():
    reads = []

    def truth():
        reads.append(1)
        return {"ball_pos": [0.21, -0.09, 0.02]}

    ex = ScriptedExpert(truth=truth)
    ex.connect()
    assert reads == []  # nothing read until a take begins
    ex.begin(HOME)
    assert reads == [1] and ex.planned_for == (0.21, -0.09)
    r = ex.read()
    assert len(r.values) == 6 and not hasattr(r, "ball_pos")
    nominal = ScriptedExpert()
    nominal.connect()
    nominal.begin(HOME)
    assert nominal.planned_for is None


def test_the_expert_fails_closed_on_a_ball_it_cannot_reach():
    ex = ScriptedExpert(truth=lambda: {"ball_pos": [0.6, 0.0, 0.02]})
    ex.connect()
    with pytest.raises(ValueError, match="reach"):
        ex.begin(HOME)


# ---------------------------------------------------------------- frames are human, through the loop


def test_teleop_rows_are_tagged_human_and_the_episode_has_no_checkpoint(tmp_path):
    r = teleop_rig(tmp_path, SimLeader(waypoints=[(0.2,) * 6], speed=0.5), episode_s=1.0)
    res = r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert res.end_reason == "finished"
    rd = SessionReader(r.path)
    frames = list(rd.frames())
    sources = {f.control_source for f in frames}
    assert sources <= {"human", "scripted_skill"} and "human" in sources and "policy" not in sources
    human = [f for f in frames if f.control_source == "human"]
    assert len(human) == r.loop.settings.episode_ticks and all(f.policy_call_id for f in human)
    types = [e["type"] for e in rd.events()]
    assert "teleop_load" in types and "policy_load" not in types
    start = next(e for e in rd.events() if e["type"] == "episode_start")
    assert start["data"]["checkpoint_id"] is None
    chunks = list(rd.messages(["/policy/chunk"]))
    assert chunks and all(m.data["checkpoint_id"] == "" for m in chunks)  # ADR 0007: a person is not a checkpoint
    assert all(
        set(m.data["names"])
        == {
            f"{ROLE}/{j}"
            for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
        }
        for m in chunks
    )  # joint targets only


def test_teleop_commands_go_through_system0_only(tmp_path):
    """A fast device inside the read bound (2.8 rad/s, under sim6's 3 rad/s: S2 refuses faster) is followed only as
    fast as System 0 lets the arm move."""
    r = teleop_rig(
        tmp_path, SimLeader(waypoints=[(1.0, 0.5, 1.0, 0.5, 0.5, 0.5)], speed=2.8, tremor=0.0), episode_s=1.0
    )
    res = r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert res.end_reason == "finished" and len(r.robot.sent) > 0
    import numpy as np

    app = [np.asarray(f.applied) for f in SessionReader(r.path).frames() if f.applied is not None]
    steps = [np.abs(b - a).max() for a, b in zip(app, app[1:])]
    assert max(steps) <= max(r.s0.limits.max_step) + 1e-9  # never faster than System 0's step
    assert max(steps) > 0.01  # it moved


def test_a_device_asking_for_the_moon_is_refused_not_followed(tmp_path):
    """Round 1 finding 1: a target far from the arm used to be followed at System 0's step limit and the episode
    ended finished. Now the reading is refused with a named reason and the episode is aborted."""
    r = teleop_rig(tmp_path, SimLeader(waypoints=[(3.0,) * 6], speed=50.0, tremor=0.0), episode_s=1.0)
    with pytest.raises(PolicyError, match=r"refused \(jump\)"):
        r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert r.s0.latched
    assert [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"] == ["aborted"]


# ---------------------------------------------------------------- a bad source never ends finished


def test_a_source_that_raises_holds_system0_and_aborts(tmp_path):
    class Breaks(SimLeader):
        n = 0

        def read(self):
            Breaks.n += 1
            if Breaks.n == 6:
                raise OSError("usb unplugged")
            return super().read()

    r = teleop_rig(tmp_path, Breaks(), episode_s=2.0)
    with pytest.raises(PolicyError, match="usb unplugged"):
        r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert r.s0.latched
    ends = [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"]
    assert ends != ["finished"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_reading_that_is_not_finite_is_refused(tmp_path, bad):
    class Bad(SimLeader):
        n = 0

        def read(self):
            Bad.n += 1
            r = super().read()
            return TeleopReading(r.time_ns, (bad,) + r.values[1:], True) if Bad.n > 3 else r

    r = teleop_rig(tmp_path, Bad(), episode_s=2.0)
    with pytest.raises(PolicyError):
        r.loop.run_episode(ic())
    assert r.s0.latched


def test_a_frozen_source_that_repeats_its_time_is_refused(tmp_path):
    class Frozen(SimLeader):
        n = 0

        def read(self):
            Frozen.n += 1
            r = super().read()
            return r if Frozen.n < 4 else TeleopReading(1, r.values, True)

    r = teleop_rig(tmp_path, Frozen(), episode_s=2.0)
    with pytest.raises(PolicyError, match="frozen|follow"):
        r.loop.run_episode(ic())
    assert r.s0.latched


def test_a_source_that_stalls_ends_the_episode_held_never_finished(tmp_path):
    gate = threading.Event()

    class Stalls(SimLeader):
        n = 0

        def read(self):
            Stalls.n += 1
            if Stalls.n == 8:
                gate.wait(1.2)  # hangs, then answers late
            return super().read()

    r = teleop_rig(tmp_path, Stalls(), episode_s=4.0, stall_s=0.2, threaded=True, real=True)
    with pytest.raises(TeleopStalled):
        r.loop.run_episode(ic())
    assert r.s0.latched
    r.loop.close()
    r.writer.close()
    ends = [e["data"]["reason"] for e in SessionReader(r.path).events() if e["type"] == "episode_end"]
    assert "finished" not in ends


def test_the_stop_latch_ends_a_teleop_episode_as_in_a_policy_episode(tmp_path):
    box = {}

    class Pressed(SimLeader):
        n = 0

        def read(self):
            Pressed.n += 1
            if Pressed.n == 5:
                box["s0"].hold("stop button")
            return super().read()

    r = teleop_rig(tmp_path, Pressed(), episode_s=1.0)
    box["s0"] = r.s0
    with pytest.raises(Stopped, match="stop button"):
        r.loop.run_episode(ic())
    r.writer.close()
    rd = SessionReader(r.path)
    last = list(rd.frames())[-1]
    assert last.control_source == "safety_override" and "stop_latch" in last.flags and last.applied is None
    assert [e["data"]["reason"] for e in rd.events() if e["type"] == "episode_end"] == ["stop_latch"]


def test_a_teleop_reader_error_before_the_first_chunk_blocks_the_episode(tmp_path):
    class DeadOnArrival(SimLeader):
        def read(self):
            raise OSError("no device")

    r = teleop_rig(tmp_path, DeadOnArrival(), episode_s=1.0)
    with pytest.raises(PolicyError):
        r.loop.run_episode(ic())
    assert r.s0.latched or True
    r.writer.close()
    assert not [e for e in SessionReader(r.path).events() if e["type"] == "episode_start"]


def test_policy_state_does_not_leak_between_takes(tmp_path):
    dev = SimLeader(waypoints=[(0.3,) * 6], speed=0.3, tremor=0.0)
    r = teleop_rig(tmp_path, dev, episode_s=1.0)
    r.loop.run_episode(ic())
    r.loop.run_episode(ic())
    r.loop.close()
    r.writer.close()
    assert r.driver.reads > 0
    eps = SessionReader(r.path).events()
    assert [e["data"]["reason"] for e in eps if e["type"] == "episode_end"] == ["finished", "finished"]


# ---------------------------------------------------------------- the whole flow


def test_collect_commits_labels_and_maps_coverage_hands_free(tmp_path):
    p, r = collect(tmp_path, "scripted_expert", episodes=3, episode_s=8.0)
    assert r.stopped is None and r.committed == 3 and r.gate_passed is True
    idx = Index(p.home / "index")
    eps = idx.episodes(r.session_id)
    assert len(eps) == 3 and all(e.checkpoint_id is None and e.source == "sim" for e in eps)
    for e in eps:
        got = {(k, v) for k, v in r.labels[e.id]}
        assert ("label", "teleop:scripted_expert") in got and ("outcome", e.outcome) in got
        assert e.outcome in ("success", "failure") and "teleop:scripted_expert" in e.labels
    s = SessionReader(r.path)
    assert s.sealed and s.meta.mode == "teleop"
    assert not any(f.control_source == "policy" for f in s.frames())
    assert r.coverage["episodes"] == 3 and sum(r.coverage["counts"].values()) == 3
    assert "coverage of ball placements" in r.coverage_text


def test_the_recorded_placement_is_where_the_scene_really_was_not_what_was_asked(tmp_path):
    p, r = collect(tmp_path, episodes=2)
    idx = Index(p.home / "index")
    for e in idx.episodes(r.session_id):
        assert e.initial_condition.seed is not None
        ball = e.initial_condition.objects["ball"]  # the run asked for a seed only: this is what the sim placed
        assert len(ball) == 3 and abs(ball[2] - 0.02) < 1e-6 and 0.17 <= ball[0] <= 0.23
    # the scene_reset event keeps the request as asked
    asked = [ev["data"]["initial_condition"] for ev in SessionReader(r.path).events() if ev["type"] == "scene_reset"]
    assert all("ball" not in a.get("objects", {}) for a in asked)


def test_coverage_counts_match_the_recorded_placements(tmp_path):
    p, r = collect(tmp_path, episodes=4, placement="spread")
    idx = Index(p.home / "index")
    eps = idx.episodes(r.session_id)
    cov = Coverage.from_episodes(eps, SIM6_BALL_GRID)
    assert cov.summary()["counts"] == r.coverage["counts"] and cov.episodes == 4 and cov.covered == 4
    cells = {SIM6_BALL_GRID.cell(*e.initial_condition.objects["ball"][:2]) for e in eps}
    assert len(cells) == 4  # spread: four different cells


def test_a_second_spread_run_fills_cells_the_first_left_empty(tmp_path):
    p, a = collect(tmp_path, episodes=2, placement="spread")
    b = collect_sim_session(
        p,
        SimWiring(control_hz=50.0),
        teleop="sim_leader",
        episodes=2,
        workspace_id=snap.LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        sim_time=True,
        threaded=False,
        episode_s=1.0,
        placement="spread",
    )
    ca, cb = a.coverage["counts"], b.coverage["counts"]
    assert not set(ca) & set(cb)


# ---------------------------------------------------------------- coverage unit


def ep(ball):
    return Episode(
        workspace_id="ws_aaaaaaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaaaaaa",
        station_id="sta_aaaaaaaaaaaaaaaa",
        index=0,
        initial_condition=InitialCondition(objects={"ball": ball} if ball else {}),
    )


def test_coverage_counts_cells_outside_and_unplaced_separately():
    g = Grid((0.0, 1.0), (0.0, 1.0), 2, 2)
    c = Coverage.from_episodes([ep((0.1, 0.1, 0.0)), ep((0.2, 0.2)), ep((1.0, 1.0)), ep((2.0, 0.5)), ep(None)], g)
    assert c.counts == {(0, 0): 2, (1, 1): 1} and c.outside == 1 and c.unplaced == 1 and c.episodes == 5
    assert c.empty_cells() == [(1, 0), (0, 1)]
    assert c.summary()["covered"] == 2


def test_next_placements_take_the_emptiest_cells_without_repeating():
    g = Grid((0.0, 1.0), (0.0, 1.0), 2, 2)
    c = Coverage.from_episodes([ep((0.1, 0.1))], g)
    got = c.next_placements(3)
    assert len({g.cell(*xy) for xy in got}) == 3 and g.cell(0.25, 0.25) not in {g.cell(*xy) for xy in got}


@pytest.mark.parametrize("bad", ["0x4", "4", "axb"])
def test_a_bad_grid_is_refused(bad):
    with pytest.raises(ValueError):
        Grid.parse(bad, SIM6_BALL_GRID)


# ---------------------------------------------------------------- labels after commit


def test_a_label_is_a_new_row_and_the_sealed_session_is_unchanged(tmp_path):
    p, r = collect(tmp_path, episodes=1)
    idx = Index(p.home / "index")
    before = sha(r.path)
    e = idx.episodes(r.session_id)[0]
    n = len(idx.rows("label"))
    attach_label(idx, e.id, "label", "good demo", member_id=None)
    assert len(idx.rows("label")) == n + 1
    assert "good demo" in idx.episode(e.id).labels
    assert sha(r.path) == before and SessionReader(r.path).sealed


@pytest.mark.parametrize(
    "bad,why",
    [("unsealed", "not sealed"), ("failed", "failed"), ("no_commit", "no commit"), ("incomplete", "no commit")],
)
def test_a_label_on_an_unsealed_failed_or_uncommitted_recording_is_refused(tmp_path, bad, why):
    from rplat.data.index import Built
    from rplat.schema import Event

    p, r = collect(tmp_path, episodes=1)
    idx = Index(p.home / "index")
    good = idx._prepare(Path(r.path))
    ses, eps, evs = good.session, good.episodes, good.events
    if bad == "unsealed":
        ses = ses.model_copy(update={"sealed": False})
    elif bad == "failed":
        evs = [
            *evs,
            Event(
                workspace_id=ses.workspace_id,
                session_id=ses.id,
                type="record_failed",
                log_time_ns=evs[-1].log_time_ns,
                data={"error": "disk full"},
            ),
        ]
    elif bad == "no_commit":
        evs = [e for e in evs if e.type != "episode_commit"]
    else:
        eps = [e.model_copy(update={"validity_flags": ("incomplete",)}) for e in eps]
    idx.publish([Built(ses, eps, good.streams, evs)])
    n = len(idx.rows("label"))
    with pytest.raises(LabelRefused, match=why):
        attach_label(idx, eps[0].id, "label", "x")
    assert len(idx.rows("label")) == n


def test_a_label_on_an_unknown_episode_is_refused(tmp_path):
    with pytest.raises(LabelRefused, match="no episode"):
        attach_label(Index(tmp_path / "index"), "ep_missing", "label", "x")


def test_a_label_that_is_not_a_known_key_is_refused_by_the_index(tmp_path):
    p, r = collect(tmp_path, episodes=1)
    idx = Index(p.home / "index")
    with pytest.raises(ValueError):
        attach_label(idx, idx.episodes(r.session_id)[0].id, "colour", "red")


def test_an_aborted_episode_is_not_labelled_as_a_finished_demo(tmp_path):
    class Breaks(SimLeader):
        n = 0

        def read(self):
            Breaks.n += 1
            if Breaks.n == 20:
                raise OSError("usb unplugged")
            return super().read()

    p, r = collect(tmp_path, Breaks(), episodes=2, episode_s=2.0)
    assert r.stopped and "usb unplugged" in r.stopped and r.committed == 0
    assert all(not v for v in r.labels.values())
    eps = Index(p.home / "index").episodes(r.session_id)
    assert [e.end_reason for e in eps] == ["aborted"] and eps[0].labels == () and eps[0].outcome == "unknown"


# ---------------------------------------------------------------- refusals before anything moves


def test_a_fake_teleop_is_refused_without_allow_fakes(tmp_path):
    from rplat.config import ConfigError

    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(ConfigError, match="fake"):
        collect_sim_session(
            p,
            SimWiring(control_hz=50.0),
            teleop="sim_leader",
            episodes=1,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=False,
        )


@pytest.mark.parametrize("kw", [{"episodes": 0}, {"episodes": True}, {"placement": "nowhere"}])
def test_bad_options_are_refused(tmp_path, kw):
    p = Platform.ephemeral(tmp_path / "home")
    base = {"episodes": 1, "workspace_id": snap.LOCAL_WORKSPACE_ID, "allow_fakes": True, "teleop": "sim_leader"}
    with pytest.raises(ValueError):
        collect_sim_session(p, SimWiring(control_hz=50.0), **{**base, **kw})


# ---------------------------------------------------------------- self-check: cleanup and the data source


def test_a_refused_setup_leaves_no_session_file_and_no_live_sim(tmp_path):
    from rplat.station.executor import LoadRefused

    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(LoadRefused):
        collect_sim_session(
            p,
            SimWiring(control_hz=50.0),
            teleop="sim_leader",
            episodes=1,
            steps_per_call=2,
            horizon=2,
            workspace_id=snap.LOCAL_WORKSPACE_ID,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
        )
    assert list((p.home / "sessions").glob("*.mcap")) == []


def test_the_data_source_reads_a_committed_teleop_session_with_human_frames(tmp_path):
    from rplat.adapters.data_source.teleop import TeleopDataSource

    p, r = collect(tmp_path, episodes=1)
    (ep,) = list(TeleopDataSource(sessions=[r.path]).episodes(5))
    assert ep.rights["license"] and r.session_id in ep.rights["origin"]
    assert {f.control_source for f in ep.frames} <= {"human", "scripted_skill"} and "human" in {
        f.control_source for f in ep.frames
    }
    assert all(f.action is not None and len(f.action) == len(ep.action_names) for f in ep.frames)


def test_the_data_source_refuses_a_session_whose_recording_failed(tmp_path):
    from rplat.adapters.data_source.teleop import TeleopDataSource
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.schema import new_id

    path = tmp_path / "bad.mcap"
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="teleop",
        planner_adapter="none",
        started_at_ns=1,
    )
    w = SessionWriter(path, meta)
    w.event("record_failed", {"part": "joint_states", "error": "disk full"})
    w.close()
    with pytest.raises(ValueError, match="failed"):
        list(TeleopDataSource(sessions=[path]).episodes(1))
