"""CHI-1014: an export has one rate. A revision that mixes recording rates (50 Hz demos plus 30 Hz captures) was cut
into one-frame episodes (every 33 ms step of a 30 Hz episode is a "gap" at 50 Hz), so 2 + 2 episodes exported as
1204. Now every episode whose recorded rate (stated by its control-step streams, exact, never measured) is not the
export rate is refused by name with both rates, for every format, before anything is written. Each test here failed
on 5a3ce57."""

import pytest
from dataset_helpers import ARM, JOINTS, EpSpec, World
from export_helpers import ALL, allow

from rplat.data.export import ExportRefused, export_revision
from rplat.data.session import SessionWriter
from rplat.schema import Event

HZ50 = 20_000_000
HZ30 = 33_333_333


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def mixed(world):
    """The live lane's revision: two 50 Hz demos (1000 frames each) and two 30 Hz captures (601 frames each)."""
    fifty = world.add([EpSpec(lead=8, move=984, trail=8) for _ in range(2)], name="demo50", step_ns=HZ50)
    thirty = world.add([EpSpec(lead=8, move=585, trail=8) for _ in range(2)], name="cap30", step_ns=HZ30)
    allow(world, fifty + thirty)
    return world.revise([{"step": "curate"}]).revision, fifty, thirty


def nothing_written(world, tmp_path, out):
    assert not out.exists()
    assert [p.name for p in tmp_path.iterdir() if p.name != "w"] == []  # no partial directory either
    kinds = {e.type for e in world.ds.meta.find(Event)}
    assert "dataset_exported" not in kinds and "dataset_refused" in kinds


@pytest.mark.parametrize("fmt", ALL)
def test_a_mixed_rate_revision_is_refused_by_name_not_cut_into_one_frame_episodes(world, tmp_path, fmt):
    rev, fifty, thirty = mixed(world)
    out = tmp_path / "out"
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, fmt, out)
    msg = str(e.value)
    assert "mixes recording rates" in msg and "30 Hz: 2 episodes" in msg and "50 Hz: 2 episodes" in msg
    for ep in thirty:
        assert f"episode {ep} was recorded at 30 Hz" in msg
    assert "the export rate is 50 Hz" in msg
    assert not any(ep in msg for ep in fifty)
    nothing_written(world, tmp_path, out)


@pytest.mark.parametrize(("fps", "named"), [(50, "thirty"), (30, "fifty"), (40, "both")])
def test_an_explicit_rate_refuses_every_episode_not_at_it(world, tmp_path, fps, named):
    rev, fifty, thirty = mixed(world)
    out = tmp_path / "out"
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", out, fps=fps)
    msg = str(e.value)
    want = {"thirty": thirty, "fifty": fifty, "both": fifty + thirty}[named]
    for ep in fifty + thirty:
        assert (ep in msg) == (ep in want)
    assert f"the export rate is {fps} Hz (given by --fps)" in msg
    nothing_written(world, tmp_path, out)


def test_an_episode_whose_stamps_are_not_its_stated_rate_is_refused(world, tmp_path):
    """Stated 30 Hz, stamped at 50 Hz: main measured 50 Hz and exported it so. The export rate is now the stated 30 Hz,
    and main's own drift check refuses stamps that leave it."""
    ids = world.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ50, hz=30.0)
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    out = tmp_path / "out"
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", out)
    msg = str(e.value)
    assert f"episode {ids[0]}: step 47 (frame 47 of segment 0) drifts -626.7 ms" in msg
    assert "recorded at 50.000 Hz, exported at 30 Hz (its stated rate)" in msg
    nothing_written(world, tmp_path, out)


def test_an_episode_that_states_no_rate_is_refused(world, tmp_path, monkeypatch):
    real = SessionWriter.add_arm
    monkeypatch.setattr(SessionWriter, "add_arm", lambda self, role, joints, nominal_hz: real(self, role, joints, None))
    ids = world.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ30)
    monkeypatch.undo()
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    out = tmp_path / "out"
    with pytest.raises(ExportRefused, match=f"episode {ids[0]}: arm {ARM} states no recording rate"):
        export_revision(world.ds, rev, "lerobot", out)
    nothing_written(world, tmp_path, out)


def _two_arms(path, hz_a: float, hz_b: float, ws: str):
    """One episode of two arms on the same 50 Hz control steps, each arm stating its own rate."""
    from data_helpers import Clock, new_meta

    from rplat.schema import new_id

    clock = Clock()
    w = SessionWriter(path, new_meta(workspace_id=ws, station_id=new_id("sta"), started_at_ns=clock.t), clock_ns=clock)
    w.add_arm("left", JOINTS, hz_a)
    w.add_arm("right", JOINTS, hz_b)
    ep = new_id("ep")
    w.begin_episode(ep, t_ns=clock.t, source="sim", initial_condition={"seed": 0})
    for i in range(30):
        t = clock.tick(HZ50)
        for role in ("left", "right"):
            pos = [0.01 * i] * len(JOINTS)
            w.joint_states(role, t, pos, [0.0] * len(JOINTS))
            w.action_commanded(role, t, pos)
            w.action_applied(role, t + 1000, pos)
            w.control_step(role, t, i, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)
    w.end_episode(t_ns=clock.t)
    t = clock.tick(HZ50)
    for role in ("left", "right"):
        w.joint_states(role, t, pos, [0.0] * len(JOINTS))
    w.poll()
    w.close()
    return ep


def test_arms_that_state_different_rates_are_refused(world, tmp_path):
    from rplat.data.session import SessionReader

    ws = world.add([EpSpec(lead=2, move=4, trail=2)], step_ns=HZ50) and world.ws  # sets the workspace
    path = world.home / "two.mcap"
    ep = _two_arms(path, 50.0, 30.0, ws)
    world.index.ingest(path)
    world.ds.paths[SessionReader(path).meta.session_id] = path
    world.ds.refresh()
    allow(world, [ep])
    rev = world.revise([{"step": "curate"}], sessions=[SessionReader(path).meta.session_id]).revision
    out = tmp_path / "out"
    with pytest.raises(ExportRefused, match=f"episode {ep}: its arms state different rates"):
        export_revision(world.ds, rev, "lerobot", out)
    nothing_written(world, tmp_path, out)


@pytest.mark.parametrize("fps", [0, -50, True, 49.5])
def test_an_explicit_rate_must_be_a_whole_number_above_zero(world, tmp_path, fps):
    """``fps=0`` silently meant "the recorded rate", and a negative rate reached the frame checks."""
    ids = world.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ50)
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    out = tmp_path / "out"
    with pytest.raises(ExportRefused, match="export rate .* is not a whole number of frames per second above 0"):
        export_revision(world.ds, rev, "lerobot", out, fps=fps)
    nothing_written(world, tmp_path, out)


@pytest.mark.parametrize("step", [HZ50, HZ30])
def test_a_single_rate_revision_still_exports_whole(world, tmp_path, step):
    ids = world.add([EpSpec(lead=4, move=40, trail=4) for _ in range(2)], step_ns=step)
    allow(world, ids)
    rev = world.revise([{"step": "curate"}]).revision
    for fmt in ALL:
        done = export_revision(world.ds, rev, fmt, tmp_path / fmt)
        assert done.episodes == 2 and done.frames == 96 and done.fps == round(1e9 / step)
