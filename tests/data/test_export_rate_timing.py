"""CHI-1014: an episode's rate is the rate its control steps state (``nominal_hz``), an exact value, never measured
from its stamps, and the export rate (``--fps``, else the revision's stated rate) must be exactly that. BC
``export_view`` refuses a stream whose stated rate is not its snapshot's control rate.

Stamps are judged only as main judges them (gap split, drift check), unchanged. Whether a stated-rate episode's
stamps keep that rate is a ticket of its own: the grid rule tried in rounds 1 and 2 was removed, and the probes
here (a sustained rate change, alternating 31 / 29 ms steps, honest catch-ups) pin that they behave as on main."""

import json

import dataset_helpers
import pytest
from dataset_helpers import ARM, JOINTS, EpSpec, World
from export_helpers import ALL, allow

from rplat.data.export import ExportRefused, export_revision

HZ50 = 20_000_000
HZ30 = 33_333_333


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def clock_with(monkeypatch, step_at):
    """Record the next session with ``step_at(call, ns) -> ns``: the n-th clock tick (from 1) moves by what it
    returns instead of ``ns``."""

    class Shaped(dataset_helpers.Clock):
        def __init__(self, *a):
            super().__init__(*a)
            self.calls = 0

        def tick(self, ns):
            self.calls += 1
            return super().tick(step_at(self.calls, ns))

    monkeypatch.setattr(dataset_helpers, "Clock", Shaped)


def rev_of(world, ids):
    allow(world, ids)
    return world.revise([{"step": "curate"}]).revision


# ---------------------------------------------------------------- finding 1: stated rates are exact


@pytest.mark.parametrize("fmt", ALL)
def test_nearby_stated_rates_never_share_an_export_rate_between_them(world, tmp_path, fmt):
    """30 Hz and 32 Hz episodes both passed a 5 percent tolerance at ``--fps 31`` and exported with wrong timing."""
    a = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    b = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=31_250_000, hz=32.0)
    rev = rev_of(world, a + b)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, fmt, tmp_path / "out", fps=31)
    msg = str(e.value)
    assert f"episode {a[0]} was recorded at 30 Hz, the export rate is 31 Hz (given by --fps)" in msg
    assert f"episode {b[0]} was recorded at 32 Hz, the export rate is 31 Hz (given by --fps)" in msg
    assert not (tmp_path / "out").exists()
    with pytest.raises(ExportRefused, match=r"revision mixes recording rates \(30 Hz: 1 episode; 32 Hz: 1 episode\)"):
        export_revision(world.ds, rev, fmt, tmp_path / "out2")


@pytest.mark.parametrize("fps", [None, 29])  # --fps 30 takes it since CHI-1025 (test_e1_export_rates_imports.py)
def test_a_stated_rate_that_is_not_a_whole_number_has_no_export_rate(world, tmp_path, fps):
    ids = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=33_366_700, hz=29.97)
    rev = rev_of(world, ids)
    with pytest.raises(ExportRefused, match=f"episode {ids[0]} was recorded at 29.97 Hz"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out", fps=fps)
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- finding 2: an honest dropped tick exports


@pytest.mark.parametrize("fps", [50, None])
@pytest.mark.parametrize("fmt", ALL)
def test_a_short_episode_with_one_dropped_tick_exports_as_main_does(world, tmp_path, monkeypatch, fmt, fps):
    """A 3-frame 50 Hz episode stamped 40 ms then 20 ms apart (one tick dropped) was refused: its median read
    33.33 Hz. Main exports it, split at the gap: with a 20-frame episode, 23 frames in 3 pieces."""
    ids = world.add([EpSpec(lead=0, move=20, trail=0)], step_ns=HZ50)
    clock_with(monkeypatch, lambda call, ns: ns * 2 if call == 2 else ns)
    ids += world.add([EpSpec(lead=0, move=3, trail=0)], step_ns=HZ50)
    monkeypatch.undo()
    done = export_revision(world.ds, rev_of(world, ids), fmt, tmp_path / "out", fps=fps)
    assert (done.fps, done.frames, done.episodes, done.source_episodes) == (50, 23, 3, 2)
    gaps = json.loads((tmp_path / "out" / "rplat_export.json").read_text())["gaps"]
    assert [(g["episode_id"], g["gap_ns"]) for g in gaps] == [(ids[1], 2 * HZ50)]


@pytest.mark.parametrize("fmt", ALL)
def test_late_ticks_and_dropped_ticks_on_the_loop_grid_still_export(world, tmp_path, monkeypatch, fmt):
    """What a loaded station records (measured on sim6, CHI-1014 decisions): a tick issued most of a period late,
    then on time again (steps of 1.95 and 0.05 periods), and a tick skipped (2 periods). Kept as main keeps them:
    the late tick stays in its piece, the skipped one is a gap."""
    late = round(0.95 * HZ50)

    def step_at(call, ns):
        return {10: ns + late, 11: ns - late, 30: 2 * ns}.get(call, ns)

    clock_with(monkeypatch, step_at)
    ids = world.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ50)
    monkeypatch.undo()
    done = export_revision(world.ds, rev_of(world, ids), fmt, tmp_path / "out")
    assert (done.fps, done.frames, done.episodes) == (50, 48, 3)  # 1.95 periods is a gap, as on main


# ---------------------------------------------------------------- finding 3: stamps are judged as on main


@pytest.mark.parametrize("fmt", ALL)
def test_a_sustained_rate_change_inside_a_stated_episode_exports_as_main_does(world, tmp_path, monkeypatch, fmt):
    """Stated 50 Hz, 20 ticks at 50 Hz then 10 at 30 Hz: the stamps are not judged against the stated rate here
    (parked with the grid rule, see the module docstring), so it exports as main does, cut at every gap."""
    ids = world.add([EpSpec(lead=0, move=20, trail=0)], step_ns=HZ50)
    clock_with(monkeypatch, lambda call, ns: HZ30 if 21 <= call <= 30 else ns)
    ids += world.add([EpSpec(lead=0, move=30, trail=0)], step_ns=HZ50)
    monkeypatch.undo()
    done = export_revision(world.ds, rev_of(world, ids), fmt, tmp_path / "out", fps=50)
    assert (done.fps, done.frames, done.episodes) == (50, 50, 12)


def test_stamps_off_the_stated_period_are_judged_at_the_stated_rate_by_the_drift_check(world, tmp_path):
    """Stated 30 Hz, stamped at 32 Hz. Main measured 32 Hz and exported at 32. The export rate is now the stated
    30 Hz, and main's own drift check refuses the stamps at that rate."""
    ids = world.add([EpSpec(lead=4, move=40, trail=4)], step_ns=31_250_000, hz=30.0)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev_of(world, ids), "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert f"episode {ids[0]}: step 47 (frame 47 of segment 0) drifts -97.9 ms" in msg
    assert "recorded at 32.000 Hz, exported at 30 Hz (its stated rate)" in msg
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- finding 4: BC export_view, stated rate vs snapshot


def bc_world(tmp_path, monkeypatch, snapshot_hz=30, joints=JOINTS):
    from data_helpers import new_meta

    from rplat.schema import DeviceBinding, StationSnapshot, new_id

    w = World(tmp_path / "w")
    w.ws = new_id("ws")
    snap = StationSnapshot(
        workspace_id=w.ws,
        station_id=new_id("sta"),
        version=1,
        devices=(
            DeviceBinding(
                role=ARM, kind="arm", adapter="sim6", serial="sim", joint_names=joints, command_space="joint_position"
            ),
        ),
        safety_profile={"joint_order": [f"{ARM}/{j}" for j in joints]},
        control_hz=snapshot_hz,
    )
    w.platform.meta.put(snap)
    monkeypatch.setattr(
        dataset_helpers,
        "new_meta",
        lambda **kw: new_meta(
            **(kw | {"snapshot_id": snap.id, "snapshot_digest": snap.digest, "station_id": snap.station_id})
        ),
    )
    return w


def bc_export(w, ids, tmp_path):
    from rplat.improve.checkpoint import export_view

    allow(w, ids)
    r = w.revise([{"step": "curate"}, {"step": "stats"}])
    art = json.loads(w.platform.blob.get(r.stats.artifact_key))
    return export_view(w.ds, r.revision, r.stats, art, tmp_path / "export")


def test_bc_refuses_an_episode_whose_streams_state_another_rate_than_its_snapshot(tmp_path, monkeypatch):
    """Two sessions on one 30 Hz snapshot, their streams stating 30 and 50 Hz: every frame was labelled 30 Hz."""
    from rplat.improve.checkpoint import TrainingRefused

    w = bc_world(tmp_path, monkeypatch)
    thirty = w.add([EpSpec(lead=4, move=40, trail=4)], name="thirty", step_ns=HZ30, hz=30)
    fifty = w.add([EpSpec(lead=4, move=40, trail=4)], name="fifty", step_ns=HZ50, hz=50)
    with pytest.raises(TrainingRefused) as e:
        bc_export(w, thirty + fifty, tmp_path)
    msg = str(e.value)
    assert f"episode {fifty[0]}: arm {ARM}'s control steps state 50 Hz, its station snapshot says 30 Hz" in msg
    assert thirty[0] not in msg
    assert not (tmp_path / "export").exists()


def test_bc_exports_honest_single_rate_sessions(tmp_path, monkeypatch):
    w = bc_world(tmp_path, monkeypatch, snapshot_hz=50)
    ids = w.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ50, hz=50)
    clock_with(monkeypatch, lambda call, ns: 2 * ns if call == 12 else ns)  # one dropped tick
    ids += w.add([EpSpec(lead=4, move=40, trail=4)], step_ns=HZ50, hz=50)
    out = bc_export(w, ids, tmp_path)
    assert out.info["rate_hz"] == 50.0 and out.frames == 96


# ---------------------------------------------------------------- live lane, round 1


@pytest.mark.parametrize("fps", [None, 30])
@pytest.mark.parametrize("fmt", ALL)
def test_a_short_episode_with_one_late_tick_exports_as_main_does(world, tmp_path, monkeypatch, fmt, fps):
    """The live lane's blocker (ep_ajqthv6mwwak2zh0, stamps 0 / 33.04 / 80.36 ms at 30 Hz): one tick 14 ms late in
    a 3-step episode read 24.89 Hz by its median and refused the whole export. Main exports 4 episodes, 49 frames."""
    clock_with(monkeypatch, lambda call, ns: ns + 14_000_000 if call == 13 else ns)
    ids = world.add(
        [EpSpec(lead=1, move=1, trail=1) for _ in range(3)] + [EpSpec(lead=5, move=30, trail=5)], step_ns=HZ30, hz=30.0
    )
    monkeypatch.undo()
    done = export_revision(world.ds, rev_of(world, ids), fmt, tmp_path / "out", fps=fps)
    assert (done.fps, done.episodes, done.source_episodes, done.frames) == (30, 4, 4, 49)


def test_the_default_export_rate_is_the_stated_rate_never_the_stamps(world, tmp_path, monkeypatch):
    """Loaded 50 Hz sessions (a late tick, then catch-up steps back onto the schedule) read 57 to 64 Hz by the
    median of their steps, and every 50 Hz episode was then refused. The export rate is the stated 50 Hz."""
    late = 9_000_000
    pattern = {0: HZ50 + late, 1: HZ50 - late // 2, 2: HZ50 - late // 2}
    clock_with(monkeypatch, lambda call, ns: pattern[call % 3] if call > 3 else ns)
    ids = world.add([EpSpec(lead=4, move=40, trail=4) for _ in range(2)], step_ns=HZ50)
    monkeypatch.undo()
    done = export_revision(world.ds, rev_of(world, ids), "lerobot", tmp_path / "out")
    assert (done.fps, done.source_episodes, done.frames) == (50, 2, 96)


def test_29_97_and_30_hz_are_two_rates(world, tmp_path):
    """They merged at 30 fps through the 5 percent tolerance. The rate chosen without --fps is exact: refused by
    name. Asked for with --fps 30 they export together, each episode's stated rate recorded (CHI-1025, see
    test_e1_export_rates_imports.py)."""
    a = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=33_366_700, hz=29.97)
    b = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    rev = rev_of(world, a + b)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert "revision mixes recording rates (29.97 Hz: 1 episode; 30 Hz: 1 episode)" in msg
    assert f"episode {a[0]} was recorded at 29.97 Hz, the export rate is 30 Hz" in msg and b[0] not in msg


@pytest.mark.parametrize(("snapshot_hz", "refused"), [(30, True), (50, False)])
def test_bc_refuses_generated_50_hz_data_recorded_under_a_30_hz_snapshot(tmp_path, monkeypatch, snapshot_hz, refused):
    """A session stamped at 50 Hz under a 30 Hz snapshot (what ``twin generate`` wrote before CHI-1019, which now
    refuses it) is refused by BC, which took its rate from the snapshot: 50 Hz frames would train at dt = 1/30.
    Built with the generator's own session writer (``record_reference``, the System 0 rollout ``generate`` uses)
    instead of an L3 twin."""
    from rplat.data.session import SessionReader
    from rplat.improve.checkpoint import TrainingRefused
    from rplat.schema import StationSnapshot
    from rplat.adapters.data_source.sim_generator import JOINTS as SIM6
    from rollout_sessions import record_reference
    from rplat.twin.generate import HZ

    assert HZ == 50
    w = bc_world(tmp_path, monkeypatch, snapshot_hz=snapshot_hz, joints=SIM6)
    snap = w.platform.meta.find(StationSnapshot)[0]
    path = w.home / "generated.mcap"
    sid, ids = record_reference(
        path,
        workspace_id=w.ws,
        station_id=snap.station_id,
        snapshot_id=snap.id,
        snapshot_digest=snap.digest,
        task_id=w.task,
        seeds=[1, 2],
        steps=40,
    )
    assert [s.nominal_hz for s in SessionReader(path).streams() if s.kind == "control_step"] == [50.0]
    w.index.ingest(path)
    w.ds.paths[sid] = path
    w.ds.refresh()
    if refused:
        with pytest.raises(TrainingRefused) as e:
            bc_export(w, ids, tmp_path)
        assert f"episode {ids[0]}: arm {ARM}'s control steps state 50 Hz, its station snapshot says 30 Hz" in str(
            e.value
        )
        assert not (tmp_path / "export").exists()
    else:
        assert bc_export(w, ids, tmp_path).info["rate_hz"] == 50.0


# ---------------------------------------------------------------- round 2: stamps are handled as main handles them


def record_shaped(world, monkeypatch, step_at, *, shift=None, specs=None):
    """A stated 50 Hz session whose n-th clock tick moves by ``step_at(n, ns)`` and whose recorded step numbers are
    ``shift(step)``."""
    clock_with(monkeypatch, step_at)
    if shift:
        from rplat.data.session import SessionWriter

        real = SessionWriter.control_step
        monkeypatch.setattr(
            SessionWriter, "control_step", lambda self, role, t, step, **kw: real(self, role, t, shift(step), **kw)
        )
    ids = world.add(specs or [EpSpec(lead=0, move=100, trail=0)], step_ns=HZ50, hz=50.0)
    monkeypatch.undo()
    return ids


AS_MAIN = {  # (frames, exported episodes) main exports at --fps 50, measured on origin/main
    "alternating": (100, 11),
    "catch_up": (60, 3),
    "skip_catch_up": (100, 2),
}


@pytest.mark.parametrize("fmt", ALL)
@pytest.mark.parametrize("case", sorted(AS_MAIN))
def test_stamps_of_a_stated_rate_episode_export_exactly_as_main(world, tmp_path, monkeypatch, fmt, case):
    """Codex round 2 probes. Whether stamps keep the stated rate is not judged here (a ticket of its own): a stated
    50 Hz episode exports at 50 fps through main's own gap split and drift check, refused or exported as on main.
    alternating: 20 steps of 31 / 29 ms. catch_up: stamps 0, 32, 64, 68, 88 ms (two late ticks, then back on time).
    skip_catch_up: step 20 is 60 ms late, the loop skips two ticks (step numbers +2) and catches up 1 ns later."""
    ids = {
        "alternating": lambda: record_shaped(
            world, monkeypatch, lambda c, ns: (31_000_000 if c % 2 else 29_000_000) if 41 <= c <= 60 else ns
        ),
        "catch_up": lambda: record_shaped(
            world,
            monkeypatch,
            lambda c, ns: {2: 32_000_000, 3: 32_000_000, 4: 4_000_000}.get(c, ns),
            specs=[EpSpec(lead=0, move=60, trail=0)],
        ),
        "skip_catch_up": lambda: record_shaped(
            world,
            monkeypatch,
            lambda c, ns: {21: ns + 60_000_000, 22: 1, 23: ns - 1}.get(c, ns),
            shift=lambda s: s + (2 if s >= 21 else 0),
        ),
    }[case]()
    done = export_revision(world.ds, rev_of(world, ids), fmt, tmp_path / "out", fps=50)
    assert (done.fps, done.frames, done.episodes) == (50, *AS_MAIN[case])


def test_bc_trains_an_honest_catch_up_recording_as_main_does(tmp_path, monkeypatch):
    w = bc_world(tmp_path, monkeypatch, snapshot_hz=50)
    ids = record_shaped(
        w,
        monkeypatch,
        lambda c, ns: {2: 32_000_000, 3: 32_000_000, 4: 4_000_000}.get(c, ns),
        specs=[EpSpec(lead=0, move=60, trail=0)],
    )
    out = bc_export(w, ids, tmp_path)
    assert out.info["rate_hz"] == 50.0 and out.frames == 60
