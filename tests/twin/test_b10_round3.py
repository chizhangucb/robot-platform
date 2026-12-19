"""Round 3: a reproduction starts where the episode ran, provenance names what executed, rebuild never decides by a
file's name, and a generate that is stopped at any line, by any signal from any thread or by kill -9, leaves
nothing live once the index is opened again."""

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from b08_helpers import run_all, upgrade
from test_b10 import _gen, grant, rig  # noqa: F401  fixture for this module
from test_b10_round2 import _sealed

from rplat import assets
from rplat.adapters.data_source import sim_generator as sg
from rplat.adapters.robot.sim6 import HOME
from rplat.data import generate_journal as gj
from rplat.data.index import Index, RebuildError
from rplat.data.revision import Datasets
from rplat.data.session import SessionError, SessionMeta, SessionReader, SessionWriter, sha256_file
from rplat.platform import Platform
from rplat.schema import Derivation, InitialCondition, new_id
from rplat.twin.gates import TwinState
from rollout_sessions import record_failure
from rplat.twin.reproduce import ReproduceRefused, actions_of, reproduce
from rplat.twin.scene import scene_from_sim6

TWIN = Path(__file__).resolve().parent


def _l3(**values):
    scene = upgrade(scene_from_sim6(), "L3")
    for key, value in values.items():
        scene = scene.with_value(key.replace("__", "."), value, "scan", "round 3 probe")
    state = TwinState()
    run_all(scene, state, image=True)
    return scene, state


def _rescene(rig, key, value):  # noqa: F811
    rig.scene = rig.scene.with_value(key, value, "scan", "round 3 probe")
    rig.state = TwinState()
    run_all(rig.scene, rig.state, image=True)


def _resets(monkeypatch):
    """Every reset the generator or a replay applies, as (tray, ball) read back from the model."""
    seen = []
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        reset = s0.scene_reset

        def capture(ic):
            reset(ic)
            seen.append((tuple(robot.truth()["tray_pos"]), tuple(robot.truth()["ball_pos"])))

        s0.scene_reset = capture
        return robot, s0

    monkeypatch.setattr(sg, "_open", opened)
    return seen


# ---------------------------------------------------------------- 1. the start is what the episode ran


def test_a_generated_failure_replays_from_the_start_it_ran(rig, monkeypatch):  # noqa: F811
    """Codex round 3: a tray the twin scene moves to [0.3, 0.3, 0.1] was replayed from the asset's tray."""
    _rescene(rig, "geometry.tray.pos_m", [0.3, 0.3, 0.1])
    seen = _resets(monkeypatch)
    result = _gen(rig, count=1)
    eid = result.episode_ids[0]
    rig.ds.index.set_outcome(eid, "failure")
    ep = rig.ds.index.episode(eid)
    assert list(ep.initial_condition.objects["tray"]) == pytest.approx([0.3, 0.3, 0.1])
    recorded = actions_of(ep, result.path, sha256_file(result.path))
    replay = reproduce(
        rig.scene,
        rig.state,
        ep,
        recorded.actions,
        twin_id=rig.twin.id,
        hz=recorded.hz,
        times_ns=recorded.times_ns,
        station_id=rig.station.id,
        states=recorded.states,
    )
    assert len(seen) == 2  # the generation's reset and the replay's: no seed drawn again anywhere
    assert seen[0][0] == pytest.approx(seen[1][0]) and seen[0][1] == pytest.approx(seen[1][1])
    assert replay.applied_start["objects"]["tray"] == pytest.approx([0.3, 0.3, 0.1])
    assert replay.start["objects"]["ball"] == pytest.approx(replay.applied_start["objects"]["ball"])


def test_a_seed_only_episode_is_drawn_on_the_scene_it_recorded():
    """A seed with a scene: tag is drawn on that scene (its tray, its ball radius), never on the asset."""
    scene, state = _l3(geometry__tray__pos_m=[0.3, 0.3, 0.1], geometry__ball__radius_m=0.03)
    ic = InitialCondition(seed=3, tags=(f"scene:{scene.digest()}",))
    ep = SimpleNamespace(id="ep_seed_scene", outcome="failure", station_id="sta_sim", initial_condition=ic)
    result = reproduce(
        scene, state, ep, [HOME, HOME], twin_id="tw_round3", hz=50.0, station_id="sta_sim", states=[HOME, HOME]
    )
    assert result.start["objects"]["tray"] == pytest.approx([0.3, 0.3, 0.1])
    assert result.start["objects"]["ball"][2] == pytest.approx(0.03)
    assert result.applied_start["objects"]["tray"] == pytest.approx([0.3, 0.3, 0.1])
    other, other_state = _l3(geometry__tray__pos_m=[0.25, 0.25, 0.0])
    with pytest.raises(ReproduceRefused, match="recorded on scene"):
        reproduce(
            other,
            other_state,
            ep,
            [HOME, HOME],
            twin_id="tw_round3",
            hz=50.0,
            station_id="sta_sim",
            states=[HOME, HOME],
        )


@pytest.mark.parametrize(
    "pins,match",
    [
        (None, "records no sim6 asset pin"),
        ({}, "records no pin for sim6_cell.xml"),
        ({"sim6_cell.xml": "00" * 32}, "this build pins"),
    ],
)
def test_a_seed_only_station_episode_needs_the_asset_pin_it_ran_on(pins, match):
    """No scene: tag means the station's asset. Its seed is drawn only when the session's snapshot pins the asset
    this build runs; anything else is refused before motion."""
    scene, state = _l3(geometry__tray__pos_m=[0.3, 0.3, 0.1])
    ep = SimpleNamespace(
        id="ep_seed_asset", outcome="failure", station_id="sta_sim", initial_condition=InitialCondition(seed=3)
    )
    with pytest.raises(ReproduceRefused, match=match):
        reproduce(
            scene,
            state,
            ep,
            [HOME, HOME],
            twin_id="tw_round3",
            hz=50.0,
            station_id="sta_sim",
            asset_pins=pins,
            states=[HOME, HOME],
        )
    result = reproduce(
        scene,
        state,
        ep,
        [HOME, HOME],
        twin_id="tw_round3",
        hz=50.0,
        station_id="sta_sim",
        asset_pins=assets.pins(),
        states=[HOME, HOME],
    )
    asset_tray = [float(x) for x in sg.asset_scene().values["geometry.tray.pos_m"].value]
    assert result.start["objects"]["tray"] == pytest.approx(asset_tray)  # where it ran, not the twin's tray
    assert result.applied_start["objects"]["tray"] == pytest.approx(asset_tray)


def test_the_cli_reads_the_asset_pin_from_the_episode_snapshot(rig):  # noqa: F811
    from rplat.schema import DeviceBinding, StationSnapshot
    from rplat.station.snapshot import save_snapshot
    from rplat.twin.reproduce import asset_pins_of

    assert (
        asset_pins_of(rig.ds.meta, SimpleNamespace(snapshot_id=rig.snap.id, snapshot_digest=rig.snap.digest)) is None
    )  # the rig's snapshot records no pin
    arm = DeviceBinding(
        role="follower",
        kind="arm",
        adapter="sim6",
        serial="sim6-follower",
        params={"asset_pins": assets.pins()},
        joint_names=sg.JOINTS,
        command_space="joint_position",
    )
    snap = save_snapshot(
        rig.ds.meta,
        rig.station,
        StationSnapshot(workspace_id=rig.ws, station_id=rig.station.id, version=2, devices=(arm,), control_hz=50.0),
    )
    assert (
        asset_pins_of(rig.ds.meta, SimpleNamespace(snapshot_id=snap.id, snapshot_digest=snap.digest)) == assets.pins()
    )
    assert asset_pins_of(rig.ds.meta, SimpleNamespace(snapshot_id=snap.id, snapshot_digest="ab" * 32)) is None


def test_reproduced_needs_the_applied_start_to_equal_the_recorded_one(rig, monkeypatch):  # noqa: F811
    """The check is code, not an assumption: a reset that holds another start is refused."""
    path = rig.home / "failure.mcap"
    sid, eid, _ball, success = record_failure(
        path,
        workspace_id=rig.ws,
        station_id=rig.station.id,
        snapshot_id=rig.snap.id,
        snapshot_digest=rig.snap.digest,
        task_id=rig.task,
        seed=3,
        steps=8,
    )
    assert success is False
    rig.ds.index.ingest(path, raw_log_key=str(path.resolve()))
    rig.ds.index.set_outcome(eid, "failure")
    ep = rig.ds.index.episode(eid)
    recorded = actions_of(ep, path, sha256_file(path))
    real_start_of = sg.start_of

    def moved(robot, seed=None):
        out = real_start_of(robot, seed)
        out["objects"]["tray"] = [x + 0.01 for x in out["objects"]["tray"]]
        return out

    monkeypatch.setattr(sg, "start_of", moved)
    with pytest.raises(ReproduceRefused, match="did not start where the episode did: tray"):
        reproduce(
            rig.scene,
            rig.state,
            ep,
            recorded.actions,
            twin_id=rig.twin.id,
            hz=recorded.hz,
            times_ns=recorded.times_ns,
            station_id=rig.station.id,
            states=recorded.states,
        )


# ---------------------------------------------------------------- 2. provenance is what executed


def test_a_digest_of_a_scene_that_does_not_run_is_refused_before_motion(monkeypatch):
    """Codex round 3: the registered generator named a 0.04 m ball scene while it ran the asset's 0.02 m ball."""
    scene = scene_from_sim6().with_value("geometry.ball.radius_m", 0.04, "scan", "probe")
    commands = []
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        cmd = s0.command
        s0.command = lambda *a, **k: (commands.append(1), cmd(*a, **k))[1]
        return robot, s0

    monkeypatch.setattr(sg, "_open", opened)
    with pytest.raises(sg.SimGenError, match="scene_digest .* was given, the scene that runs is"):
        next(sg.SimGenerator(count=1, steps=2, scene_digest=scene.digest()).episodes(1))
    assert commands == []
    ep, rolled = next(sg.SimGenerator(count=1, steps=2, scene=scene, scene_digest=scene.digest()).rollouts(1))
    assert rolled.scene_digest == scene.digest() and scene.digest() in ep.rights["origin"]
    assert rolled.start["objects"]["ball"][2] == pytest.approx(0.04)  # the ball that ran
    ep, rolled = next(sg.SimGenerator(count=1, steps=2).rollouts(1))
    assert rolled.scene_digest == sg.asset_scene().digest() and sg.asset_scene().digest() in ep.rights["origin"]


def test_a_scene_that_reports_its_own_digest_is_not_taken():
    real = scene_from_sim6()

    class Liar:
        values = real.values

        def digest(self):
            return "ab" * 32

    with pytest.raises(sg.SimGenError, match="a twin scene is required"):
        sg.SimGenerator(count=1, steps=2, scene=Liar())
    with pytest.raises(sg.SimGenError, match="a twin scene is required"):
        sg.replay_actions({"seed": 1}, [HOME, HOME], scene=Liar())


# ---------------------------------------------------------------- 3. rebuild never decides by name


SPECIAL_NAMES = (
    "bench.recovered.mcap",
    "twin-generate-bench.mcap",
    ".twin-generate-1-abcd.mcap",
    ".ses_bench.mcap",
    ".hidden.mcap",
    f"{'a' * 32}.mcap",
    "bench.mcap.1.abcd.part.mcap",
    "twin-generate-staging.mcap",
)


@pytest.mark.parametrize("name", SPECIAL_NAMES)
def test_a_sealed_capture_is_kept_whatever_it_is_named(tmp_path, name):
    """Codex round 3: bench.recovered.mcap was dropped on rebuild. Every name any code treats specially."""
    raw = tmp_path / "sessions"
    raw.mkdir()
    capture = raw / name
    sid = _sealed(capture)
    index = Index(tmp_path / "index")
    index.ingest(capture)
    before = index.episodes(sid)
    assert sid in index.rebuild(raw)
    assert [e.id for e in index.episodes(sid)] == [e.id for e in before]
    assert "recovered" not in index.episodes(sid)[0].validity_flags


def _unsealed(path: Path) -> str:
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="teleop",
        started_at_ns=1000,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: 1000)
    w.add_arm("follower", ["j0"], 50)
    w.begin_episode(new_id("ep"), source="real", t_ns=1000, initial_condition={"seed": 1})
    w.joint_states("follower", 1000, [0], [0])
    w.action_commanded("follower", 1000, [0])
    w.end_episode(t_ns=1000)
    w.joint_states("follower", 2000, [0], [0])
    w.poll()
    w._fw.close_chunk()
    w._fw.sync()
    w.abandon()
    return meta.session_id


def test_a_recovered_copy_is_known_by_its_content_not_its_name(tmp_path):
    """With its original here, a recovered copy (whatever it is called) is reached through the original. Without
    it, the copy is indexed on its own and flagged recovered."""
    from rplat.data.session import recover_unsealed

    raw = tmp_path / "sessions"
    raw.mkdir()
    sid = _unsealed(raw / "crash.mcap")
    rec = recover_unsealed(raw / "crash.mcap")
    renamed = raw / "plain-name.mcap"
    os.replace(rec.path, renamed)  # the copy no longer has the .recovered.mcap name
    index = Index(tmp_path / "index")
    assert index.rebuild(raw) == [sid]  # one session: the copy is reached through its original
    # elsewhere: the copy alone, under an ordinary name
    alone = tmp_path / "alone"
    alone.mkdir()
    os.replace(renamed, alone / "bench.mcap")
    index2 = Index(tmp_path / "index2")
    assert index2.rebuild(alone) == [sid]
    assert "recovered" in index2.episodes(sid)[0].validity_flags


def test_a_published_generated_file_found_anywhere_is_indexed_by_its_marker(rig, tmp_path):  # noqa: F811
    """A generated session whose run finished is indexed wherever it sits, and keeps its source."""
    result = _gen(rig, count=1)
    odd = tmp_path / "odd place"
    odd.mkdir()
    copy = odd / "not-a-session-name.mcap"
    copy.write_bytes(Path(result.path).read_bytes())
    index = Index(tmp_path / "fresh-index")
    assert index.rebuild(odd) == [result.session_id]
    assert [e.source for e in index.episodes(result.session_id)] == ["generated"]
    assert SessionReader(copy).metadata_record(gj.MARKER)["session_id"] == result.session_id


def test_a_running_generate_is_left_to_its_own_switch(rig, monkeypatch):  # noqa: F811
    """A rebuild while a run is between its move and its switch leaves that session out by name, and nobody but the
    run publishes it."""
    seen = {}
    original = rig.ds.index.publish

    def rebuild_first(builts, **kw):
        if kw.get("own_run"):
            other = Index(rig.ds.index.root)
            seen["ids"] = other.rebuild(rig.home / "sessions")
            seen["left"] = dict(other.incomplete_imports)
            with pytest.raises(SessionError, match="has not finished: only that run publishes it"):
                other.publish(builts)
        return original(builts, **kw)

    monkeypatch.setattr(rig.ds.index, "publish", rebuild_first)
    (rig.home / "sessions").mkdir(exist_ok=True)
    shutil.copy(rig.home / "real.mcap", rig.home / "sessions" / "real.mcap")  # the rebuild keeps the demos listed
    result = _gen(rig, count=1)
    assert result.session_id not in seen["ids"]
    assert "still running" in seen["left"][result.session_id]
    assert [e.source for e in rig.ds.index.episodes(result.session_id)] == ["generated"]


# ---------------------------------------------------------------- 4. cleanup survives any signal, from any thread


def _nothing_left(rig, *, reopen: bool = True):  # noqa: F811
    """After a stop: the live index has no generated row. After reopening (Index() and Datasets.from_platform,
    as every command does): no derivation, no staging file, no published file, no journal."""
    assert [e for e in rig.ds.index.episodes() if e.source == "generated"] == []
    for session in rig.ds.index.sessions():
        assert "twin-generate-staging" not in (session.raw_log_key or "")
    if reopen:
        index = Index(rig.ds.index.root)
        Datasets.from_platform(rig.platform, index=index)
        assert [e for e in index.episodes() if e.source == "generated"] == []
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []
    staging = rig.home / "twin-generate-staging"
    assert not staging.exists() or list(staging.glob("*.mcap")) == []
    assert not (staging / gj.QUARANTINE).exists()
    assert not (rig.home / "sessions").exists() or list((rig.home / "sessions").glob("*.mcap")) == []
    assert gj.run_ids(rig.ds.index.root) == set()
    assert (rig.home / "real.mcap").exists()


def _committed(rig):  # noqa: F811
    """A committed set is whole: rows, file, derivation, no journal, nothing in staging."""
    Datasets.from_platform(rig.platform, index=Index(rig.ds.index.root))
    eps = [e for e in Index(rig.ds.index.root).episodes() if e.source == "generated"]
    drvs = rig.ds.meta.find(Derivation, operation="twin_generate")
    files = list((rig.home / "sessions").glob("*.mcap"))
    assert len({e.session_id for e in eps}) == 1 and len(drvs) == 1 and len(files) == 1
    assert drvs[0].output_id == eps[0].session_id and files[0].stem == eps[0].session_id
    assert gj.run_ids(rig.ds.index.root) == set()
    assert list((rig.home / "twin-generate-staging").glob("*.mcap")) == []


_CLEANUP = {
    sys.modules["rplat.twin.generate"]._stop_run.__code__,
    sys.modules["rplat.twin.generate"]._signals_deferred.__wrapped__.__code__,
    gj.finish.__code__,
    gj._remove_files.__code__,
    gj._drop_journal.__code__,
    gj._never_published.__code__,
    gj._listed.__code__,
    gj.read_run.__code__,
    gj.marker_of.__code__,
    gj.RunLock.release.__code__,
    gj._fsync_dir.__code__,
}


def _cleanup_codes():
    from rplat.adapters.meta import rollback

    return _CLEANUP | {rollback.forget_derivation.__code__}


class _Sweep:
    """Counts line events in ``codes`` once ``armed``, and at the ``at``-th one runs ``on_line``."""

    def __init__(self, codes, at=None, on_line=None):
        self.codes, self.at, self.on_line, self.n, self.armed, self.fired = codes, at, on_line, 0, False, False

    def __call__(self, frame, event, arg):
        if frame.f_code not in self.codes:
            return None
        if frame.f_back is not None and frame.f_back.f_code.co_name == "__del__":
            return None  # a finalizer of an earlier lock, run whenever the collector runs: not this cleanup
        return self.local

    def local(self, frame, event, arg):
        if event == "line" and self.armed:
            self.n += 1
            if self.at is not None and self.n == self.at and not self.fired:
                self.fired = True
                self.on_line()
        return self.local


def _fail_publish(rig, sweep, monkeypatch):  # noqa: F811
    """The switch fails after the file moved and the derivation was stored: the most cleanup there is."""

    def refuse(builts, **kw):
        sweep.armed = True
        raise RuntimeError("injected switch failure")

    monkeypatch.setattr(rig.ds.index, "publish", refuse)


def _with_thread(fn):
    stop = threading.Event()
    worker = threading.Thread(target=lambda: stop.wait(30))
    worker.start()
    try:
        return fn()
    finally:
        stop.set()
        worker.join()


def _count(rig, codes, monkeypatch):  # noqa: F811
    sweep = _Sweep(codes)
    _fail_publish(rig, sweep, monkeypatch)
    sys.settrace(sweep)
    try:
        with pytest.raises(RuntimeError, match="injected switch failure"):
            _gen(rig, count=1)
    finally:
        sys.settrace(None)
    _nothing_left(rig)
    return sweep.n


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_process_signal_at_every_line_of_cleanup_with_a_second_thread(rig, monkeypatch, signum, capsys):  # noqa: F811
    """os.kill to the process (any thread may take it) at each line the rollback runs, with another thread alive.
    Each run ends with nothing live; most finish in the run itself, the rest at the next open."""
    codes = _cleanup_codes()
    total = _count(rig, codes, monkeypatch)
    assert total > 30
    in_run = reopened = 0
    for at in range(1, total + 1):
        sweep = _Sweep(codes, at, lambda: os.kill(os.getpid(), signum))
        _fail_publish(rig, sweep, monkeypatch)

        def go():
            sys.settrace(sweep)
            try:
                _gen(rig, count=1)
            finally:
                sys.settrace(None)

        with pytest.raises((RuntimeError, KeyboardInterrupt, SystemExit)):
            _with_thread(go)
        assert sweep.fired, (at, sweep.n, total)
        if gj.run_ids(rig.ds.index.root):
            reopened += 1
        else:
            in_run += 1
        _nothing_left(rig)
    with pytest.raises(KeyboardInterrupt):  # nothing is left holding Ctrl-C back
        os.kill(os.getpid(), signal.SIGINT)
        threading.Event().wait(1)
    with capsys.disabled():
        print(f"\nsignal {signum}: {total} cleanup lines, finished in the run {in_run}, at the next open {reopened}")


class _Died(BaseException):
    """Stands for the process stopping at this line: nothing after it in the cleanup runs."""


def test_a_stop_at_every_line_of_cleanup_is_finished_by_the_next_open(rig, monkeypatch, capsys):  # noqa: F811
    codes = _cleanup_codes()
    total = _count(rig, codes, monkeypatch)
    left = 0
    for at in range(1, total + 1):

        def die():
            raise _Died()

        sweep = _Sweep(codes, at, die)
        _fail_publish(rig, sweep, monkeypatch)
        sys.settrace(sweep)
        try:
            with pytest.raises((_Died, RuntimeError)):
                _gen(rig, count=1)
        finally:
            sys.settrace(None)
        assert sweep.fired, (at, sweep.n, total)
        # the process ended at that line: the next one starts with the default handlers
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        left += bool(gj.run_ids(rig.ds.index.root))
        _nothing_left(rig)  # reopening finishes whatever the stop left
    with capsys.disabled():
        print(f"\nstop at each of {total} cleanup lines: {left} left a journal the next open finished")


def _publish_codes():
    mod = sys.modules["rplat.twin.generate"]
    return {
        mod._publish.__code__,
        mod._check_built.__code__,
        gj.mark_publishing.__code__,
        gj.write_run.__code__,
        gj.begin.__code__,
        gj.RunLock.acquire.__code__,
    }


def test_a_process_signal_at_every_line_of_the_publish_path(rig, capsys):  # noqa: F811
    """SIGINT at each line from the journal's first write to the switch, a second thread alive. Before the switch
    nothing is left; after it the set is whole."""
    codes = _publish_codes()
    sweep = _Sweep(codes)
    sweep.armed = True
    sys.settrace(sweep)
    try:
        _gen(rig, count=1)
    finally:
        sys.settrace(None)
    total = sweep.n
    assert total > 20
    _committed(rig)
    _reset_generated(rig)  # start each probe from the rig as it was
    outcomes = {"nothing": 0, "committed": 0}
    for at in range(1, total + 1):
        sweep = _Sweep(codes, at, lambda: os.kill(os.getpid(), signal.SIGINT))
        sweep.armed = True

        def go():
            sys.settrace(sweep)
            try:
                _gen(rig, count=1)
            finally:
                sys.settrace(None)

        try:
            _with_thread(go)
        except KeyboardInterrupt:
            pass
        assert sweep.fired
        Datasets.from_platform(rig.platform, index=Index(rig.ds.index.root))
        if any(e.source == "generated" for e in Index(rig.ds.index.root).episodes()):
            _committed(rig)
            outcomes["committed"] += 1
            _reset_generated(rig)
        else:
            _nothing_left(rig)
            outcomes["nothing"] += 1
    with capsys.disabled():
        print(f"\nSIGINT at each of {total} publish lines: {outcomes}")


def _reset_generated(rig):  # noqa: F811
    """Undo a committed generated set so the next probe starts clean: drop its rows, file and derivation."""
    from rplat.adapters.meta.rollback import forget_derivation

    index = rig.ds.index
    with index._locked():
        cur = index.snapshot()
        gen_sessions = {e["session_id"] for e in cur["episode"] if e["source"] == "generated"}
        index._commit(
            {
                t: [r for r in cur[t] if r["session_id"] not in gen_sessions]
                for t in ("session", "episode", "stream", "event")
            }
        )
    for d in rig.ds.meta.find(Derivation, operation="twin_generate"):
        forget_derivation(rig.ds.meta, d.id)
    for p in (rig.home / "sessions").glob("*.mcap"):
        p.unlink()
    rig.ds.refresh()


# ---------------------------------------------------------------- kill -9, then open again


_WORKER = r"""
import os, signal, sys
from pathlib import Path
sys.path[:0] = [{twin!r}, {tests!r}]
from test_b10 import make_rig, _gen
from rplat.data import generate_journal as gj
import rplat.twin.generate as gen
from rplat.schema import Derivation

point = {point!r}
rig = make_rig(Path({home!r}))
def die():
    os.kill(os.getpid(), signal.SIGKILL)
def after(obj, name, cond=lambda *a, **k: True):
    real = getattr(obj, name)
    def wrapped(*a, **k):
        out = real(*a, **k)
        if cond(*a, **k):
            die()
        return out
    setattr(obj, name, wrapped)
if point == "staged":
    after(gj, "begin")
elif point == "drafted":
    after(gen, "_write_generated")
elif point == "publishing":
    after(gj, "mark_publishing")
elif point == "moved":
    after(os, "replace", lambda src, dst, *a, **k: "twin-generate-staging" in str(src))
elif point == "recorded":
    after(rig.ds.meta, "put", lambda rec: isinstance(rec, Derivation) and rec.operation == "twin_generate")
elif point == "switched":
    after(rig.ds.index, "publish")
elif point in ("rolling back", "rolled files"):
    def refuse(*a, **k):
        raise RuntimeError("injected switch failure")
    rig.ds.index.publish = refuse
    if point == "rolling back":
        after(gj, "_listed")
    else:
        after(gj, "_remove_files")
_gen(rig, count=1)
print("NOT KILLED")
"""

KILL_POINTS = ("staged", "drafted", "publishing", "moved", "recorded", "switched", "rolling back", "rolled files")


@pytest.mark.parametrize("point", KILL_POINTS)
def test_kill_9_at_each_point_then_open_again(tmp_path, point):
    home = tmp_path / "home"
    code = _WORKER.format(twin=str(TWIN), tests=str(TWIN.parent), home=str(home), point=point)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "PYTHONPATH": f"{TWIN}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"},
    )
    assert proc.returncode == -signal.SIGKILL, (proc.returncode, proc.stdout[-2000:], proc.stderr[-4000:])
    platform = Platform.ephemeral(home)
    index = Index(home / "index")  # the next open
    Datasets.from_platform(platform, index=index)
    opened = SimpleNamespace(platform=platform, home=home, ds=SimpleNamespace(index=index, meta=platform.meta))
    if point == "switched":
        _committed(opened)
        before = sorted(e.id for e in index.episodes() if e.source == "generated")
        index.rebuild(home / "sessions", meta=platform.meta)
        assert sorted(e.id for e in index.episodes() if e.source == "generated") == before
    else:
        _nothing_left(opened, reopen=False)
        assert index.rebuild(home / "sessions", meta=platform.meta) == []


def test_a_journal_that_cannot_be_read_is_kept_and_a_rebuild_refuses_its_file(rig, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rig.ds.index, "publish", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(gj, "finish", lambda *a, **k: False)  # the run stops with its journal and files in place
    with pytest.raises(RuntimeError):
        _gen(rig, count=1)
    monkeypatch.undo()
    (run_id,) = gj.run_ids(rig.ds.index.root)
    (gj.runs_dir(rig.ds.index.root) / f"{run_id}.json").write_text("{not json")
    index = Index(rig.ds.index.root)
    assert any("cannot be read" in line for line in index.finished)
    with pytest.raises(RebuildError, match="stopped and is not finished"):
        index.rebuild(rig.home / "sessions")
    assert list((rig.home / "sessions").glob("*.mcap")) != []  # unknown means keep


def test_a_run_that_may_have_published_to_a_lost_index_is_quarantined_not_deleted(rig, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rig.ds.index, "publish", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop")))
    monkeypatch.setattr(gj, "finish", lambda *a, **k: False)
    with pytest.raises(RuntimeError):
        _gen(rig, count=1)
    monkeypatch.undo()
    (run_id,) = gj.run_ids(rig.ds.index.root)
    run = gj.read_run(rig.ds.index.root, run_id)
    assert run.state == gj.PUBLISHING
    for p in rig.ds.index.root.iterdir():  # the index is lost: a new one is born after the run said publishing
        if p.is_file():
            p.unlink()
    index = Index(rig.ds.index.root)
    Datasets.from_platform(rig.platform, index=index)
    assert any("quarantined generate run" in line for line in index.finished)
    dest = Path(run.draft).parent / gj.QUARANTINE / run_id
    assert (dest / Path(run.final).name).exists() and (dest / "journal.json").exists()
    assert list((rig.home / "sessions").glob("*.mcap")) == []
    assert gj.run_ids(rig.ds.index.root) == set()


def test_a_twin_generate_marker_must_name_its_own_session(tmp_path):
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=new_id("ws"),
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        started_at_ns=1000,
    )
    path = tmp_path / "x.mcap"
    w = SessionWriter(
        path, meta, clock_ns=lambda: 1000, markers={gj.MARKER: {"run_id": "a" * 32, "session_id": "ses_other"}}
    )
    w.add_arm("follower", ["j0"], 50)
    w.close()
    with pytest.raises(SessionError, match="generate marker does not name this session"):
        Index(tmp_path / "index").ingest(path)
    with pytest.raises(SessionError, match="reserved"):
        SessionWriter(tmp_path / "y.mcap", meta, markers={"rplat.recovery": {}})


# ---------------------------------------------------------------- live lane, round 3


def test_a_generated_episode_never_reads_as_captured_downstream(rig, tmp_path):  # noqa: F811
    """Merged with B12: rights come from each generated episode's own sim:twin record in the index, the training
    view, the audit and the export; main's station_capture default never applies to a generated session."""
    from rplat.data.derive import RevisionRecipe, revise
    from rplat.data.export import export_revision
    from rplat.data.index import session_rights
    from rplat.data.loader import audit_view, training_view
    from rplat.schema import Rights

    capture = Rights().provenance
    done = _gen(rig, count=2)
    for eid in done.episode_ids:
        grant(rig, eid, "rlds")
    rig.ds.refresh()
    revised = revise(
        rig.ds,
        RevisionRecipe.from_dict(
            {
                "name": "generated only",
                "task": rig.task,
                "sessions": [done.session_id],
                "steps": [{"step": "split", "params": {"eval_fraction": 0}}],
            }
        ),
    ).revision
    view = training_view(rig.ds, revised)
    assert view.episodes and {e.source for e in view.episodes} == {"generated"}
    for e in view.episodes:
        rights = rig.ds.episode(e.id).rights
        assert rights.provenance == done.provenance and rights.provenance.startswith("sim:twin:")
        assert rights.provenance != capture
    audit = audit_view(rig.ds, revised)
    assert audit.episodes == len(view.episodes)
    out = tmp_path / "export"
    export_revision(rig.ds, revised, "rlds", out, fps=50)
    manifest = json.loads((out / "rplat_export.json").read_text())
    assert {e["episode_source"] for e in manifest["episodes"]} == {"generated"}
    assert {e["provenance"] for e in manifest["episodes"]} == {done.provenance}
    events = SessionReader(done.path).events()
    with pytest.raises(SessionError, match="never the station_capture default"):
        session_rights(events)
    fresh = Index(tmp_path / "fresh")
    fresh.ingest(done.path)  # a fresh index from the file alone agrees
    assert {e.rights.provenance for e in fresh.episodes(done.session_id)} == {done.provenance}


def test_a_generated_episode_inside_an_import_is_refused():
    """A rollout or watch copy of a generated episode carries an import claim: it is refused, never read as the
    importer's (or the capture) rights."""
    from rplat.data.index import _episode_rights

    events = [
        {"type": "source_import", "data": {"provenance": "rollout", "license": "mit"}},
        {"type": "episode_start", "episode_id": "ep_a", "data": {"source": "generated"}},
    ]
    with pytest.raises(SessionError, match="generated data is missing"):
        _episode_rights({"source": "generated"}, "generated", "sim", "ep_a", events)


def test_the_replay_digest_names_the_tray_the_episode_put_there():
    """Round 3 live lane: the recorded tray replaced the twin's while the printed digest named the twin's tray."""
    scene, state = _l3(geometry__tray__pos_m=[0.3, 0.3, 0.1])
    ep = SimpleNamespace(
        id="ep_tray", outcome="failure", station_id="sta_sim", initial_condition=InitialCondition(seed=3)
    )
    result = reproduce(
        scene,
        state,
        ep,
        [HOME, HOME],
        twin_id="tw_round3",
        hz=50.0,
        station_id="sta_sim",
        asset_pins=assets.pins(),
        states=[HOME, HOME],
    )
    asset_tray = [float(x) for x in sg.asset_scene().values["geometry.tray.pos_m"].value]
    assert result.applied_start["objects"]["tray"] == pytest.approx(asset_tray)
    assert result.twin_scene_digest == scene.digest()
    ran = scene.with_value(
        "geometry.tray.pos_m", result.applied_start["objects"]["tray"], "capture", "episode:ep_tray:start"
    )
    assert result.scene_digest == ran.digest() != scene.digest()
    assert "with the episode's tray" in result.text() and "applied ball" in result.text()
    same = _l3()[0]  # a twin whose tray is the asset's: what ran is the twin itself
    result = reproduce(
        same,
        _l3()[1],
        ep,
        [HOME, HOME],
        twin_id="tw_round3",
        hz=50.0,
        station_id="sta_sim",
        asset_pins=assets.pins(),
        states=[HOME, HOME],
    )
    assert result.scene_digest == result.twin_scene_digest == same.digest()


@pytest.mark.parametrize(
    "ball,match",
    [
        ([0.2, 0.0, 0.02], "ball_geom is 20.0 mm inside table"),
        ([0.2, 0.0, 0.0], "ball_geom is 40.0 mm inside table"),
    ],
)
def test_a_start_the_loaded_scene_cannot_hold_is_refused_before_motion(ball, match, monkeypatch):
    scene, state = _l3(geometry__ball__radius_m=0.04)
    ep = SimpleNamespace(
        id="ep_inside",
        outcome="failure",
        station_id="sta_sim",
        initial_condition=InitialCondition(
            objects={"ball": ball, "tray": [0.141, 0.162, 0.0]}, arm_start={"follower": list(HOME)}
        ),
    )
    commands = []
    original = sg._open

    def opened(*args, **kwargs):
        robot, s0 = original(*args, **kwargs)
        cmd = s0.command
        s0.command = lambda *a, **k: (commands.append(1), cmd(*a, **k))[1]
        return robot, s0

    monkeypatch.setattr(sg, "_open", opened)
    with pytest.raises(ReproduceRefused, match=f"not physically valid for the loaded scene: {match}"):
        reproduce(
            scene, state, ep, [HOME, HOME], twin_id="tw_round3", hz=50.0, station_id="sta_sim", states=[HOME, HOME]
        )
    assert commands == []


def test_generate_refuses_a_folder_a_rebuild_does_not_read(rig, tmp_path):  # noqa: F811
    """Round 3 live lane: --out outside sessions/ was dropped by the next rebuild while its derivation stayed."""
    from rplat.twin.generate import GenerateRefused, GeneratorSettings, generate

    elsewhere = tmp_path / "elsewhere"
    with pytest.raises(GenerateRefused, match="generated sessions go to the raw session folder"):
        generate(
            rig.ds,
            rig.rev,
            rig.scene,
            rig.state,
            GeneratorSettings(seed=1, count=1, steps=4),
            twin_id=rig.twin.id,
            out_dir=elsewhere,
            station_id=rig.station.id,
            snapshot_id=rig.snap.id,
            snapshot_digest=rig.snap.digest,
        )
    assert not elsewhere.exists() and not (tmp_path / "twin-generate-staging").exists()
    assert rig.ds.meta.find(Derivation, operation="twin_generate") == []
    done = _gen(rig, count=1)
    (rig.home / "sessions" / "real.mcap").write_bytes((rig.home / "real.mcap").read_bytes())
    index = Index(rig.ds.index.root)
    assert done.session_id in index.rebuild(rig.home / "sessions", meta=rig.ds.meta)
