"""E1: export rates and imported data (CHI-1006, CHI-1025).

CHI-1006. A LeRobot import records the commanded action only, so every export of imported data was refused ("no
applied action") even after an Admin decided its licence. Now an episode none of whose steps has an applied action,
in a session whose own ``source_import`` event names the ``lerobot_import`` importer, exports its commanded action,
labelled ``action_source: commanded`` in ``rplat_export.json`` and in each format's own metadata. Captured data, any
other import and one export mixing the two are refused by name. Imported episodes have no task: the import records
one per dataset and prints it, and a recipe with no task, or a task that is no task id, names that fix.

CHI-1025. Since CHI-1014 an export's rate is the stated rate, exactly, so a stated 29.97 Hz could not be exported
at all. ``--fps 30`` now takes a stated rate within 0.2 percent of 30 and records each episode's stated rate. The
automatic rate is still exact, and its refusal names the ``--fps`` that takes it. The drift check is unchanged.

Every test here fails on main (origin/main 6689196)."""

import json

import numpy as np
import pyarrow.parquet as pq
import pytest
from dataset_helpers import ARM, JOINTS, EpSpec, World
from data_helpers import Clock, new_meta
from export_helpers import ALL, allow
from import_helpers import edit_info, write_dataset

from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport
from rplat.data.export import ExportRefused, export_revision
from rplat.data.loader import training_view
from rplat.data.session import SessionWriter
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.schema import new_id

HZ30 = 33_333_333
NTSC = round(1e9 / 29.97)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def imported(world, tmp_path, *, fps=30.0, frames=40, episodes=2, provenance=None, name="ds", **kw):
    """A LeRobot dataset imported into the world's index the way ``rplat import lerobot`` does (source, sink, gate),
    its licence decided by an Admin and every format allowed. Returns the imported episode ids."""
    root = write_dataset(tmp_path / name, episodes=episodes, frames=frames, fps=fps, video=False, license="mit", **kw)
    src = LeRobotImport(root)
    target = Target(world.ws or new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, world.home / "raw")
    prov = src.provenance() if provenance is None else provenance(src.provenance())
    written = write_sessions(src.episodes(10**6), target, prov, nominal_hz=src.fps)
    assert all(r.gate_passed for r in index_and_gate_all(written, world.index))
    for w in written:
        world.ds.paths[w.session_id] = w.path
    world.ds.refresh()
    world.ws = target.workspace_id
    ids = [e.id for e in world.index.episodes() if e.session_id in {w.session_id for w in written}]
    allow(world, ids, license="mit")
    return ids


def rev_of(world):
    return world.revise([{"step": "curate"}]).revision


def manifest(out):
    return json.loads((out / "rplat_export.json").read_text())


def read_parquet(path):
    return pq.read_table(path).to_pydict()


# ---------------------------------------------------------------- CHI-1006: imported data exports, labelled


@pytest.mark.parametrize("fmt", ALL)
def test_an_imported_dataset_exports_its_commanded_action_labelled_in_every_format(world, tmp_path, fmt):
    """Red on main: "40 step(s) of arm follower have no applied action ... (ADR 0008)"."""
    ids = imported(world, tmp_path)
    rev = rev_of(world)
    frames = list(training_view(world.ds, rev).frames())
    assert frames and all(f.applied is None for f in frames)
    out = tmp_path / "out"
    done = export_revision(world.ds, rev, fmt, out)
    assert (done.episodes, done.frames, done.fps) == (2, 80, 30)
    m = manifest(out)
    assert m["action"] == m["action_source"] == "commanded"
    assert "stand-in for the applied action" in m["applied_action_spec"]["source"]
    assert m["applied_action_spec"]["arms"][ARM]["space"] == "joint_position"
    assert [e["action_source"] for e in m["episodes"]] == ["commanded"] * 2
    assert {e["episode_id"] for e in m["episodes"]} == set(ids)
    assert all(e["episode_source"] == "real" and e["provenance"].startswith("path:") for e in m["episodes"])
    if fmt == "lerobot":
        info = json.loads((out / "meta/info.json").read_text())
        assert (info["action_source"], info["source"], info["fps"]) == ("commanded", "real", 30)
        eps = read_parquet(next((out / "meta/episodes").rglob("*.parquet")))
        assert eps["action_source"] == ["commanded"] * 2 and eps["length"] == [40, 40]
        got = np.array(read_parquet(out / "data/chunk-000/file-000.parquet")["action"])
        np.testing.assert_allclose(got, np.array([f.action for f in frames]), atol=1e-6)  # the commanded action
    elif fmt == "gr00t":
        info = json.loads((out / "meta/info.json").read_text())
        assert info["action_source"] == "commanded"
        lines = [json.loads(x) for x in (out / "meta/episodes.jsonl").read_text().splitlines()]
        assert [x["action_source"] for x in lines] == ["commanded"] * 2
    else:
        spec = json.loads((out / "rlds_features.json").read_text())
        assert spec["action_source"] == "commanded"
        assert [x["action_source"] for x in spec["episodes"]] == ["commanded"] * 2


def test_captured_data_still_needs_the_applied_action(world, tmp_path):
    """Station-captured data with no applied action at all stays refused, and the refusal says why."""
    ids = world.add([EpSpec(lead=2, move=10, trail=2, skip_applied=tuple(range(14)))])
    allow(world, ids)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev_of(world), "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert f"episode {ids[0]}: 14 step(s) of arm {ARM} have no applied action" in msg
    assert "only a LeRobot import" in msg and not (tmp_path / "out").exists()


@pytest.mark.parametrize("importer", [None, "rollout", "", "LeRobot Import"])
def test_another_importer_or_none_named_never_gets_the_stand_in(world, tmp_path, importer):
    """A session copied through the sink by any other source (rollout, watch), or whose import event names no
    importer, has no applied action either: refused, never read as a LeRobot import."""

    def prov(p):
        p = dict(p)
        p.pop("importer")
        if importer is not None:
            p["importer"] = importer
        return p

    imported(world, tmp_path, provenance=prov)
    with pytest.raises(ExportRefused, match="have no applied action") as e:
        export_revision(world.ds, rev_of(world), "lerobot", tmp_path / "out")
    named = importer.strip() if importer else None
    assert (
        f"its session was imported by {named}, whose data may not use the commanded action"
        if named
        else "only a LeRobot import, which records no applied action"
    ) in str(e.value)
    assert not (tmp_path / "out").exists()


def test_one_export_never_mixes_applied_and_commanded_actions(world, tmp_path):
    captured = world.add([EpSpec(lead=2, move=10, trail=2)])
    allow(world, captured)
    ids = imported(world, tmp_path, joints=JOINTS)  # the same arm, so only the action source differs
    rev = rev_of(world)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert "one action column holds one of them" in msg and captured[0] in msg and ids[0] in msg
    assert not (tmp_path / "out").exists()


def _imported_session(path, *, skip, importer="lerobot_import", pause=()):
    """A session whose ``source_import`` event names ``importer``, with an applied action on every step but ``skip``,
    and the steps in ``pause`` in the ``pause`` phase (dropped by the training view): what the sink never writes, so
    a raw file is the only way to get one."""
    clock = Clock()
    meta = new_meta(workspace_id=new_id("ws"), station_id=new_id("sta"), started_at_ns=clock.t)
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(ARM, JOINTS, 30.0)
    ep = new_id("ep")
    w.event(
        "source_import",
        {
            "provenance": "path:/x@content-sha256:ab",
            "license": "mit",
            "importer": importer,
            "episodes": [{"episode_id": ep, "task": "", "rights": {"license": "mit"}}],
        },
        t_ns=clock.t,
    )
    w.begin_episode(ep, t_ns=clock.t, source="real")
    for i in range(12):
        t = clock.tick(HZ30)
        pos = [0.02 * i] * len(JOINTS)
        w.joint_states(ARM, t, pos, [0.0] * len(JOINTS))
        w.action_commanded(ARM, t, [p + 0.01 for p in pos])
        if i not in skip:
            w.action_applied(ARM, t + 1000, pos)
        w.control_step(
            ARM,
            t,
            i,
            control_source="human",
            takeover_phase="pause" if i in pause else "autonomous",
            applied_time_ns=None if i in skip else t + 1000,
        )
    w.end_episode(t_ns=clock.t)
    w.close()
    return ep


@pytest.mark.parametrize(("skip", "action"), [((), "applied"), ((3, 4), None), (tuple(range(12)), "commanded")])
def test_an_import_with_applied_actions_exports_them_and_a_partial_one_is_refused(world, tmp_path, skip, action):
    path = tmp_path / "imp.mcap"
    ep = _imported_session(path, skip=skip)
    world.index.ingest(path)
    world.ds.paths[world.index.episode(ep).session_id] = path
    world.ds.refresh()
    world.ws = world.index.episode(ep).workspace_id
    allow(world, [ep], license="mit")
    rev = rev_of(world)
    if action is None:
        with pytest.raises(
            ExportRefused,
            match=r"2 step\(s\) of arm follower have no applied action .* but 10 "
            r"step\(s\) do have one",
        ):
            export_revision(world.ds, rev, "lerobot", tmp_path / "out")
        assert not (tmp_path / "out").exists()
        return
    export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert manifest(tmp_path / "out")["action_source"] == action


@pytest.mark.parametrize("fmt", ALL)
def test_an_applied_action_on_a_filtered_step_refuses_the_stand_in(world, tmp_path, fmt):
    """Round 1 (Codex probe_e1_partial). Red on 83ca312: the check ran over the training frames only, so one applied
    action on a pause frame (dropped by the view) and 11 steps without exported as ``commanded``. The partly-applied
    check now counts every step of the episode, before any filtering."""
    path = tmp_path / "imp.mcap"
    ep = _imported_session(path, skip=tuple(range(1, 12)), pause=(0,))
    world.index.ingest(path)
    world.ds.paths[world.index.episode(ep).session_id] = path
    world.ds.refresh()
    world.ws = world.index.episode(ep).workspace_id
    allow(world, [ep], license="mit")
    rev = rev_of(world)
    assert all(f.applied is None for f in training_view(world.ds, rev).frames())  # the view sees none of it
    with pytest.raises(
        ExportRefused,
        match=r"11 step\(s\) of arm follower have no applied action \(first: step 1\): "
        r"it was imported by lerobot_import, but 1 step\(s\) do have one",
    ):
        export_revision(world.ds, rev, fmt, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- CHI-1006: a task for imported episodes


def test_a_recipe_with_no_task_or_a_bad_one_names_the_fix(world):
    from rplat.data.derive import RevisionRecipe

    for task in (None, "", "imported", "task_0000"):
        d = {"name": "r", "sessions": ["ses_x"], "steps": []} | ({} if task is None else {"task": task})
        with pytest.raises(ValueError) as e:
            RevisionRecipe.from_dict(d)
        assert "rplat import lerobot` records a task for each dataset it imports and prints its id" in str(e.value)
        assert "validation error" not in str(e.value)


def test_the_import_command_records_a_task_a_recipe_picks_the_episodes_with(tmp_path, monkeypatch):
    """Red on main: no ``task_id`` in the import's output, so a CLI user had no task id to write a recipe with."""
    from typer.testing import CliRunner

    from rplat.cli import build_app

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    root = write_dataset(tmp_path / "ds", episodes=2, frames=30, fps=29.97, video=False, license="mit")

    def run(*args):
        r = CliRunner().invoke(build_app(), list(args))
        return r.exit_code, r.output

    code, out = run("--json", "import", "lerobot", str(root))
    assert code == 0, out
    got = json.loads(out)
    assert got["task_id"].startswith("task_") and got["task"] == "pick the cube" and got["fps"] == 29.97
    code, again = run("--json", "import", "lerobot", str(root), "--reimport")
    assert code == 0 and json.loads(again)["task_id"] == got["task_id"]  # one task per dataset revision
    code, text = run("import", "lerobot", str(root), "--reimport")
    assert code == 0 and f"task {got['task_id']} (pick the cube)" in text and "rate 29.97 Hz" in text
    sessions = [s["session_id"] for s in got["sessions"]]
    recipe = tmp_path / "r.yaml"
    recipe.write_text(
        json.dumps({"name": "imp", "task": got["task_id"], "sessions": sessions, "steps": [{"step": "curate"}]})
    )
    code, out = run("--json", "data", "revise", "--recipe", str(recipe))
    assert code == 0, out
    assert json.loads(out)["train"] == 2


# ---------------------------------------------------------------- CHI-1025: 29.97 Hz at --fps 30


@pytest.mark.parametrize("fmt", ALL)
def test_a_29_97_hz_recording_exports_at_fps_30_with_its_stated_rate_recorded(world, tmp_path, fmt):
    ids = world.add([EpSpec(lead=2, move=16, trail=2)] * 2, step_ns=NTSC, hz=29.97)
    allow(world, ids)
    rev = rev_of(world)
    done = export_revision(world.ds, rev, fmt, tmp_path / "out", fps=30)
    assert (done.fps, done.episodes, done.frames) == (30, 2, 40)
    m = manifest(tmp_path / "out")
    assert m["fps"] == 30 and m["recorded_rates_hz"] == [29.97] and "0.2%" in m["rate"]
    assert [e["recorded_hz"] for e in m["episodes"]] == [29.97, 29.97]
    meta = tmp_path / "out" / ("rlds_features.json" if fmt == "rlds" else "meta/info.json")
    assert json.loads(meta.read_text())["recorded_rates_hz"] == [29.97]
    if fmt == "lerobot":
        eps = read_parquet(next((tmp_path / "out/meta/episodes").rglob("*.parquet")))
        assert eps["recorded_hz"] == [29.97, 29.97]


def test_the_automatic_rate_stays_exact_and_names_the_fps_that_takes_it(world, tmp_path):
    ids = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=NTSC, hz=29.97)
    allow(world, ids)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev_of(world), "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert f"episode {ids[0]} was recorded at 29.97 Hz, and an export rate is a whole number" in msg
    assert "pass --fps 30" in msg and not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("hz", "fps", "ok"),
    [
        (29.95, 30, True),
        (30.05, 30, True),
        (29.94, 30, True),
        (30.06, 30, True),
        (29.93, 30, False),
        (30.1, 30, False),
        (31.0, 30, False),
        # exactly 0.2 percent off is taken, though the float distance reads a hair over it (Grok pass)
        (49.9, 50, True),
        (50.1, 50, True),
        (24.95, 25, True),
        (99.8, 100, True),
        (49.89, 50, False),
    ],
)
def test_only_rates_within_the_stated_tolerance_are_taken(world, tmp_path, hz, fps, ok):
    from rplat.data.export import base

    assert getattr(base, "RATE_TOLERANCE", None) == 0.002
    ids = world.add([EpSpec(lead=2, move=8, trail=2)], step_ns=round(1e9 / hz), hz=hz)
    allow(world, ids)
    rev = rev_of(world)
    if ok:
        assert export_revision(world.ds, rev, "lerobot", tmp_path / "out", fps=fps).fps == fps
        assert manifest(tmp_path / "out")["episodes"][0]["recorded_hz"] == hz
        return
    with pytest.raises(ExportRefused, match=f"was recorded at {hz:g} Hz, the export rate is {fps} Hz"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out", fps=fps)


def test_29_97_and_30_hz_episodes_export_together_at_fps_30_each_recorded(world, tmp_path):
    a = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=NTSC, hz=29.97)
    b = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    allow(world, a + b)
    export_revision(world.ds, rev_of(world), "lerobot", tmp_path / "out", fps=30)
    m = manifest(tmp_path / "out")
    assert {e["episode_id"]: e["recorded_hz"] for e in m["episodes"]} == {a[0]: 29.97, b[0]: 30.0}
    assert m["recorded_rates_hz"] == [29.97, 30.0]


def test_a_long_29_97_hz_episode_is_still_refused_by_the_drift_check(world, tmp_path):
    """The rate is taken, the frame times are not squashed: at 29.97 Hz a frame is a period off 30 Hz after about
    1000 frames, and the drift check (unchanged, E2 owns it) refuses it with the way out."""
    ids = world.add([EpSpec(lead=2, move=1100, trail=2)], step_ns=NTSC, hz=29.97)
    allow(world, ids)
    with pytest.raises(ExportRefused, match=r"recorded at 29\.970 Hz, declared 30 Hz, it drifts one period after"):
        export_revision(world.ds, rev_of(world), "lerobot", tmp_path / "out", fps=30)
    assert not (tmp_path / "out").exists()


def test_an_imported_29_97_hz_dataset_exports_at_fps_30_and_reads_back_into_an_import(world, tmp_path):
    """The two tickets together: a 29.97 Hz LeRobot import exports at --fps 30 labelled commanded and 29.97 Hz, and a
    re-import of that export keeps both in its provenance, frame counts unchanged, and states 29.97 Hz (round 1)."""
    imported(world, tmp_path, fps=29.97, frames=200)
    out = tmp_path / "out"
    done = export_revision(world.ds, rev_of(world), "lerobot", out, fps=30)
    assert (done.fps, done.frames) == (30, 400)
    info = json.loads((out / "meta/info.json").read_text())
    assert (info["action_source"], info["recorded_rates_hz"], info["source"]) == ("commanded", [29.97], "real")
    back = LeRobotImport(out, units="radians")
    prov = back.provenance()
    assert prov["fps"] == 30.0 and prov["recorded_rates_hz"] == [29.97] and prov["action_stated"] == "commanded"
    assert prov["session_rates_hz"] == [29.97] and prov["frame_times"] == "meta/rplat_frames.parquet time_ns"
    assert prov["warnings"] == []
    assert back.source == "real" and [len(e.frames) for e in back.episodes(10)] == [200, 200]
    assert back.rates_hz(10) == [29.97, 29.97]


# ---------------------------------------------------------------- the import refuses a rate it cannot state


def test_a_feature_stating_another_fps_than_info_json_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", fps=30.0, video=False)
    edit_info(root, lambda d: d["features"]["action"].update(fps=29.97))
    with pytest.raises(ImportRefused, match="feature action states fps 29.97, meta/info.json fps 30.0"):
        LeRobotImport(root)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("recorded_rates_hz", [], "recorded_rates_hz"),
        ("recorded_rates_hz", ["29.97"], "recorded_rates_hz"),
        ("recorded_rates_hz", [float("nan")], "recorded_rates_hz"),
        ("recorded_rates_hz", 29.97, "recorded_rates_hz"),
        ("action_source", "applied ", "action_source"),
        ("action_source", None, "action_source"),
    ],
)
def test_a_rate_or_action_marker_that_cannot_be_read_refuses_the_import(tmp_path, key, value, match):
    root = write_dataset(tmp_path / "ds", video=False)
    edit_info(root, lambda d: d.update({key: value}))
    with pytest.raises(ImportRefused, match=match):
        LeRobotImport(root)


def test_two_imports_of_one_dataset_racing_for_its_task_both_get_the_one_task(tmp_path):
    """The task is found, else put: a second import that put it between the other's find and put leaves one task,
    the same for both (a write-once id derived from workspace, origin and revision)."""
    from rplat.cli.import_ import _import_task
    from rplat.platform import Platform
    from rplat.schema import Task

    meta = Platform.ephemeral(tmp_path / "p").meta
    first = _import_task(meta, "ws_000000000000000a", "path:/d", "content-sha256:ab", ["pick"])
    real, finds = meta.try_get, []

    def find_misses_once(cls, rid):  # the other import put it after this one's find
        finds.append(rid)
        return None if cls is Task and len(finds) == 1 else real(cls, rid)

    meta.try_get = find_misses_once
    again = _import_task(meta, "ws_000000000000000a", "path:/d", "content-sha256:ab", ["another text"])
    assert again.id == first.id and again.name == "pick" and len(meta.find(Task)) == 1


# ---------------------------------------------------------------- round 1: a re-import keeps the real timing


def _reimport(world2, out, **kw):
    """``out`` (an rplat export) imported into ``world2`` the way ``rplat import lerobot`` does: each session states
    the rate ``rates_hz`` gives its episode. Returns the importer and the episode ids."""
    src = LeRobotImport(out, units="radians", **kw)
    target = Target(world2.ws or new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, world2.home / "raw")
    written = write_sessions(
        src.episodes(10**6), target, src.provenance(), nominal_hz=src.fps, episode_hz=src.rates_hz(10**6)
    )
    assert all(r.gate_passed for r in index_and_gate_all(written, world2.index))
    for w in written:
        world2.ds.paths[w.session_id] = w.path
    world2.ds.refresh()
    world2.ws = target.workspace_id
    ids = [e.id for e in world2.index.episodes() if e.session_id in {w.session_id for w in written}]
    allow(world2, ids, license="mit")
    return src, written


@pytest.mark.parametrize("fmt", ["lerobot", "gr00t"])
def test_a_reimported_fps_30_export_keeps_its_capture_times_and_its_recorded_rate(world, tmp_path, fmt):
    """Round 1 (Codex probe_e1_roundtrip, live second_gen.py). Red on 83ca312: the LeRobot path read the synthetic
    ``timestamp`` (frame_index / 30), shifting 199 of 200 frame times, and both paths stated 30 Hz, so the next
    export took the 29.97 Hz frames at 30 Hz with no --fps. Now every frame time is the capture time, to the
    nanosecond, each session states 29.97 Hz, and the next export without --fps is refused naming --fps 30."""
    from rplat.data.loader import read_tracks

    imported(world, tmp_path, fps=29.97, frames=200)
    rev = rev_of(world)
    before = {}
    for f in training_view(world.ds, rev).frames():
        before.setdefault(f.episode_id, []).append(f.time_ns)
    out = tmp_path / "out"
    export_revision(world.ds, rev, fmt, out, fps=30)
    order = [e["episode_id"] for e in manifest(out)["episodes"]]

    for k, ep in enumerate(LeRobotImport(out, units="radians").episodes(10)):  # the times first: red on 83ca312
        want = np.array(before[order[k]]) - before[order[k]][0]
        np.testing.assert_array_equal(np.array([f.time_ns for f in ep.frames]), want)

    world2 = World(tmp_path / "w2")
    src, written = _reimport(world2, out)
    assert src.rates_hz(10) == [29.97, 29.97] and src.provenance()["session_rates_hz"] == [29.97]
    for w in written:
        tr = read_tracks(w.path)
        assert tr.arms[ARM].nominal_hz == 29.97
        np.testing.assert_array_equal(np.diff(tr.arms[ARM].t), np.diff(np.array(before[order[written.index(w)]])))

    rev2 = rev_of(world2)
    with pytest.raises(ExportRefused) as e:
        export_revision(world2.ds, rev2, fmt, tmp_path / "again")
    assert "was recorded at 29.97 Hz, and an export rate is a whole number" in str(e.value)
    assert "pass --fps 30" in str(e.value) and not (tmp_path / "again").exists()
    export_revision(world2.ds, rev2, fmt, tmp_path / "again", fps=30)
    m = manifest(tmp_path / "again")
    assert m["recorded_rates_hz"] == [29.97] and [x["recorded_hz"] for x in m["episodes"]] == [29.97, 29.97]


def test_a_mixed_rate_export_reimports_each_episode_at_its_own_rate(world, tmp_path):
    """29.97 and 30 Hz episodes exported together at --fps 30 come back at 29.97 and 30 Hz, a session each; one
    session over both rates (``group="dataset"``) is refused, never stated at one of them."""
    from rplat.data.source_ingest import SinkRefused

    a = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=NTSC, hz=29.97)
    b = world.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    allow(world, a + b)
    out = tmp_path / "out"
    export_revision(
        world.ds,
        rev_of(world),
        "lerobot",
        out,
        fps=30,
    )
    want = {x["episode_index"]: x["recorded_hz"] for x in manifest(out)["episodes"]}
    src = LeRobotImport(out, units="radians")
    assert src.rates_hz(10) == [want[0], want[1]] and sorted(want.values()) == [29.97, 30.0]
    target = Target(new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, tmp_path / "raw")
    with pytest.raises(SinkRefused, match=r"the episodes state the rates \[29\.97, 30\.0\] Hz, and one session"):
        write_sessions(
            src.episodes(10), target, src.provenance(), nominal_hz=src.fps, group="dataset", episode_hz=src.rates_hz(10)
        )
    assert not list((tmp_path / "raw").glob("*.mcap"))


def _export_29_97(world, tmp_path, fmt="lerobot"):
    imported(world, tmp_path, fps=29.97, frames=40)
    out = tmp_path / f"out-{fmt}"
    export_revision(world.ds, rev_of(world), fmt, out, fps=30)
    return out


def _rehash(out):
    """``out``'s manifest made to list every file as it now is (a tamper that rewrote the manifest too), so a test
    reaches the check past the sha256 one."""
    import hashlib

    m = manifest(out)
    m["files"] = {
        p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "rplat_export.json"
    }
    (out / "rplat_export.json").write_text(json.dumps(m))


def _edit_episodes_table(out, fn):
    path = next((out / "meta/episodes").rglob("*.parquet"))
    d = pq.read_table(path).to_pydict()
    fn(d)
    import pyarrow as pa

    pq.write_table(pa.table(d), path)


@pytest.mark.parametrize(
    "case",
    [
        "no_side_table",
        "no_episode_rates",
        "episode_table_disagrees",
        "info_disagrees",
        "side_table_short",
        "side_table_float",
        "bad_rate",
    ],
)
def test_a_reimport_that_cannot_state_its_real_timing_is_refused(world, tmp_path, case):
    """Never invent timing: an export that says its episodes were recorded at 29.97 Hz but cannot say when each
    frame was, or which episode is at which rate, or whose places disagree, is refused by name. Red on 83ca312 (each
    imported at 30 Hz with frame_index / 30 times, a warning at most)."""
    out = _export_29_97(world, tmp_path)
    match = {
        "no_side_table": "neither a capture_time_ns column nor meta/rplat_frames.parquet",
        "no_episode_rates": "no per-episode file states each episode's recorded_hz",
        "episode_table_disagrees": "says recorded_hz 29.97, .* says 29.98|says recorded_hz 29.98, .* says 29.97",
        "info_disagrees": r"recorded_rates_hz \[29\.9\] is not the episodes' recorded_hz \[29\.97\]",
        "side_table_short": "39 capture times",
        "side_table_float": "rplat_frames.parquet has missing .* or ones that are not whole numbers",
        "bad_rate": "states recorded_hz None, not a rate above 0",
    }[case]
    if case == "no_side_table":
        (out / "meta/rplat_frames.parquet").unlink()
    elif case == "no_episode_rates":
        _edit_episodes_table(out, lambda d: d.pop("recorded_hz"))
        m = manifest(out)
        for e in m["episodes"]:
            e.pop("recorded_hz")
        (out / "rplat_export.json").write_text(json.dumps(m))
    elif case == "episode_table_disagrees":
        _edit_episodes_table(out, lambda d: d.update(recorded_hz=[29.98] * len(d["recorded_hz"])))
    elif case == "info_disagrees":
        edit_info(out, lambda d: d.update(recorded_rates_hz=[29.9]))
    elif case == "side_table_short":
        side = out / "meta/rplat_frames.parquet"
        t = pq.read_table(side)
        pq.write_table(t.filter(np.array(t["frame_index"].to_pylist()) < 39), side)
    elif case == "side_table_float":
        import pyarrow as pa

        side = out / "meta/rplat_frames.parquet"
        t = pq.read_table(side)
        pq.write_table(
            t.set_column(
                t.column_names.index("time_ns"), "time_ns", pa.array(np.array(t["time_ns"].to_pylist(), np.float64))
            ),
            side,
        )
    else:
        _edit_episodes_table(out, lambda d: d.update(recorded_hz=[None] * len(d["recorded_hz"])))
    _rehash(out)  # round 2: past the manifest's sha256, to the check each case is about
    with pytest.raises(ImportRefused, match=match):
        src = LeRobotImport(out, units="radians")
        list(src.episodes(10))


@pytest.mark.parametrize("case", ["removed", "float", "both"])
def test_a_gr00t_reimport_whose_capture_times_cannot_be_read_is_refused(world, tmp_path, case):
    import pyarrow as pa

    out = _export_29_97(world, tmp_path, "gr00t")
    for path in (out / "data").rglob("*.parquet"):
        t = pq.read_table(path)
        if case == "removed":
            t = t.drop_columns(["capture_time_ns"])
        elif case == "float":
            t = t.set_column(
                t.column_names.index("capture_time_ns"), "capture_time_ns", pa.array([float("nan")] * len(t))
            )
        pq.write_table(t, path)
    if case == "both":
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([0], pa.int64()),
                    "frame_index": pa.array([0], pa.int64()),
                    "time_ns": pa.array([0], pa.int64()),
                }
            ),
            out / "meta/rplat_frames.parquet",
        )
    _rehash(out)  # round 2: past the manifest's sha256, to the check each case is about
    match = {
        "removed": "neither a capture_time_ns column nor meta/rplat_frames.parquet",
        "float": "capture_time_ns has missing capture times, or ones that are not whole nanoseconds",
        "both": "both its capture_time_ns column and meta/rplat_frames.parquet",
    }[case]
    with pytest.raises(ImportRefused, match=match):
        list(LeRobotImport(out, units="radians").episodes(10))


def test_a_plain_lerobot_dataset_keeps_todays_timing(tmp_path):
    """No rplat capture times, no recorded_hz: the sessions state info.json's fps and keep the dataset's timestamp,
    as before round 1."""
    root = write_dataset(tmp_path / "ds", episodes=2, frames=30, fps=29.97, video=False)
    src = LeRobotImport(root)
    prov = src.provenance()
    assert src.rates_hz(10) == [29.97, 29.97] and prov["frame_times"] == "timestamp"
    assert prov["session_rates_hz"] == [29.97] and prov["warnings"] == []
    ts = np.array(pq.read_table(next((root / "data").rglob("*.parquet"))).to_pydict()["timestamp"][:30], np.float64)
    got = np.array([f.time_ns for f in next(src.episodes(1)).frames])
    np.testing.assert_array_equal(got, np.rint((ts - ts[0]) * 1e9).astype(np.int64))


@pytest.mark.parametrize("fmt", ["lerobot", "gr00t"])
def test_the_import_command_states_each_recorded_rate_and_refuses_one_session_over_two(
    world, tmp_path, monkeypatch, fmt
):
    """By CLI (cli/import_.py stated info.json's fps for every session on 83ca312): the re-import of a 29.97 Hz
    export at --fps 30 prints and states 29.97 Hz; a mixed-rate export with --group dataset is refused, nothing
    written."""
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.data.loader import read_tracks

    out = _export_29_97(world, tmp_path, fmt)
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    for var in ("RPLAT_TOKEN", "RPLAT_META", "RPLAT_LOGIN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)

    def run(*args):
        r = CliRunner().invoke(build_app(), list(args))
        return r.exit_code, r.output

    code, got = run("--json", "import", "lerobot", str(out), "--units", "radians")
    assert code == 0, got
    got = json.loads(got)
    assert {read_tracks(s["raw"]).arms["follower"].nominal_hz for s in got["sessions"]} == {29.97}
    assert (got["fps"], got["rates_hz"], got["warnings"]) == (30.0, [29.97], [])
    code, text = run("import", "lerobot", str(out), "--units", "radians", "--reimport")
    assert code == 0, text
    assert "rate 29.97 Hz: each session states its episode's recorded_hz" in text and "exported at 30 fps" in text

    w3 = World(tmp_path / "w3")
    a = w3.add([EpSpec(lead=2, move=16, trail=2)], step_ns=NTSC, hz=29.97)
    b = w3.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    allow(w3, a + b)
    mixed = tmp_path / "mixed"
    export_revision(w3.ds, rev_of(w3), fmt, mixed, fps=30)
    before = sorted((home / "sessions").glob("*.mcap"))
    code, text = run("import", "lerobot", str(mixed), "--units", "radians", "--group", "dataset")
    assert code == 2 and "recorded at [29.97, 30.0] Hz (recorded_hz), and one session states one rate" in text
    assert sorted((home / "sessions").glob("*.mcap")) == before


# ---------------------------------------------------------------- round 2: rplat timing data is used only when verified
#
# Coordinator decision. rplat timing data (``meta/rplat_frames.parquet``, ``capture_time_ns``, ``recorded_hz`` or
# ``recorded_rates_hz`` anywhere) is used only when it is verified; if any check fails, or the manifest is missing, or
# the recorded rates were stripped while capture times remain, the import is refused by name, never imported as a
# plain dataset. A dataset with none of it is plain, as before. The tamper cases are the live lane's (tamper.py L01 to
# L24, G01 to G09, tamper_mix.py) and the Codex lane's (probe_round2.py, probe_round2_crafted.py).

SIDE = "meta/rplat_frames.parquet"
VERIFIED = "rplat timing data is used only when it is verified"


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """Untampered exports, built once: the 29.97 Hz import at --fps 30 in LeRobot and GR00T (2 episodes of 40 frames),
    two other LeRobot exports of the same shape (30 Hz, and 23.976 Hz at --fps 24), and a LeRobot export of a 29.97
    Hz and a 30 Hz recording at --fps 30 (an episode each, 20 frames)."""
    base = tmp_path_factory.mktemp("e1r2")
    out = {}
    for name, fmt, hz, fps in (
        ("lerobot", "lerobot", 29.97, 30),
        ("gr00t", "gr00t", 29.97, 30),
        ("other30", "lerobot", 30.0, 30),
        ("other24", "lerobot", 23.976, 24),
    ):
        w = World(base / f"w-{name}")
        imported(w, base / name, fps=hz, frames=40)
        out[name] = base / name / "out"
        export_revision(w.ds, rev_of(w), fmt, out[name], fps=fps)
    w = World(base / "w-mix")
    a = w.add([EpSpec(lead=2, move=16, trail=2)], step_ns=NTSC, hz=29.97)
    b = w.add([EpSpec(lead=2, move=16, trail=2)], step_ns=HZ30, hz=30.0)
    allow(w, a + b)
    out["mix"] = base / "mix" / "out"
    export_revision(w.ds, rev_of(w), "lerobot", out["mix"], fps=30)
    return out


def _copy(exports, name, tmp_path):
    import shutil

    return shutil.copytree(exports[name], tmp_path / name)


def _side(fn):
    def edit(d):
        import pyarrow as pa

        t = pq.read_table(d / SIDE)
        rows = t.to_pydict()
        fn(rows)
        typed = all(not isinstance(v, float) for v in rows["time_ns"])
        pq.write_table(pa.Table.from_pydict(rows, schema=t.schema if typed else None), d / SIDE)

    return edit


def _ix(t, ep, fr=None):
    return [
        i for i, (e, f) in enumerate(zip(t["episode_index"], t["frame_index"])) if e == ep and (fr is None or f == fr)
    ]


def _rows(t, keep):
    for k in t:
        t[k] = [t[k][i] for i in keep]


def _edit_one(t):
    for i in _ix(t, 0, 10):
        t["time_ns"][i] += 5_000_000


def _shift_ep(t):
    for i in _ix(t, 0):
        t["time_ns"][i] += 1_000_000_000


def _shift_tail(t):
    for i in _ix(t, 0):
        if t["frame_index"][i] >= 20:
            t["time_ns"][i] += 20_000_000


def _stretch(t):
    t0 = min(t["time_ns"])
    t["time_ns"] = [int(t0 + (x - t0) * 1.001) for x in t["time_ns"]]


def _reorder(t):
    _rows(t, list(np.random.default_rng(0).permutation(len(t["time_ns"]))))


def _reverse(t):
    _rows(t, list(range(len(t["time_ns"])))[::-1])


def _swap_two(t):
    a, b = _ix(t, 0, 5)[0], _ix(t, 0, 6)[0]
    t["time_ns"][a], t["time_ns"][b] = t["time_ns"][b], t["time_ns"][a]


def _dup(t, bump=0):
    i = _ix(t, 0, 3)[0]
    for k in t:
        t[k].append(t[k][i])
    t["time_ns"][-1] += bump


def _truncate(t):
    _rows(t, [i for i in range(len(t["time_ns"])) if not (t["episode_index"][i] == 1 and t["frame_index"][i] == 39)])


def _swap_eps(t):
    t["episode_index"] = [1 - e for e in t["episode_index"]]


def _extra_ep(t, k=7):
    for i in _ix(t, 0):
        for c in t:
            t[c].append(t[c][i])
        t["episode_index"][-1] = k


def _float_ns(t):
    t["time_ns"] = [float(x) for x in t["time_ns"]]


def _nan_ns(t):
    _float_ns(t)
    t["time_ns"][_ix(t, 0, 4)[0]] = float("nan")


def _json(rel, fn):
    def edit(d):
        p = d / rel
        if rel.endswith(".jsonl"):
            rows = [json.loads(x) for x in p.read_text().splitlines()]
            fn(rows)
            p.write_text("".join(json.dumps(x) + "\n" for x in rows))
        else:
            j = json.loads(p.read_text())
            fn(j)
            p.write_text(json.dumps(j))

    return edit


def _table(fn):
    return lambda d: _edit_episodes_table(d, fn)


def _all(*edits):
    def edit(d):
        for e in edits:
            e(d)

    return edit


def _man_hz(v, *ks):
    def fn(j):
        for k in ks:
            j["episodes"][k]["recorded_hz"] = v

    return fn


def _info_rates(v):
    return _json("meta/info.json", lambda j: j.pop("recorded_rates_hz") if v is None else j.update(recorded_rates_hz=v))


def _strip_man(j):
    for e in j["episodes"]:
        e.pop("recorded_hz", None)


def _data(fn):
    def edit(d):
        import pyarrow as pa

        p = sorted((d / "data").rglob("*.parquet"))[0]
        t = pq.read_table(p).to_pydict()
        fn(t)
        pq.write_table(pa.Table.from_pydict(t), p)

    return edit


def _cap(fn):
    def edit(t):
        fn(t["capture_time_ns"])

    return edit


def _swap_cap(c):
    c[5], c[6] = c[6], c[5]


def _nan_cap(c):
    c[:] = [float(x) for x in c]
    c[4] = float("nan")


def _null_cap(c):
    c[4] = None


def _equal_cap(c):
    c[6] = c[5]


def _edit_cap(c):
    c[10] += 5_000_000


def _copy_side(src):
    def edit(d):
        import shutil

        shutil.copy(src / SIDE, d / SIDE)

    return edit


SHA = r"its sha256 is not the one rplat_export\.json lists \(changed after the export\)"
TAMPER = {  # case: (export, edit, what the refusal names); every one refused, a8f5f9f accepted the marked ones
    "L01_edit_one_time": ("lerobot", _side(_edit_one), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted, 5 ms off
    "L02_shift_whole_episode": ("lerobot", _side(_shift_ep), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted
    "L03_shift_tail_20ms": ("lerobot", _side(_shift_tail), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted, 20 ms off
    "L04_stretch_0.1pct": ("lerobot", _side(_stretch), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted, 1.97 ms off
    "L05_reorder_rows": ("lerobot", _side(_reorder), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted (sorted)
    "L06_swap_two_times": ("lerobot", _side(_swap_two), f"{SIDE}: {SHA}"),
    "L07_dup_row_same": ("lerobot", _side(_dup), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted (collapsed)
    "L08_dup_row_diff": ("lerobot", _side(lambda t: _dup(t, 1)), f"{SIDE}: {SHA}"),
    "L09_truncate_last": ("lerobot", _side(_truncate), f"{SIDE}: {SHA}"),
    "L10_swap_episode_index": ("lerobot", _side(_swap_eps), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted
    "L11_extra_episode": ("lerobot", _side(_extra_ep), f"{SIDE}: {SHA}"),  # a8f5f9f: accepted (ignored)
    "L12_float_ns": ("lerobot", _side(_float_ns), f"{SIDE}: {SHA}"),
    "L13_nan_ns": ("lerobot", _side(_nan_ns), f"{SIDE}: {SHA}"),
    "L14_delete_side": (
        "lerobot",
        lambda d: (d / SIDE).unlink(),
        f"{SIDE} is listed in rplat_export.json and carries timing or rates, but is not in the dataset",
    ),
    "L15_swap_side_other_export_30": ("lerobot", "other30", f"{SIDE}: {SHA}"),  # a8f5f9f: accepted, 30 Hz times
    "L16_swap_side_other_export_23_976": ("lerobot", "other24", f"{SIDE}: {SHA}"),  # a8f5f9f: accepted, 492 ms off
    "L17_hz_ep_table_only": (
        "lerobot",
        _table(lambda t: t["recorded_hz"].__setitem__(0, 25.0)),
        f"meta/episodes/chunk-000/file-000.parquet: {SHA}",
    ),
    "L18_hz_manifest_only": (
        "lerobot",
        _json("rplat_export.json", _man_hz(25.0, 0)),
        "says recorded_hz 29.97, rplat_export.json says 25",
    ),
    "L19_hz_all_places_25": (
        "lerobot",
        _all(
            _table(lambda t: t["recorded_hz"].__setitem__(0, 25.0)),
            _json("rplat_export.json", _man_hz(25.0, 0)),
            _info_rates([25.0, 29.97]),
        ),
        f"meta/info.json: {SHA}",
    ),  # a8f5f9f: accepted, a session stating 25 Hz
    "L20_hz_all_places_30": (
        "lerobot",
        _all(
            _table(lambda t: t.update(recorded_hz=[30.0, 30.0])),
            _json("rplat_export.json", _man_hz(30.0, 0, 1)),
            _info_rates([30.0]),
        ),
        f"meta/info.json: {SHA}",
    ),  # a8f5f9f: accepted, sessions stating 30 Hz
    "L21_strip_hz_keep_info": (
        "lerobot",
        _all(_table(lambda t: t.pop("recorded_hz")), _json("rplat_export.json", _strip_man)),
        f"meta/episodes/chunk-000/file-000.parquet: {SHA}",
    ),
    "L22_strip_hz_and_info": (
        "lerobot",
        _all(_table(lambda t: t.pop("recorded_hz")), _json("rplat_export.json", _strip_man), _info_rates(None)),
        "recorded rates stripped while capture times remain",
    ),  # a8f5f9f: imported as plain
    "L23_delete_manifest": (
        "lerobot",
        lambda d: (d / "rplat_export.json").unlink(),
        "rplat_export.json is missing or cannot be read",
    ),  # a8f5f9f: accepted, unverified
    "L24_info_rates_mismatch": ("lerobot", _info_rates([29.97, 30.0]), f"meta/info.json: {SHA}"),
    "G01_capture_not_rising": ("gr00t", _data(_cap(_swap_cap)), f"episode_000000.parquet: {SHA}"),
    "G02_capture_nan": ("gr00t", _data(_cap(_nan_cap)), f"episode_000000.parquet: {SHA}"),
    "G03_capture_null": ("gr00t", _data(_cap(_null_cap)), f"episode_000000.parquet: {SHA}"),
    "G04_capture_equal_pair": ("gr00t", _data(_cap(_equal_cap)), f"episode_000000.parquet: {SHA}"),
    "G05_capture_edit_one": ("gr00t", _data(_cap(_edit_cap)), f"episode_000000.parquet: {SHA}"),  # a8f5f9f: accepted
    "G06_capture_drop_col_one_file": (
        "gr00t",
        _data(lambda t: t.pop("capture_time_ns")),
        f"episode_000000.parquet: {SHA}",
    ),
    "G07_gr00t_plus_side_table": (
        "gr00t",
        "lerobot",
        f"{SIDE} carries timing or rates, and rplat_export.json does not list it",
    ),
    "G08_hz_jsonl_only": (
        "gr00t",
        _json("meta/episodes.jsonl", lambda j: j[0].__setitem__("recorded_hz", 25.0)),
        f"meta/episodes.jsonl: {SHA}",
    ),
    "G09_strip_hz_all": (
        "gr00t",
        _all(
            _json("meta/episodes.jsonl", lambda j: [e.pop("recorded_hz") for e in j]),
            _json("rplat_export.json", _strip_man),
            _info_rates(None),
        ),
        "recorded rates stripped while capture times remain",
    ),  # a8f5f9f: imported as plain
}


def _mix_swap(d):
    """tamper_mix.py: each episode given the other's capture times (the 29.97 Hz and the 30 Hz one, same length)."""
    _side(_swap_eps)(d)


@pytest.mark.parametrize("case", sorted(TAMPER))
def test_a_tampered_rplat_export_is_refused_by_name(exports, tmp_path, case):
    """Live tamper.py, round 2. Red on a8f5f9f for L01 to L05, L07, L10, L11, L15, L16, L19, L20, L22, L23, G05 and
    G09 (imported with no refusal, most with other frame times or rates than the export's); the rest were refused on
    a8f5f9f too and stay refused. Every refusal names the file and the check."""
    name, edit, match = TAMPER[case]
    d = _copy(exports, name, tmp_path)
    (_copy_side(exports[edit]) if isinstance(edit, str) else edit)(d)
    with pytest.raises(ImportRefused, match=match) as e:
        list(LeRobotImport(d, units="radians").episodes(10))
    assert VERIFIED in str(e.value) or case == "L18_hz_manifest_only"


def test_a_mixed_rate_export_whose_side_table_swaps_episodes_is_refused(exports, tmp_path):
    """Live tamper_mix.py. Red on a8f5f9f: each session stated one rate over the other episode's spacing (the 29.97 Hz
    session got 30.000 Hz times, the 30 Hz one 29.970 Hz). Refused by the side table's sha256 and, with the manifest
    rewritten to match, by the episode identity each row names."""
    d = _copy(exports, "mix", tmp_path)
    _mix_swap(d)
    with pytest.raises(ImportRefused, match=f"{SIDE}: {SHA}"):
        LeRobotImport(d, units="radians")
    _rehash(d)
    with pytest.raises(ImportRefused, match=f"{SIDE}: episode 0 rows name another rplat episode or segment"):
        list(LeRobotImport(d, units="radians").episodes(10))


CRAFTED = {  # rule 1, check by check: the manifest rewritten to match (probe_round2_crafted.py), so the sha256 passes
    "duplicate_row": (_side(_dup), "episode 0 arm follower frame indexes are not 0 to 40 once each, in order"),
    "reversed_rows": (_side(_reverse), "episode 0 arm follower frame indexes are not 0 to 39 once each, in order"),
    "extra_episode": (_side(lambda t: _extra_ep(t, 99)), "episode 99 is not one rplat_export.json lists"),
    "missing_row": (_side(_truncate), "episode 1 has 40 frames, meta/rplat_frames.parquet 39 capture times"),
    "wrong_episode_id": (
        _side(lambda t: t.update(episode_id=["ep_wrong"] * len(t["episode_id"]))),
        "episode 0 rows name another rplat episode or segment",
    ),
    "swapped_episode_index": (_side(_swap_eps), "rows name another rplat episode or segment"),
    "times_not_rising": (_side(_swap_two), "episode 0 capture times do not strictly rise .first problem at frame 6"),
    "spacing_off_recorded_hz": (
        _side(lambda t: t.update(time_ns=[int(x * 1.01) for x in t["time_ns"]])),
        r"states recorded_hz 29.97, and its capture times are 29.67\d Hz apart on average, "
        r"more than 0.2% off",
    ),
    "rate_25_everywhere": (
        _all(
            _table(lambda t: t["recorded_hz"].__setitem__(0, 25.0)),
            _json("rplat_export.json", _man_hz(25.0, 0)),
            _info_rates([25.0, 29.97]),
            _json("rplat_export.json", lambda j: j.update(recorded_rates_hz=[25.0, 29.97])),
        ),
        "states recorded_hz 25, and its capture times are 29.970 Hz apart",
    ),
    "episode_id_in_table": (
        _table(lambda t: t["rplat_episode_id"].__setitem__(1, "ep_other")),
        "file-000.parquet: episode 1 names rplat episode 'ep_other', rplat_export.json",
    ),
    "episode_gone_from_data": (
        _data(
            lambda t: [
                t[k].__setitem__(slice(None), [v for v, e in zip(t[k], t["episode_index"]) if e == 0])
                for k in sorted(t, key=lambda c: c == "episode_index")
            ]
        ),
        "episode 1 has 0 frames|episodes \\[1\\], which rplat_export.json lists, have no frames",
    ),
    "gr00t_edit_one": ("gr00t", _data(_cap(_edit_cap)), None),
    "gr00t_equal_pair": ("gr00t", _data(_cap(_equal_cap)), "episode 0 capture times do not strictly rise"),
    "gr00t_short_episode": (
        "gr00t",
        _data(lambda t: [t[k].pop() for k in t]),  # Codex wrong_length: a8f5f9f took it
        "episode 0 has 39 frames, rplat_export.json says 40",
    ),
    "gr00t_unlisted_episode": (
        "gr00t",
        _data(lambda t: t.update(episode_index=[99] * len(t["episode_index"]))),
        "episode 99 is not one rplat_export.json lists",
    ),
    "gr00t_episode_id": (
        "gr00t",
        _json("meta/episodes.jsonl", lambda j: j[0].__setitem__("episode_id", "ep_x")),
        "meta/episodes.jsonl: episode 0 names rplat episode 'ep_x'",
    ),
}


@pytest.mark.parametrize("case", sorted(CRAFTED))
def test_rule_1_rplat_timing_is_used_only_when_every_check_holds(exports, tmp_path, case):
    """Rule 1, each check on its own (Codex probe_round2.py and probe_round2_crafted.py: on a8f5f9f a duplicated row,
    reversed rows, an extra episode and a replaced episode_id were all imported, with or without a matching
    manifest). With the manifest rewritten to list the tampered files, each one is still refused by the check it
    breaks. A capture time moved within its frame's slot with a matching manifest (gr00t_edit_one) breaks none of
    them: it is imported, at the tampered times, as the rule says (the sha256 is what catches it, above)."""
    spec = CRAFTED[case]
    name, edit, match = spec if len(spec) == 3 else ("lerobot", *spec)
    d = _copy(exports, name, tmp_path)
    edit(d)
    _rehash(d)
    if match is None:
        assert len(list(LeRobotImport(d, units="radians").episodes(10))) == 2
        return
    with pytest.raises(ImportRefused, match=match) as e:
        list(LeRobotImport(d, units="radians").episodes(10))
    assert VERIFIED in str(e.value)


@pytest.mark.parametrize("name", ["lerobot", "gr00t", "mix", "other24"])
def test_rule_1_a_verified_export_still_comes_back_with_its_capture_times(exports, tmp_path, name):
    """Rule 1, the other side: an untampered export (and one whose manifest is rewritten to the same digests) is
    verified and imported with its capture times and recorded rates."""
    d = _copy(exports, name, tmp_path)
    m = manifest(d)
    src = LeRobotImport(d, units="radians")
    eps = list(src.episodes(10))
    assert src.rates_hz(10) == [e["recorded_hz"] for e in m["episodes"]]
    for got, e in zip(eps, m["episodes"]):
        assert len(got.frames) == e["frames"] and got.frames[-1].time_ns == e["end_time_ns"] - e["start_time_ns"]
    _rehash(d)
    assert [f.time_ns for e in LeRobotImport(d, units="radians").episodes(10) for f in e.frames] == [
        f.time_ns for e in eps for f in e.frames
    ]


@pytest.mark.parametrize(
    "case",
    [
        "no_manifest",
        "manifest_unreadable",
        "no_files_map",
        "rates_stripped_lerobot",
        "rates_stripped_gr00t",
        "side_table_alone",
        "capture_column_alone",
    ],
)
def test_rule_2_unverifiable_rplat_timing_is_refused_never_imported_plain(exports, tmp_path, case):
    """Rule 2. rplat timing data that cannot be verified refuses the import by name: no manifest (L23), a manifest
    with no digests, recorded rates stripped while capture times remain (L22, G09, here with the manifest rewritten
    to match), and capture times with nothing else (a side table or a capture_time_ns column added to a plain
    dataset). Red on a8f5f9f: each was imported as a plain dataset, at info.json's fps and frame_index / fps times."""
    plain = write_dataset(tmp_path / "plain", episodes=2, frames=40, fps=29.97, video=False, license="mit")
    d = {
        "no_manifest": "lerobot",
        "manifest_unreadable": "lerobot",
        "no_files_map": "gr00t",
        "rates_stripped_lerobot": "lerobot",
        "rates_stripped_gr00t": "gr00t",
    }.get(case)
    d = _copy(exports, d, tmp_path) if d else plain
    if case == "no_manifest":
        (d / "rplat_export.json").unlink()
        match = "rplat_export.json is missing or cannot be read, and the dataset carries rplat timing data"
    elif case == "manifest_unreadable":
        (d / "rplat_export.json").write_text("{not json")
        match = "rplat_export.json is missing or cannot be read"
    elif case == "no_files_map":
        _json("rplat_export.json", lambda j: j.pop("files"))(d)
        match = "rplat_export.json has no files map of sha256 digests"
    elif case == "rates_stripped_lerobot":
        _all(
            _table(lambda t: t.pop("recorded_hz")),
            _json("rplat_export.json", _strip_man),
            _info_rates(None),
            _json("rplat_export.json", lambda j: j.pop("recorded_rates_hz")),
        )(d)
        _rehash(d)
        match = "no episode states its recorded_hz, .*recorded rates stripped while capture times remain"
    elif case == "rates_stripped_gr00t":
        _all(
            _json("meta/episodes.jsonl", lambda j: [e.pop("recorded_hz") for e in j]),
            _json("rplat_export.json", _strip_man),
            _info_rates(None),
            _json("rplat_export.json", lambda j: j.pop("recorded_rates_hz")),
        )(d)
        _rehash(d)
        match = "no episode states its recorded_hz, .*recorded rates stripped while capture times remain"
    elif case == "side_table_alone":
        _copy_side(exports["lerobot"])(d)
        match = f"rplat_export.json is missing or cannot be read, and the dataset carries rplat timing data \\({SIDE}"
    else:
        _data(lambda t: t.update(capture_time_ns=list(range(len(t["timestamp"])))))(d)
        match = (
            "rplat_export.json is missing or cannot be read, and the dataset carries rplat timing data "
            r"\(capture_time_ns in data/"
        )
    with pytest.raises(ImportRefused, match=match) as e:
        list(LeRobotImport(d, units="radians").episodes(10))
    assert VERIFIED in str(e.value)


@pytest.mark.parametrize("fps", [30.0, 29.97, 15.0])
def test_rule_3_a_dataset_with_no_rplat_timing_data_is_plain_as_before(tmp_path, fps):
    """Rule 3 (live thirdparty.py: main and this branch import the same sessions): no side table, no capture_time_ns,
    no recorded_hz or recorded_rates_hz, so no check runs and nothing changes. The sessions state info.json's fps
    and keep the dataset's timestamp, and its README or any other file it adds is never looked for in a manifest."""
    root = write_dataset(tmp_path / "ds", episodes=3, frames=50, fps=fps, video=False, license="mit")
    src = LeRobotImport(root)
    assert src.rplat_timing == [] and src.frame_times == "timestamp"
    eps = list(src.episodes(10))
    assert src.rates_hz(10) == [fps] * 3 and src.provenance()["session_rates_hz"] == [fps]
    t = pq.read_table(next((root / "data").rglob("*.parquet"))).to_pydict()
    for k, ep in enumerate(eps):
        ts = np.array([x for x, e in zip(t["timestamp"], t["episode_index"]) if e == k], np.float64)
        np.testing.assert_array_equal([f.time_ns for f in ep.frames], np.rint((ts - ts[0]) * 1e9).astype(np.int64))


def test_the_importer_decodes_parquet_without_arrow_threads():
    """Round 2 (coordinator follow-up on probe runs that never ended): with Arrow's thread pool, `rplat import
    lerobot` refused in the constructor hung for ever at exit in 10 of 40 runs on 50c464c (sampled:
    ``Py_Exit`` -> ``arrow::internal::ThreadPool::Shutdown``, the refusal already printed), 0 of 40 on a8f5f9f and
    main 400b1db, whose refusals come later. Every parquet read of the importer runs on the calling thread."""
    import ast
    import inspect

    import rplat.adapters.data_source.lerobot_import as mod

    assert mod.THREADS is False
    calls = [
        n
        for n in ast.walk(ast.parse(inspect.getsource(mod)))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in ("read_table", "ParquetDataset", "iter_batches")
    ]
    assert calls and all(
        any(k.arg == "use_threads" and isinstance(k.value, ast.Name) and k.value.id == "THREADS" for k in c.keywords)
        for c in calls
    )
