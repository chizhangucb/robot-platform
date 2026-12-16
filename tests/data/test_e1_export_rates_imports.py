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
    assert (f"its session was imported by {named}, whose data may not use the commanded action" if named else
            "only a LeRobot import, which records no applied action") in str(e.value)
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


def _imported_session(path, *, skip, importer="lerobot_import"):
    """A session whose ``source_import`` event names ``importer``, with an applied action on every step but ``skip``:
    what the sink never writes, so a raw file is the only way to get one."""
    clock = Clock()
    meta = new_meta(workspace_id=new_id("ws"), station_id=new_id("sta"), started_at_ns=clock.t)
    w = SessionWriter(path, meta, clock_ns=clock)
    w.add_arm(ARM, JOINTS, 30.0)
    ep = new_id("ep")
    w.event("source_import", {"provenance": "path:/x@content-sha256:ab", "license": "mit", "importer": importer,
                              "episodes": [{"episode_id": ep, "task": "", "rights": {"license": "mit"}}]},
            t_ns=clock.t)
    w.begin_episode(ep, t_ns=clock.t, source="real")
    for i in range(12):
        t = clock.tick(HZ30)
        pos = [0.02 * i] * len(JOINTS)
        w.joint_states(ARM, t, pos, [0.0] * len(JOINTS))
        w.action_commanded(ARM, t, [p + 0.01 for p in pos])
        if i not in skip:
            w.action_applied(ARM, t + 1000, pos)
        w.control_step(ARM, t, i, control_source="human", takeover_phase="autonomous",
                       applied_time_ns=None if i in skip else t + 1000)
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
        with pytest.raises(ExportRefused, match=r"2 step\(s\) of arm follower have no applied action .* but 10 "
                                                r"step\(s\) do have one"):
            export_revision(world.ds, rev, "lerobot", tmp_path / "out")
        assert not (tmp_path / "out").exists()
        return
    export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert manifest(tmp_path / "out")["action_source"] == action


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
    recipe.write_text(json.dumps({"name": "imp", "task": got["task_id"], "sessions": sessions,
                                  "steps": [{"step": "curate"}]}))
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
    meta = (tmp_path / "out" / ("rlds_features.json" if fmt == "rlds" else "meta/info.json"))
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


@pytest.mark.parametrize(("hz", "fps", "ok"), [
    (29.95, 30, True), (30.05, 30, True), (29.94, 30, True), (30.06, 30, True), (29.93, 30, False),
    (30.1, 30, False), (31.0, 30, False),
    # exactly 0.2 percent off is taken, though the float distance reads a hair over it (Grok pass)
    (49.9, 50, True), (50.1, 50, True), (24.95, 25, True), (99.8, 100, True), (49.89, 50, False)])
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
    re-import of that export keeps both in its provenance, frame counts unchanged."""
    imported(world, tmp_path, fps=29.97, frames=200)
    out = tmp_path / "out"
    done = export_revision(world.ds, rev_of(world), "lerobot", out, fps=30)
    assert (done.fps, done.frames) == (30, 400)
    info = json.loads((out / "meta/info.json").read_text())
    assert (info["action_source"], info["recorded_rates_hz"], info["source"]) == ("commanded", [29.97], "real")
    back = LeRobotImport(out, units="radians")
    prov = back.provenance()
    assert prov["fps"] == 30.0 and prov["recorded_rates_hz"] == [29.97] and prov["action_stated"] == "commanded"
    assert any("recorded at [29.97] Hz and exported at 30 fps" in w for w in prov["warnings"])
    assert back.source == "real" and [len(e.frames) for e in back.episodes(10)] == [200, 200]


# ---------------------------------------------------------------- the import refuses a rate it cannot state


def test_a_feature_stating_another_fps_than_info_json_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", fps=30.0, video=False)
    edit_info(root, lambda d: d["features"]["action"].update(fps=29.97))
    with pytest.raises(ImportRefused, match="feature action states fps 29.97, meta/info.json fps 30.0"):
        LeRobotImport(root)


@pytest.mark.parametrize(("key", "value", "match"), [
    ("recorded_rates_hz", [], "recorded_rates_hz"), ("recorded_rates_hz", ["29.97"], "recorded_rates_hz"),
    ("recorded_rates_hz", [float("nan")], "recorded_rates_hz"), ("recorded_rates_hz", 29.97, "recorded_rates_hz"),
    ("action_source", "applied ", "action_source"), ("action_source", None, "action_source")])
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
