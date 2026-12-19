"""LeRobot import: a fixture dataset round trips, rights and hashes are recorded, bad data is refused or flagged."""

import hashlib
import math

import pytest
from export_helpers import admin_grant
from import_helpers import do_import, edit_info, edit_rows, frames_of, write_dataset
from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport
from rplat.adapters.data_source._lerobot_fixture import JOINTS
from rplat.data.index import LICENSE_UNKNOWN, Index, RightsRefused
from rplat.data.session import SessionReader, sha256_file

FPS = 30.0


@pytest.fixture
def root(tmp_path):
    return write_dataset(tmp_path / "ds", episodes=3, frames=40, fps=FPS)


# ---------------------------------------------------------------- the round trip


@pytest.mark.parametrize("layout", ["v3", "v2"])
def test_a_fixture_dataset_round_trips(tmp_path, layout):
    root = write_dataset(tmp_path / "ds", episodes=3, frames=40, fps=FPS, layout=layout)
    src, idx, results = do_import(root, tmp_path / "home")
    assert len(results) == 3 and all(r.gate_passed for r in results)  # one session per episode
    import pyarrow.parquet as pq

    expect = {}
    for p in sorted((root / "data").rglob("*.parquet")):
        t = pq.read_table(p).to_pydict()
        for ep, state, act in zip(t["episode_index"], t["observation.state"], t["action"]):
            expect.setdefault(ep, []).append((state, act))
    got = []
    for r in results:
        (ep_id,) = r.written.episode_ids
        fr = frames_of(r.written.path)
        reader = SessionReader(r.written.path)
        assert reader.sealed and reader.meta.mode == "teleop"
        got.append(
            (
                [f.commanded for f in fr],
                [m.data["position"] for m in reader.messages(["/arm/follower/joint_states"])],
                [f.log_time_ns for f in fr],
            )
        )
        assert [s.names for s in reader.streams() if s.kind == "joint_states"] == [JOINTS]  # ".pos" is gone
        ep = idx.episode(ep_id)
        assert ep.num_frames == 40 and ep.source == "real" and not ep.validity_flags and ep.end_reason == "finished"
    assert len(got) == 3
    for k, (cmd, state, times) in enumerate(got):
        want = expect[k]
        assert len(cmd) == 40
        for (s, a), c, q in zip(want, cmd, state):
            assert c == pytest.approx(a, abs=1e-6) and q == pytest.approx(s, abs=1e-6)
        dts = [b - a for a, b in zip(times, times[1:])]
        assert all(abs(d - 1e9 / FPS) < 1e6 for d in dts), "frame times keep the dataset's own spacing"
    assert src.provenance()["fps"] == FPS


def test_a_dataset_with_names_in_a_motors_dict_and_no_suffix_imports(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=10, suffix="")
    edit_info(root, lambda d: d["features"]["action"].update(names={"motors": list(JOINTS)}))
    edit_info(root, lambda d: d["features"]["observation.state"].update(names={"motors": list(JOINTS)}))
    _, _, results = do_import(root, tmp_path / "home")
    assert len(results) == 2 and all(r.gate_passed for r in results)


def test_group_dataset_puts_every_episode_in_one_session(tmp_path, root):
    _, idx, results = do_import(root, tmp_path / "home", group="dataset")
    assert len(results) == 1 and len(results[0].written.episode_ids) == 3 and results[0].gate_passed
    assert [e.index for e in idx.episodes(results[0].written.session_id)] == [0, 1, 2]
    assert len({e.session_id for e in idx.episodes()}) == 1


def test_every_episode_belongs_to_exactly_one_session_by_default(tmp_path, root):
    _, idx, results = do_import(root, tmp_path / "home")
    eps = idx.episodes()
    assert len(eps) == 3 and len({e.session_id for e in eps}) == 3
    assert {e.session_id for e in eps} == {r.written.session_id for r in results}


def test_the_index_records_the_raw_hash_of_every_session(tmp_path, root):
    _, idx, results = do_import(root, tmp_path / "home")
    for r in results:
        assert idx.session(r.written.session_id).raw_sha256 == sha256_file(r.written.path)
        assert idx.session(r.written.session_id).raw_log_key == f"sessions/{r.written.path.name}"


def test_a_rebuild_of_the_index_gives_the_same_rights(tmp_path, root):
    _, idx, results = do_import(root, tmp_path / "home")
    before = {e.id: e.rights for e in idx.episodes()}
    idx.rebuild(tmp_path / "home" / "sessions")
    assert {e.id: e.rights for e in idx.episodes()} == before


# ---------------------------------------------------------------- rights and provenance


def test_rights_are_recorded_for_every_episode_and_session(tmp_path, root):
    src, idx, results = do_import(root, tmp_path / "home", origin="hf:org/name", revision="a" * 40)
    for r in results:
        ev = [e for e in idx.events(r.written.session_id, type="source_import")]
        assert len(ev) == 1
        d = ev[0].data
        assert d["origin"] == "hf:org/name" and d["revision"] == "a" * 40 and d["license"] == "apache-2.0"
        assert d["license_source"] == "readme" and d["imported_at_ns"] > 0 and d["importer"] == "lerobot_import"
        (ep,) = idx.episodes(r.written.session_id)
        assert ep.rights.provenance == "hf:org/name@" + "a" * 40 and ep.rights.license == "apache-2.0"
        assert ep.rights.restrictions == () and ep.allowed_exports == ()  # nothing is exportable until a person says


def test_every_source_file_is_hashed_in_the_session(tmp_path, root):
    src, idx, results = do_import(root, tmp_path / "home")
    d = idx.events(results[0].written.session_id, type="source_import")[0].data
    want = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root).parts[0] in ("data", "meta", "README.md")
    }
    assert d["files"] == want and "data/chunk-000/file-000.parquet" in want


def test_a_local_dataset_is_named_by_its_path_and_a_hash_of_its_files(tmp_path, root):
    src = LeRobotImport(root)
    assert src.origin == f"path:{root.resolve()}" and src.revision.startswith("content-sha256:")
    assert LeRobotImport(root).revision == src.revision  # the same bytes, the same revision
    edit_rows(root, lambda c: c.__setitem__("timestamp", [t for t in c["timestamp"]]))
    (root / "README.md").write_text((root / "README.md").read_text() + "changed\n")
    assert LeRobotImport(root).revision != src.revision


@pytest.mark.parametrize("card", [None, "other", "unknown"])
def test_no_clear_licence_is_unknown_and_never_exportable(tmp_path, card):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=10, license=card)
    src, idx, results = do_import(root, tmp_path / "home")
    assert src.license is None and src.provenance()["license"] is None
    for e in idx.episodes():
        assert e.rights.license is None and LICENSE_UNKNOWN in e.rights.restrictions
    ep = idx.episodes()[0]
    with pytest.raises(RightsRefused, match="license_unknown"):
        admin_grant(idx, ep.id, "lerobot", tmp_path)
    assert idx.episode(ep.id).allowed_exports == ()


def test_an_export_label_written_around_the_guard_still_does_not_count(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license=None)
    _, idx, _ = do_import(root, tmp_path / "home")
    ep = idx.episodes()[0]
    rows = idx.rows("label")
    rows.append(
        {
            "workspace_id": ep.workspace_id,
            "session_id": ep.session_id,
            "episode_id": ep.id,
            "key": "allowed_export",
            "value": "lerobot_v3",
            "member_id": None,
            "time_ns": 1,
        }
    )
    idx._write("label", rows)
    assert idx.episode(ep.id).allowed_exports == () and idx.episodes()[0].allowed_exports == ()


def test_a_clear_licence_may_be_labelled_for_export_by_a_person(tmp_path, root):
    _, idx, _ = do_import(root, tmp_path / "home")
    ep = idx.episodes()[0]
    admin_grant(idx, ep.id, "lerobot", tmp_path)
    assert idx.episode(ep.id).allowed_exports == ("lerobot",)


def test_several_licences_are_no_single_clear_one(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    (root / "README.md").write_text("---\nlicense:\n- mit\n- cc-by-4.0\n---\n")
    assert LeRobotImport(root).license is None


def test_a_captured_session_keeps_the_default_rights(tmp_path):
    from data_helpers import new_writer, record_episode

    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock, steps=10)
    w.close()
    idx = Index(tmp_path / "idx")
    idx.ingest(tmp_path / "s.mcap")
    ep = idx.episodes()[0]
    assert ep.rights.provenance == "station_capture" and LICENSE_UNKNOWN not in ep.rights.restrictions
    admin_grant(idx, ep.id, "lerobot", tmp_path, license="internal")  # captured data is ours to label


# ---------------------------------------------------------------- units


def test_units_are_not_assumed_from_the_values(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, unit=None)
    with pytest.raises(ImportRefused, match="does not state its joint unit"):
        LeRobotImport(root)
    with pytest.raises(ImportRefused, match="does not state its joint unit"):
        LeRobotImport(root, source="real").provenance()


def test_a_plausibility_check_only_warns(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, unit=None)
    edit_rows(root, lambda c: c.__setitem__("action", [[100.0] * 6 for _ in c["action"]]))
    src = LeRobotImport(root, units="radians")
    assert list(src.episodes(5)) and "values reach 100.0" in src.provenance()["warnings"][0]
    assert LeRobotImport(root, units="raw").provenance()["warnings"] == []


def test_the_unit_comes_from_metadata_when_the_dataset_states_it(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, unit="degrees")
    src = LeRobotImport(root)
    assert (
        src.provenance()["units"] == "radians" and "stated in the dataset's metadata" in src.provenance()["units_basis"]
    )
    with pytest.raises(ImportRefused, match="metadata says degrees but units='radians'"):
        LeRobotImport(root, units="radians")


def test_degrees_are_converted_and_raw_is_kept_and_both_are_recorded(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, unit=None)
    edit_rows(root, lambda c: c.__setitem__("action", [[90.0] * 6 for _ in c["action"]]))
    deg = list(LeRobotImport(root, units="degrees").episodes(1))[0]
    assert deg.frames[0].action[0] == pytest.approx(math.pi / 2)
    assert LeRobotImport(root, units="degrees").provenance()["units"] == "radians"
    raw = LeRobotImport(root, units="raw")
    assert list(raw.episodes(1))[0].frames[0].action[0] == pytest.approx(90.0)
    assert raw.provenance()["units"] == "unknown"
    assert LeRobotImport(root, units="radians").provenance()["units_basis"] == "stated by the importer"


def test_an_unknown_units_word_is_refused(root):
    with pytest.raises(ValueError, match="units"):
        LeRobotImport(root, units="furlongs")


# ---------------------------------------------------------------- fail closed


def refused(root, *needles, **kw):
    with pytest.raises(ImportRefused) as e:
        src = LeRobotImport(root, **kw)
        list(src.episodes(100))
    text = str(e.value)
    assert all(n in text for n in needles), text
    return e.value


def test_nan_in_the_action_is_refused_and_names_the_episode(root):
    def nan(c):
        c["action"][45] = [float("nan")] + c["action"][45][1:]  # an episode-1 row

    edit_rows(root, nan)
    refused(root, "episode 1", "NaN or infinite")


def test_infinity_in_the_state_is_refused(root):
    def inf(c):
        c["observation.state"][3] = [float("inf")] + c["observation.state"][3][1:]

    edit_rows(root, inf)
    refused(root, "episode 0", "NaN or infinite")


def test_a_missing_value_is_refused(root):
    def hole(c):
        c["action"][5] = [None] + c["action"][5][1:]

    edit_rows(root, hole)
    refused(root, "missing values")


def test_a_missing_row_is_refused(root):
    edit_rows(root, lambda c: c["action"].__setitem__(5, None))
    refused(root, "missing rows")


@pytest.mark.parametrize("col", ["action", "observation.state", "timestamp", "episode_index"])
def test_a_missing_column_is_refused(root, col):
    edit_rows(root, lambda c: c.pop(col))
    refused(root, "missing columns", col)


def test_a_row_of_the_wrong_width_is_refused(root):
    edit_rows(root, lambda c: c["observation.state"].__setitem__(7, c["observation.state"][7][:-1]))
    refused(root, "wide, expected 6")


def test_joint_order_that_differs_between_action_and_state_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, state_names=[f"{j}.pos" for j in reversed(JOINTS)])
    refused(root, "joint order differs")


def test_a_shape_that_does_not_match_the_names_is_refused(root):
    edit_info(root, lambda d: d["features"]["action"].update(shape=[5]))
    refused(root, "shape")


def test_no_joint_names_is_refused_unless_given(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    edit_info(root, lambda d: [d["features"][k].pop("names") for k in ("action", "observation.state")])
    refused(root, "no joint names")
    src = LeRobotImport(root, joints=list(JOINTS))
    assert len(list(src.episodes(1))) == 1


def test_given_joints_must_agree_with_the_datasets_names(root):
    refused(root, "differ from the dataset's", joints=list(reversed(JOINTS)))


def test_timestamps_that_do_not_increase_are_refused(root):
    def back(c):
        c["timestamp"][10] = c["timestamp"][9]  # a repeat inside episode 0

    edit_rows(root, back)
    refused(root, "episode 0", "timestamps do not increase", "frame 10")


def test_timestamps_that_run_backwards_are_refused(root):
    def rev(c):
        c["timestamp"][50:60] = list(reversed(c["timestamp"][50:60]))

    edit_rows(root, rev)
    refused(root, "episode 1", "do not increase")


def test_a_non_finite_timestamp_is_refused(root):
    edit_rows(root, lambda c: c["timestamp"].__setitem__(2, float("nan")))
    refused(root, "non-finite timestamp")


def test_an_episode_of_one_frame_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=1)
    refused(root, "at least two")


def test_an_episode_in_two_files_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=10, layout="v2")
    import shutil

    shutil.copy(root / "data/chunk-000/episode_000000.parquet", root / "data/chunk-000/episode_000009.parquet")
    refused(root, "also in")


def test_rows_of_one_episode_that_are_not_one_run_are_refused(root):
    def mix(c):
        c["episode_index"][5], c["episode_index"][45] = 1, 0

    edit_rows(root, mix)
    refused(root, "not in one run")


@pytest.mark.parametrize("version", ["v1.6", "v9.0", None])
def test_an_unknown_format_is_refused(root, version):
    edit_info(root, lambda d: d.__setitem__("codebase_version", version))
    refused(root, "unsupported format")


@pytest.mark.parametrize("fps", [0, -30, "30", None, float("inf")])
def test_a_bad_fps_is_refused(root, fps):
    edit_info(root, lambda d: d.__setitem__("fps", fps))
    with pytest.raises((ImportRefused, ValueError)):
        LeRobotImport(root)


def test_a_folder_that_is_not_a_dataset_is_refused(tmp_path):
    (tmp_path / "x").mkdir()
    with pytest.raises(ImportRefused, match="not a LeRobot dataset"):
        LeRobotImport(tmp_path / "x")


def test_a_corrupt_data_file_is_refused(root):
    (root / "data/chunk-000/file-000.parquet").write_bytes(b"not parquet")
    refused(root, "cannot be read as parquet")


def test_every_problem_is_listed_not_just_the_first(root):
    def two(c):
        c["action"][3] = [float("nan")] + c["action"][3][1:]
        c["timestamp"][50] = c["timestamp"][49]

    edit_rows(root, two)
    e = refused(root, "episode 0", "episode 1")
    assert len(e.reasons) == 2


def test_skip_bad_imports_the_good_episodes_and_records_the_refused_ones(tmp_path, root):
    edit_rows(root, lambda c: c["action"].__setitem__(45, [float("nan")] * 6))
    src, idx, results = do_import(root, tmp_path / "home", skip_bad=True)
    assert len(results) == 2
    assert list(src.provenance()["refused_episodes"]) == ["1"]
    assert "NaN" in src.provenance()["refused_episodes"]["1"]
    d = idx.events(results[0].written.session_id, type="source_import")[0].data
    assert "1" in d["refused_episodes"], "the refusal travels with the session"
    assert {e.rights.provenance for e in idx.episodes()} == {src.provenance()["provenance"]}


def test_a_refused_import_writes_nothing(tmp_path, root):
    edit_rows(root, lambda c: c["action"].__setitem__(3, [float("nan")] * 6))
    with pytest.raises(ImportRefused):
        do_import(root, tmp_path / "home")
    assert not (tmp_path / "home" / "sessions").exists() or not list((tmp_path / "home" / "sessions").glob("*"))


def test_a_limit_takes_the_first_episodes(root):
    eps = list(LeRobotImport(root).episodes(2))
    assert [e.rights["source_episode"] for e in eps] == ["0", "1"]
    assert list(LeRobotImport(root).episodes(0)) == []


# ---------------------------------------------------------------- the gate says what is in the data


def test_a_clean_dataset_passes_the_gate(tmp_path, root):
    _, idx, results = do_import(root, tmp_path / "home")
    assert all(r.gate_passed and r.failed_checks == () for r in results)
    assert not any("invalid" in e.validity_flags for e in idx.episodes())


def test_a_frozen_arm_fails_the_gate_and_the_episode_is_flagged_invalid(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=60)

    def freeze(c):  # episode 1: the state stops reporting for 40 frames while the action keeps moving
        for i in range(70, 110):
            c["observation.state"][i] = list(c["observation.state"][70])

    edit_rows(root, freeze)
    _, idx, results = do_import(root, tmp_path / "home")
    by = dict(enumerate(results))  # sessions come out in episode order
    assert by[0].gate_passed and not by[1].gate_passed
    assert "repeated_frames" in by[1].failed_checks
    assert "invalid" in idx.episode(by[1].written.episode_ids[0]).validity_flags
    assert "invalid" not in idx.episode(by[0].written.episode_ids[0]).validity_flags


def test_a_hole_in_the_timestamps_fails_the_stream_rate_check(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=60)

    def hole(c):  # a one second dropout in the middle: the times still rise, so it is imported as it is
        c["timestamp"][30:] = [t + 1.0 for t in c["timestamp"][30:]]

    edit_rows(root, hole)
    _, idx, (r,) = do_import(root, tmp_path / "home")
    assert not r.gate_passed and "stream_rate" in r.failed_checks
    assert "invalid" in idx.episode(r.written.episode_ids[0]).validity_flags


def test_data_slower_than_its_declared_rate_fails_the_stream_rate_check(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=60)

    def say_100(d):  # the file says 100 Hz, the rows are 30 Hz (no feature states its own fps: that is refused, E1)
        d["fps"] = 100
        for k in ("action", "observation.state"):
            d["features"][k].pop("fps")

    edit_info(root, say_100)
    _, _, (r,) = do_import(root, tmp_path / "home")
    assert not r.gate_passed and "stream_rate" in r.failed_checks


def test_the_gate_reads_the_written_file_like_any_captured_session(tmp_path, root):
    from rplat.data.gate import gate_session

    _, _, results = do_import(root, tmp_path / "home")
    again = gate_session(results[0].written.path)
    assert again.passed and again.session_id == results[0].written.session_id


def test_imported_sessions_go_through_the_dataset_checks_like_captured_ones(tmp_path):
    """No bypass: a failed episode is dropped by the integrity step and refused when added by hand."""
    from dataset_helpers import World
    from rplat.data.revision import RevisionRefused, add_episodes
    from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions

    good = write_dataset(tmp_path / "good", episodes=2, frames=60)
    bad = write_dataset(tmp_path / "bad", episodes=1, frames=60)
    edit_rows(bad, lambda c: c.__setitem__("observation.state", [list(c["observation.state"][5])] * len(c["action"])))
    w = World(tmp_path / "world")
    ids = {}
    for name, root in (("good", good), ("bad", bad)):
        src = LeRobotImport(root)
        t = Target(
            w.ws or "ws_000000000000000b",
            "sta_00000000000000aa",
            "snap_00000000000000aa",
            "ab" * 32,
            tmp_path / "world" / "raw",
        )
        w.ws = t.workspace_id
        for r in index_and_gate_all(write_sessions(src.episodes(9), t, src.provenance(), nominal_hz=src.fps), w.index):
            assert r.gate_passed == (name == "good")  # the bad one really fails the gate
            ids.setdefault(name, []).append((r.written.session_id, r.written.episode_ids[0], r.written.path))
            w.ds.paths[r.written.session_id] = r.written.path
    w.ds.refresh()
    sessions = [s for v in ids.values() for s, _, _ in v]
    done = w.revise([{"step": "integrity"}, {"step": "curate"}], sessions=sessions)
    kept = set(done.revision.episode_ids)
    assert {e for _, e, _ in ids["good"]} <= kept and not ({e for _, e, _ in ids["bad"]} & kept)
    with pytest.raises(RevisionRefused):
        add_episodes(w.ds, done.revision, [ids["bad"][0][1]], split="train", role="train")
