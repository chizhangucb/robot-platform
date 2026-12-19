"""Round 2 review of B12: every finding is a test here, each failing on the round 1 head (e4ff868).

1. The index commit is one switch, with the invalid labels in it; rebuild too.
2. A README licence list naming more than one licence is a conflict.
3. Every stream's unit is explicit and supported; nothing unrecognised is dropped.
4. and 5. An import stopped at any point leaves nothing a rebuild indexes, and the next import sweeps it.
6. A refused hub import removes its download.
7. The command says who may clear an unknown licence, and provenance says where the unclear value came from.
8. A licence decision needs a real member, with a role that may decide rights, checked through A13.

The crash at every instruction is in ``test_import_crash_points.py``."""

import json
import os
import threading
from pathlib import Path

import numpy as np
import pytest
from export_helpers import admin_grant
from import_helpers import edit_info, edit_rows, rights_people, write_dataset
from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport
from rplat.cli import build_app
from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN, Index, RightsRefused, claimed_rights
from rplat.data.session import SessionReader, sha256_file
from rplat.data.source_ingest import Target, index_and_gate_all, write_sessions
from rplat.schema import new_id
from rplat.slots import SourceEpisode, SourceFrame
from typer.testing import CliRunner

HZ = 30.0
PROV = {"provenance": "test:round2@1"}


def target(root, ws=None):
    return Target(ws or new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, root)


def ep(n=40, *, frozen=False):
    frames = []
    for i in range(n):
        q = np.zeros(3) if frozen else np.array([0.01 * i, 0.02 * i, 0.03 * i])
        a = np.array([0.5 * i] * 3) if frozen else q + 0.01
        frames.append(
            SourceFrame(
                time_ns=i * 33_333_333, observations={"arm/joint_states": q}, control_source="human", action=tuple(a)
            )
        )
    return SourceEpisode(
        source="real",
        frames=tuple(frames),
        action_names=("arm/a", "arm/b", "arm/c"),
        task="t",
        rights={"license": "mit", "origin": "test"},
    )


def mcaps(d):
    return sorted(p.name for p in d.glob("*.mcap")) if d.exists() else []


def check_index(idx, raw):
    """Every published session's raw file is there with its bytes, and every episode of a session the gate fails
    is flagged invalid in the same read."""
    from rplat.data.gate import gate_session

    for s in idx.sessions():
        p = raw / Path(s.raw_log_key).name
        assert p.exists() and sha256_file(p) == s.raw_sha256, f"{s.id} is published but its raw file is gone"
    for e in idx.episodes():
        if gate_session(raw / Path(idx.session(e.session_id).raw_log_key).name).failed_for(e.id):
            assert "invalid" in e.validity_flags, f"{e.id} is visible without its invalid label"


# ---------------------------------------------------------------- 1: one commit point


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5])
def test_a_failed_rename_during_the_index_commit_leaves_the_index_and_the_raw_folder_consistent(tmp_path, fail_at):
    """Round 1 renamed table files one at a time: a failure on the second left session rows whose raw files the
    cleanup then deleted (``index session rows: 2``, ``all indexed raw files missing: True``)."""
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    real, calls = os.replace, []

    def flaky(src, dst):
        if str(dst).startswith(str(tmp_path / "index")):
            calls.append(dst)
            if len(calls) == fail_at:
                raise OSError("disk I/O error")
        return real(src, dst)

    os.replace = flaky
    try:
        index_and_gate_all(written, idx)
    except OSError:
        pass
    finally:
        os.replace = real
    published = {s.id for s in idx.sessions()}
    assert published in (set(), {w.session_id for w in written})
    assert len(idx.episodes()) == (2 if published else 0)
    check_index(idx, raw)


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5, 6])
def test_episodes_are_never_visible_without_their_invalid_labels(tmp_path, fail_at):
    """Round 1 renamed the label table last: a failure there left the failing episode unflagged
    (``validity_flags: [()]``)."""
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep(frozen=True)], target(raw), PROV, nominal_hz=HZ)
    real, calls = os.replace, []

    def flaky(src, dst):
        if str(dst).startswith(str(tmp_path / "index")):
            calls.append(dst)
            if len(calls) == fail_at:
                raise OSError("disk I/O error")
        return real(src, dst)

    os.replace = flaky
    try:
        index_and_gate_all(written, idx)
    except OSError:
        pass
    finally:
        os.replace = real
    check_index(idx, raw)


@pytest.mark.parametrize("fail_at", [1, 2, 3, 4, 5, 6])
def test_a_rebuild_publishes_episodes_and_their_invalid_labels_together(tmp_path, fail_at):
    raw = tmp_path / "raw"
    written = write_sessions([ep(frozen=True)], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, Index(tmp_path / "lost"))  # committed; then its index is lost
    idx = Index(tmp_path / "index")
    real, calls = os.replace, []

    def flaky(src, dst):
        if str(dst).startswith(str(tmp_path / "index")):
            calls.append(dst)
            if len(calls) == fail_at:
                raise OSError("disk I/O error")
        return real(src, dst)

    os.replace = flaky
    try:
        idx.rebuild(raw)
    except OSError:
        pass
    finally:
        os.replace = real
    check_index(idx, raw)
    assert len(idx.episodes()) in (0, 1)


def test_a_reader_sees_one_generation_while_a_writer_switches(tmp_path):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep(frozen=True), ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, idx)
    stop, seen = threading.Event(), []

    def read():
        r = Index(tmp_path / "index")
        while not stop.is_set():
            eps = r.episodes()
            seen.append(sorted(("invalid" in e.validity_flags, len(e.labels)) for e in eps))

    t = threading.Thread(target=read)
    t.start()
    try:
        for k in range(30):
            idx.add_label(written[1].episode_ids[0], "label", f"l{k}")
    finally:
        stop.set()
        t.join()
    assert seen and all(s[0][0] is False and s[1][0] is True for s in seen)


def test_two_imports_at_once_both_commit_and_leave_no_staging_folder(tmp_path):
    raw = tmp_path / "raw"
    sync = threading.Barrier(2)
    out = []

    def run():
        written = write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
        sync.wait()
        index_and_gate_all(written, Index(tmp_path / "index"))
        out.append(written)

    threads = [threading.Thread(target=run) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    idx = Index(tmp_path / "index")
    assert len(out) == 2 and len(idx.sessions()) == 4 and len(mcaps(raw)) == 4
    assert len(idx.rebuild(raw)) == 4 and not list(raw.glob(".staging-*")) and idx.swept == []


def test_the_sweep_never_removes_a_file_a_published_row_references(tmp_path):
    """A switch that landed with its journal still pending (killed in between) is committed: kept, rolled forward."""
    from rplat.data.import_journal import COMMITTED, PENDING, Journal, read_journal, sweep, write_journal

    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, idx)
    iid = written[0].import_id
    write_journal(raw, Journal(iid, PENDING, {written[0].session_id: written[0].path.name}))
    with idx._locked():
        done = sweep(raw, idx)
    assert written[0].path.exists() and done.removed == [] and done.rolled_forward == [iid]
    assert read_journal(raw, iid).state == COMMITTED


# ---------------------------------------------------------------- 4 and 5: interrupted imports


def test_an_interrupt_right_after_a_move_leaves_no_orphan(tmp_path):
    """Round 1: an interrupt between ``os.replace`` and ``moved.append`` left that raw file forever."""
    raw = tmp_path / "raw"
    real = os.replace

    def moved_then_interrupted(src, dst):
        real(src, dst)
        if Path(dst).parent == raw and Path(dst).suffix == ".mcap":
            raise KeyboardInterrupt

    os.replace = moved_then_interrupted
    try:
        with pytest.raises(KeyboardInterrupt):
            write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    finally:
        os.replace = real
    assert mcaps(raw) == [] and Index(tmp_path / "index").rebuild(raw) == []


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def run(*args):
    r = CliRunner().invoke(build_app(), [str(a) for a in args])
    return r.exit_code, r.output


def test_ctrl_c_after_the_move_imports_nothing_and_a_rerun_is_not_refused(tmp_path, home, monkeypatch):
    """Round 1: Ctrl-C right after the move left 50 files that a rebuild indexed, and a re-run was refused as
    already imported. Now the import is committed only by its index switch."""
    import rplat.data.gate as gate_mod

    root = write_dataset(tmp_path / "ds", episodes=3, frames=40)
    real = gate_mod.gate_session

    def interrupted(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(gate_mod, "gate_session", interrupted)
    code, out = run("import", "lerobot", root)
    assert code == 130 and "nothing was imported" in out
    raw = home / "sessions"
    assert mcaps(raw) == [] and Index(home / "index").rebuild(raw) == []
    monkeypatch.setattr(gate_mod, "gate_session", real)
    code, out = run("import", "lerobot", root)
    assert code == 0 and "imported 3 episodes" in out


def test_files_a_killed_import_left_are_swept_by_the_next_import_with_a_named_line(tmp_path, home):
    from rplat.data import source_ingest

    root = write_dataset(tmp_path / "ds", episodes=3, frames=40)
    src = LeRobotImport(root)
    raw = home / "sessions"
    Index(home / "index").rebuild(raw)  # the index exists before the killed import, so it can vouch (round 3)
    dead = write_sessions(src.episodes(9), target(raw), src.provenance(), nominal_hz=src.fps)  # moved, never committed
    source_ingest._OPEN.pop(dead[0].import_id)[0].release()  # the process is killed: the OS drops its lock
    assert len(mcaps(raw)) == 3
    code, out = run("import", "lerobot", root)
    assert code == 0, out
    assert f"swept uncommitted import {dead[0].import_id}: 3 raw file(s) removed" in out
    idx = Index(home / "index")
    assert len(mcaps(raw)) == 3 and not {w.path.name for w in dead} & set(mcaps(raw))
    assert sorted(idx.rebuild(raw)) == sorted(s.id for s in idx.sessions()) and len(idx.sessions()) == 3


def test_an_import_in_flight_is_neither_indexed_nor_swept_by_a_rebuild(tmp_path):
    from rplat.data import source_ingest

    raw = tmp_path / "raw"
    written = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)  # still running: its lock is held
    idx = Index(tmp_path / "index")
    assert idx.rebuild(raw) == [] and written[0].path.exists() and idx.swept == []
    assert "not committed" in idx.incomplete_imports[written[0].session_id]
    index_and_gate_all(written, idx)  # it finishes after the rebuild, and is in
    assert [s.id for s in idx.sessions()] == [written[0].session_id] and not source_ingest._OPEN


# ---------------------------------------------------------------- 2: several licences


def test_a_readme_listing_two_licences_is_a_conflict_and_never_exportable(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=20, license="mit", info_license="mit")
    (root / "README.md").write_text("---\nlicense:\n- mit\n- cc-by-nc-nd-4.0\n---\n")
    src = LeRobotImport(root)
    assert src.license is None and src.license_conflict and src.license_source == "conflict"
    p = src.provenance()
    assert p["license_readme"] == ["mit", "cc-by-nc-nd-4.0"] and p["license_stated"] == ["mit", "cc-by-nc-nd-4.0"]
    raw = tmp_path / "raw"
    written = write_sessions(src.episodes(9), target(raw), p, nominal_hz=src.fps)
    idx = Index(tmp_path / "index")
    index_and_gate_all(written, idx)
    (e,) = idx.episodes()
    assert e.rights.license is None and {LICENSE_UNKNOWN, LICENSE_CONFLICT} <= set(e.rights.restrictions)
    with pytest.raises(RightsRefused, match="license_unknown"):
        admin_grant(idx, e.id, "lerobot", tmp_path)
    (ev,) = [x for x in SessionReader(written[0].path).events() if x["type"] == "source_import"]
    assert ev["data"]["license_readme"] == ["mit", "cc-by-nc-nd-4.0"]  # every value is in raw


@pytest.mark.parametrize(
    "card,clear",
    [
        ("license: [mit, MIT]", "mit"),
        ("license: [apache-2.0]", "apache-2.0"),
        ("license: 5", None),
        ("license: [mit, 5]", None),
        ("license: {a: b}", None),
    ],
)
def test_one_licence_named_twice_is_one_and_a_value_that_is_not_a_name_is_unknown(tmp_path, card, clear):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license=None)
    (root / "README.md").write_text(f"---\n{card}\n---\n")
    assert LeRobotImport(root).license == clear


@pytest.mark.parametrize(
    "readme", [b"---\nlicense: [mit\n---\n", b"---\nlicense: mit\n", b"\xff\xfe---\n", b"---\n- a list\n---\n"]
)
def test_a_readme_front_matter_that_cannot_be_read_is_unknown_not_unstated(tmp_path, readme):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license=None, info_license="mit")
    (root / "README.md").write_bytes(readme)
    src = LeRobotImport(root)
    assert src.license is None and src.license_source.startswith("unreadable")


# ---------------------------------------------------------------- 3: units


def test_an_unsupported_unit_on_one_stream_is_refused_with_the_stream_and_value_named(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    edit_info(root, lambda d: d["features"]["observation.state"].__setitem__("unit", "percent"))
    with pytest.raises(ImportRefused, match="observation.state unit 'percent' is not a supported unit"):
        LeRobotImport(root)


@pytest.mark.parametrize(
    "where,value", [("info", "furlongs"), ("info", ["rad"] * 6), ("action", None), ("action", 3.14), ("state", "")]
)
def test_every_unrecognised_unit_is_refused_never_dropped(tmp_path, where, value):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)

    def edit(d):
        if where == "info":
            d["units"] = value
        else:
            d["features"]["action" if where == "action" else "observation.state"]["unit"] = value

    edit_info(root, edit)
    with pytest.raises(ImportRefused, match="is not a supported unit"):
        LeRobotImport(root, units="radians")


def test_a_stream_with_no_unit_is_refused_when_the_caller_names_none(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    edit_info(root, lambda d: d["features"]["observation.state"].pop("unit"))
    with pytest.raises(ImportRefused, match="does not state its joint unit for observation.state"):
        LeRobotImport(root)
    assert LeRobotImport(root, units="radians").units == "radians"  # the caller states it for every stream


@pytest.mark.parametrize(
    "data",
    [
        {"license": "mit", "restrictions": ["no_commercial", 5]},
        {"license": "mit", "restrictions": {"no": "commercial"}},
        {"license": "mit", "episodes": ["junk"]},
        {"license": "mit", "episodes": "junk"},
        {"license": "mit", "episodes": [{"rights": {"license": "mit", "restrictions": [None]}}]},
    ],
)
def test_a_rights_claim_with_a_part_that_cannot_be_read_is_unknown(data):
    r = claimed_rights(data)
    assert r.license is None and LICENSE_UNKNOWN in r.restrictions


# ---------------------------------------------------------------- 6: refused downloads


def fake_hub(monkeypatch, make):
    from rplat.adapters.data_source.lerobot_import import Fetched

    def fetch(repo, dest, *, revision="main", max_bytes=0, client=None):
        root = make(dest / f"{repo.replace('/', '__')}@{'c' * 40}")
        return Fetched(root, repo, "c" * 40, 100, ("meta/info.json",), ())

    monkeypatch.setattr("rplat.adapters.data_source.lerobot_import.fetch_dataset", fetch)


def test_a_refused_hub_import_removes_its_download(home, monkeypatch):
    def make(where):
        return write_dataset(where, episodes=1, frames=10, unit=None)  # no unit and none given: refused

    fake_hub(monkeypatch, make)
    code, out = run("import", "lerobot", "org/name")
    assert code == 2 and "joint unit" in out
    assert not (home / "imports").exists() or list((home / "imports").iterdir()) == []


def test_a_hub_import_keeps_no_unreused_cache(home, monkeypatch):
    fake_hub(monkeypatch, lambda where: write_dataset(where, episodes=1, frames=10))
    code, out = run("import", "lerobot", "org/name")
    assert code == 0, out
    assert list((home / "imports").iterdir()) == []


# ---------------------------------------------------------------- 7: what the command says


def test_an_unclear_readme_licence_says_where_it_came_from(tmp_path, home):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license="other")
    src = LeRobotImport(root)
    assert src.license is None and src.license_source == "readme" and src.license_stated == "other"
    code, out = run("import", "lerobot", root)
    assert code == 0 and "licence unknown (from readme)" in out
    assert "no export is allowed until a workspace admin labels the licence" in out and "ever" not in out


# ---------------------------------------------------------------- 8: a real member decides


@pytest.fixture
def unknown_episode(tmp_path):
    people = rights_people(tmp_path)
    root = write_dataset(tmp_path / "ds", episodes=1, frames=20, license=None)
    src = LeRobotImport(root)
    written = write_sessions(src.episodes(9), target(tmp_path / "raw", people.ws), src.provenance(), nominal_hz=src.fps)
    idx = Index(tmp_path / "index")
    index_and_gate_all(written, idx)
    return people, idx, idx.episodes()[0].id


@pytest.mark.parametrize(
    "who,why",
    [
        ("made_up", "is not a member"),
        ("engineer", "deciding rights needs admin"),
        ("agent", "a person decides rights"),
        ("removed", "is not a member"),
    ],
)
def test_a_licence_label_from_anyone_but_a_workspace_admin_is_refused(unknown_episode, who, why):
    people, idx, e = unknown_episode
    member = new_id("mem") if who == "made_up" else getattr(people, who)
    with pytest.raises(ValueError, match=why):
        idx.add_label(e, "license", "mit", member_id=member, meta=people.meta)
    assert LICENSE_UNKNOWN in idx.episode(e).rights.restrictions
    assert not [r for r in idx.rows("label") if r["key"] == "license"]


def test_a_licence_label_with_no_store_or_no_workspace_record_is_refused(unknown_episode, tmp_path):
    people, idx, e = unknown_episode
    with pytest.raises(ValueError, match="no workspace member store"):
        idx.add_label(e, "license", "mit", member_id=people.admin)
    other = rights_people(tmp_path / "elsewhere", "dora@example.com")  # a real admin, of another workspace
    with pytest.raises(ValueError, match="is not the own store of home"):  # another home's store (R2 round 1)
        idx.add_label(e, "license", "mit", member_id=other.admin, meta=other.meta)
    with pytest.raises(ValueError, match="is not a member"):
        idx.add_label(e, "license", "mit", member_id=other.admin, meta=people.meta)  # the right store
    from rplat.platform import Platform

    with pytest.raises(ValueError, match="is not the own store of home"):
        idx.add_label(e, "license", "mit", member_id=people.admin, meta=Platform.ephemeral(tmp_path / "empty").meta)


def test_a_workspace_admin_decides_and_the_row_says_who(unknown_episode):
    people, idx, e = unknown_episode
    idx.add_label(e, "license", "mit", member_id=people.admin, meta=people.meta)
    assert idx.episode(e).rights.license == "mit"
    (row,) = [r for r in idx.rows("label") if r["key"] == "license"]
    assert row["member_id"] == people.admin
    assert json.loads(json.dumps(row))  # plain data


def test_the_gate_still_flags_through_the_command_in_the_same_step(tmp_path, home):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=60)
    edit_rows(root, lambda c: c.__setitem__("observation.state", [list(c["observation.state"][5])] * len(c["action"])))
    code, _ = run("import", "lerobot", root)
    idx = Index(home / "index")
    assert code == 1 and all("invalid" in e.validity_flags for e in idx.episodes())
    check_index(idx, home / "sessions")


# ---------------------------------------------------------------- self-check: races and old indexes


def test_two_imports_of_one_revision_that_both_pass_the_early_check_commit_once(tmp_path, home, monkeypatch):
    """The 'already imported' check runs again under the index lock right before the switch: an import that raced
    another past the early checks (both saw nothing) is refused there and leaves nothing."""
    import rplat.cli.import_ as cmd

    root = write_dataset(tmp_path / "ds", episodes=2, frames=40)
    assert run("import", "lerobot", root)[0] == 0  # the other import, which won
    real, calls = cmd._already, []

    def stale_early(idx, origin, revision):  # the early checks ran before the other import committed
        calls.append(1)
        return [] if len(calls) <= 1 else real(idx, origin, revision)

    monkeypatch.setattr(cmd, "_already", stale_early)
    code, out = run("import", "lerobot", root)
    assert code == 2 and "nothing was imported" in out and "already imported" in out and len(calls) == 2
    idx = Index(home / "index")
    assert len(idx.sessions()) == 2 and len(mcaps(home / "sessions")) == 2
    assert len(idx.rebuild(home / "sessions")) == 2


def test_an_index_written_before_generations_reads_and_upgrades_on_its_first_write(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from rplat.data.index import _SCHEMAS, MANIFEST

    raw = tmp_path / "raw"
    idx = Index(tmp_path / "new")
    written = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, idx)
    old = tmp_path / "old"
    old.mkdir()
    for t, path in ((t, idx.table_path(t)) for t in ("session", "episode", "stream", "event")):
        pq.write_table(pa.Table.from_pylist(pq.read_table(path).to_pylist(), schema=_SCHEMAS[t]), old / f"{t}.parquet")
    legacy = Index(old)
    assert [s.id for s in legacy.sessions()] == [written[0].session_id] and not (old / MANIFEST).exists()
    legacy.add_label(written[0].episode_ids[0], "label", "kept")
    assert (old / MANIFEST).exists() and legacy.episode(written[0].episode_ids[0]).labels == ("kept",)
    assert (old / "session.parquet").exists()  # unchanged tables keep their old files, named by the manifest


def test_one_index_object_shared_by_two_threads_still_serialises_writers(tmp_path):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, idx)
    e = written[0].episode_ids[0]
    threads = [
        threading.Thread(target=lambda k=k: [idx.add_label(e, "label", f"t{k}-{i}") for i in range(15)])
        for k in range(4)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(idx.episode(e).labels) == 60  # no write lost to another's switch


# ---------------------------------------------------------------- Grok pass (cursor-agent --force): each a probe first


def test_an_episode_index_in_two_files_imports_neither_copy(tmp_path):
    """Which copy is the real episode is ambiguous, so with skip_bad neither is imported, and it is listed refused."""
    from rplat.adapters.data_source._lerobot_fixture import write_dataset as write_raw

    root = write_raw(tmp_path / "ds", episodes=2, frames=8, layout="v2")
    first = sorted((root / "data").rglob("*.parquet"))[0]
    first.with_name("episode_copy.parquet").write_bytes(first.read_bytes())
    src = LeRobotImport(root, skip_bad=True)
    got = [e.rights["source_episode"] for e in src.episodes(10)]
    assert 0 in src.refused() and "0" not in got and got == ["1"]
    with pytest.raises(ImportRefused, match="episode 0"):
        list(LeRobotImport(root).episodes(10))


def test_a_station_capture_claim_with_an_unreadable_restriction_is_unknown(tmp_path):
    claim = {"basis": "station_capture", "license": "station_capture", "restrictions": [1]}
    assert LICENSE_UNKNOWN in claimed_rights({"provenance": "p", "episodes": [{"rights": claim}]}).restrictions
    assert (
        LICENSE_UNKNOWN
        not in claimed_rights({"provenance": "p", "episodes": [{"rights": {**claim, "restrictions": ""}}]}).restrictions
    )
    e = ep()
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    index_and_gate_all(
        write_sessions(
            [SourceEpisode(source=e.source, frames=e.frames, action_names=e.action_names, task="t", rights=claim)],
            target(raw),
            PROV,
            nominal_hz=HZ,
        ),
        idx,
    )
    (row,) = idx.episodes()
    assert LICENSE_UNKNOWN in row.rights.restrictions
    with pytest.raises(RightsRefused, match="license_unknown"):
        admin_grant(idx, row.id, "lerobot", tmp_path)


def test_a_failure_after_the_switch_is_reported_as_committed_not_as_nothing(tmp_path, home, monkeypatch):
    """The journal is a roll-forward hint: failing to mark it committed does not undo the commit, and the command
    must not say nothing was imported when the index has the sessions."""
    import rplat.data.source_ingest as sink

    real = sink.write_journal

    def full(raw, journal):
        if journal.state == "committed":
            raise OSError("disk full")
        return real(raw, journal)

    monkeypatch.setattr(sink, "write_journal", full)
    root = write_dataset(tmp_path / "ds", episodes=2, frames=40)
    code, out = run("import", "lerobot", root)
    idx = Index(home / "index")
    assert len(idx.sessions()) == 2 and "nothing was imported" not in out
    assert code == 0 and "imported 2 episodes" in out and "disk full" in out
    monkeypatch.setattr(sink, "write_journal", real)
    from rplat.data.import_journal import COMMITTED, import_ids_in, read_journal

    raw = home / "sessions"
    assert sorted(s.id for s in idx.sessions()) == sorted(Index(home / "index").rebuild(raw))
    assert [read_journal(raw, i).state for i in import_ids_in(raw)] == [COMMITTED]  # rolled forward


def test_a_failure_inside_the_index_write_after_its_switch_is_committed(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    written = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)

    import rplat.data.index as index_mod

    def broken(path):
        raise OSError("cleanup failed")

    monkeypatch.setattr(index_mod, "fsync_dir", broken)  # the step right after the manifest rename
    report: list[str] = []
    (done,) = index_and_gate_all(written, idx, report=report)
    assert [s.id for s in idx.sessions()] == [written[0].session_id] and done.gate_passed
    assert any("committed" in line and "cleanup failed" in line for line in report)


def test_a_table_file_the_index_cannot_remove_after_its_switch_does_not_fail_the_write(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "index")
    index_and_gate_all(write_sessions([ep()], target(raw), PROV, nominal_hz=HZ), idx)
    (e,) = idx.episodes()
    idx.add_label(e.id, "label", "first")  # so the next write replaces a table file that exists
    real = Path.unlink

    def stuck(self, missing_ok=False):
        if self.suffix == ".parquet":
            raise PermissionError("busy")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", stuck)
    idx.add_label(e.id, "label", "kept")  # the switch landed: the leftover old file is removed by a later write
    monkeypatch.setattr(Path, "unlink", real)
    assert idx.episode(e.id).labels == ("first", "kept")
    idx.add_label(e.id, "label", "again")
    names = {p.name for p in (tmp_path / "index").glob("*.parquet")}
    assert names == set(json.loads((tmp_path / "index" / "manifest.json").read_text())["tables"].values())


def test_the_command_says_committed_when_anything_fails_after_the_switch(tmp_path, home, monkeypatch):
    import rplat.data.source_ingest as sink

    real = sink.import_sessions

    def then_fail(*a, **k):
        real(*a, **k)
        raise RuntimeError("after the switch")

    monkeypatch.setattr(sink, "import_sessions", then_fail)
    code, out = run("import", "lerobot", write_dataset(tmp_path / "ds", episodes=2, frames=40))
    assert code == 1 and "nothing was imported" not in out
    assert "failed after the import was committed: 2 sessions are in the index" in out and "after the switch" in out
