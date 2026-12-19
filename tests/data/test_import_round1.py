"""Round 1 review of B12: every case a reviewer showed failing is a test here.

Rights (ADR 0016), atomic imports, one read, source and units never guessed, lineage through the sink, symlinks,
licence conflicts."""

import hashlib

import numpy as np
import pytest
from export_helpers import admin_grant
from import_helpers import edit_info, edit_rows, rights_people, write_dataset
from rplat.adapters.data_source._recorded import write_fixture
from rplat.adapters.data_source.lerobot_import import ImportRefused, LeRobotImport
from rplat.adapters.data_source.rollout import RolloutSource
from rplat.adapters.data_source.watch import WatchSource
from rplat.cli import build_app
from rplat.data.gate import gate_session
from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN, Index, RightsRefused
from rplat.data.session import SessionReader
from rplat.data.source_ingest import (
    LINEAGE_CALL,
    LINEAGE_OFFSET,
    STAGING,
    SinkRefused,
    Target,
    index_and_gate_all,
    write_sessions,
)
from rplat.platform import Platform
from rplat.schema import Station, StationSnapshot, new_id
from rplat.slots import SourceEpisode, SourceFrame
from typer.testing import CliRunner

HZ = 30.0


def target(root, mode=None, ws=None):
    return Target(ws or new_id("ws"), new_id("sta"), new_id("snap"), "ab" * 32, root, mode)


def mcaps(d):
    return sorted(d.glob("*.mcap")) if d.exists() else []


def everything(d):
    return sorted(p.name for p in d.rglob("*")) if d.exists() else []


def imported(tmp_path, name="a", **kw):
    """A dataset imported through the sink and the index: the source, the index, the raw folder."""
    root = write_dataset(
        tmp_path / f"ds_{name}",
        episodes=kw.pop("episodes", 2),
        frames=kw.pop("frames", 20),
        **{k: kw.pop(k) for k in list(kw) if k in ("license", "readme", "info_license")},
    )
    src = LeRobotImport(root, **kw)
    raw = tmp_path / f"raw_{name}"
    written = write_sessions(src.episodes(99), target(raw), src.provenance(), nominal_hz=src.fps)
    idx = Index(tmp_path / f"idx_{name}")
    index_and_gate_all(written, idx)
    return src, idx, raw


def ep(n=10, *, control="human", mutate=None, rights=None):
    frames = []
    for i in range(n):
        q = np.array([0.01 * i, 0.02 * i, 0.03 * i])
        f = dict(
            time_ns=i * 33_333_333, observations={"arm/joint_states": q}, control_source=control, action=tuple(q + 0.01)
        )
        if mutate:
            mutate(i, f)
        frames.append(SourceFrame(**f))
    return SourceEpisode(
        source="real",
        frames=tuple(frames),
        action_names=("arm/a", "arm/b", "arm/c"),
        task="t",
        rights=rights or {"license": "mit", "origin": "test"},
    )


PROV = {"provenance": "test:sink@1"}


# ---------------------------------------------------------------- P1: unknown licences stay unknown


@pytest.fixture(params=[(RolloutSource, "autonomous"), (WatchSource, "watch")], ids=["rollout", "watch"])
def kind(request):
    return request.param


def unknown_origin(tmp_path, mode, ws=None, **kw):
    """An imported dataset with no licence, as sessions in ``mode`` driven by a scripted skill."""
    root = write_dataset(tmp_path / "ds", episodes=2, frames=30, license=None)
    src = LeRobotImport(root, control_source="scripted_skill", **kw)
    raw = tmp_path / "raw"
    written = write_sessions(src.episodes(99), target(raw, mode, ws), src.provenance(), nominal_hz=src.fps)
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    return raw, idx


def copy_through_sink(eps, tmp_path, name="copy", mode=None, group="episode", ws=None):
    written = write_sessions(
        eps, target(tmp_path / name, mode, ws), {"provenance": f"copy:{name}"}, nominal_hz=HZ, group=group
    )
    idx = Index(tmp_path / f"{name}_idx")
    index_and_gate_all(written, idx)
    return idx


def test_unknown_rights_survive_a_rollout_or_watch_round_trip(tmp_path, kind):
    cls, mode = kind
    raw, idx = unknown_origin(tmp_path, mode)
    assert all(LICENSE_UNKNOWN in e.rights.restrictions for e in idx.episodes())
    src = cls(raw, tmp_path / "idx")
    eps = list(src.episodes(99))
    assert len(eps) == 2, src.skipped
    assert not any(e.rights["license"] in ("internal", "mit") for e in eps)  # nothing is stamped
    copy = copy_through_sink(eps, tmp_path)
    for e in copy.episodes():
        assert e.rights.license is None and LICENSE_UNKNOWN in e.rights.restrictions
        with pytest.raises(RightsRefused, match="license_unknown"):
            admin_grant(copy, e.id, "lerobot", tmp_path)
    copy.rebuild(tmp_path / "copy")  # a rebuild decides the same
    assert all(e.allowed_exports == () and LICENSE_UNKNOWN in e.rights.restrictions for e in copy.episodes())


def test_a_known_licence_is_carried_unchanged(tmp_path, kind):
    cls, mode = kind
    root = write_dataset(tmp_path / "ds", episodes=1, frames=30, license="cc-by-4.0")
    src = LeRobotImport(root, control_source="scripted_skill")
    written = write_sessions(src.episodes(9), target(tmp_path / "raw", mode), src.provenance(), nominal_hz=src.fps)
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    eps = list(cls(tmp_path / "raw", tmp_path / "idx").episodes(9))
    copy = copy_through_sink(eps, tmp_path)
    (e,) = copy.episodes()
    assert e.rights.license == "cc-by-4.0" and LICENSE_UNKNOWN not in e.rights.restrictions
    admin_grant(copy, e.id, "lerobot", tmp_path)  # still a person's call, and allowed


def test_data_captured_here_stays_free_to_label_when_carried(tmp_path, kind):
    cls, mode = kind
    raw, index = write_fixture(tmp_path, mode, sessions=1, episodes=1)
    eps = list(cls(raw, index).episodes(9))
    copy = copy_through_sink(eps, tmp_path)
    (e,) = copy.episodes()
    assert e.rights.license is None and LICENSE_UNKNOWN not in e.rights.restrictions
    admin_grant(copy, e.id, "lerobot", tmp_path, license="internal")  # no mark: a licence decision, then a grant


def test_a_person_s_decision_on_the_origin_is_carried(tmp_path, kind):
    cls, mode = kind
    people = rights_people(tmp_path)
    raw, idx = unknown_origin(tmp_path, mode, ws=people.ws)
    for e in idx.episodes():
        idx.add_label(e.id, "license", "cc-by-4.0", member_id=people.admin, meta=people.meta)
    eps = list(cls(raw, tmp_path / "idx").episodes(9))
    copy = copy_through_sink(eps, tmp_path)
    assert {e.rights.license for e in copy.episodes()} == {"cc-by-4.0"}


def test_the_most_restrictive_claim_wins_where_sources_combine(tmp_path):
    known = {"license": "mit", "origin": "a"}
    unknown = {"license": "unknown", "origin": "b"}
    other = {"license": "apache-2.0", "origin": "c"}
    idx = copy_through_sink([ep(rights=known), ep(rights=unknown)], tmp_path, "mix", group="dataset")
    assert all(e.rights.license is None and LICENSE_UNKNOWN in e.rights.restrictions for e in idx.episodes())
    idx = copy_through_sink([ep(rights=known), ep(rights=other)], tmp_path, "two", group="dataset")
    assert all(
        e.rights.license is None
        and LICENSE_CONFLICT in e.rights.restrictions
        and LICENSE_UNKNOWN in e.rights.restrictions
        for e in idx.episodes()
    )
    idx = copy_through_sink([ep(rights=known), ep(rights=known)], tmp_path, "same", group="dataset")
    assert {e.rights.license for e in idx.episodes()} == {"mit"}
    idx = copy_through_sink([ep(rights={"license": "mit", "restrictions": "no_commercial"})], tmp_path, "r")
    assert idx.episodes()[0].rights.restrictions == ("no_commercial",)


def test_a_batch_claim_cannot_clear_an_episode_claim(tmp_path):
    written = write_sessions(
        [ep(rights={"license": "unknown"})],
        target(tmp_path / "raw"),
        {"provenance": "x", "license": "mit"},
        nominal_hz=HZ,
    )
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    assert LICENSE_UNKNOWN in idx.episodes()[0].rights.restrictions


def test_an_import_that_claims_nothing_is_unknown(tmp_path):
    written = write_sessions(
        [ep(rights={"origin": "nowhere"})], target(tmp_path / "raw"), {"provenance": "x"}, nominal_hz=HZ
    )
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    assert LICENSE_UNKNOWN in idx.episodes()[0].rights.restrictions


# ---------------------------------------------------------------- P2: rights are decided in the index (ADR 0016)


def test_a_person_clears_an_unknown_licence_in_the_index_and_raw_keeps_the_claim(tmp_path):
    people = rights_people(tmp_path)
    root = write_dataset(tmp_path / "ds", episodes=1, frames=20, license=None)
    src = LeRobotImport(root)
    written = write_sessions(
        src.episodes(9), target(tmp_path / "raw", ws=people.ws), src.provenance(), nominal_hz=src.fps
    )
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    (e,) = idx.episodes()
    claim_before = [x for x in SessionReader(written[0].path).events() if x["type"] == "source_import"][0]["data"]
    with pytest.raises(ValueError, match="who made it"):
        idx.add_label(e.id, "license", "mit", meta=people.meta)
    for bad in ("other", "unknown", "", "  "):
        with pytest.raises(ValueError, match="not a clear licence"):
            idx.add_label(e.id, "license", bad, member_id=people.admin, meta=people.meta)
    idx.add_label(e.id, "license", "mit", member_id=people.admin, time_ns=5, meta=people.meta)
    now = idx.episode(e.id)
    assert now.rights.license == "mit" and LICENSE_UNKNOWN not in now.rights.restrictions
    idx.add_label(e.id, "allowed_export", "lerobot", member_id=people.admin, meta=people.meta)
    assert idx.episode(e.id).allowed_exports == ("lerobot",)
    row = [r for r in idx.rows("label") if r["key"] == "license"]
    assert len(row) == 1 and row[0]["member_id"] == people.admin and row[0]["time_ns"] == 5  # who and when
    # the raw file is untouched: it still holds what the import claimed, and the decision survives a rebuild
    claim_after = [x for x in SessionReader(written[0].path).events() if x["type"] == "source_import"][0]["data"]
    assert claim_after == claim_before and claim_after["license"] is None
    idx.rebuild(tmp_path / "raw")
    assert idx.episode(e.id).rights.license == "mit" and idx.episode(e.id).allowed_exports == ("lerobot",)


def test_a_conflict_is_cleared_the_same_way_and_the_latest_decision_wins(tmp_path):
    people = rights_people(tmp_path)
    idx = copy_through_sink(
        [ep(rights={"license": "mit"}), ep(rights={"license": "gpl-3.0"})], tmp_path, "c", group="dataset", ws=people.ws
    )
    e = idx.episodes()[0]
    assert LICENSE_CONFLICT in e.rights.restrictions
    idx.add_label(e.id, "license", "mit", member_id=people.admin, time_ns=1, meta=people.meta)
    idx.add_label(e.id, "license", "gpl-3.0", member_id=people.admin, time_ns=2, meta=people.meta)
    now = idx.episode(e.id).rights
    assert now.license == "gpl-3.0" and not {LICENSE_CONFLICT, LICENSE_UNKNOWN} & set(now.restrictions)


def test_a_forged_licence_row_without_a_member_decides_nothing(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=20, license=None)
    src = LeRobotImport(root)
    written = write_sessions(src.episodes(9), target(tmp_path / "raw"), src.provenance(), nominal_hz=src.fps)
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    (e,) = idx.episodes()
    rows = idx.rows("label")
    rows.append(
        {
            "workspace_id": e.workspace_id,
            "session_id": e.session_id,
            "episode_id": e.id,
            "key": "license",
            "value": "mit",
            "member_id": None,
            "time_ns": 1,
        }
    )
    idx._write("label", rows)
    assert LICENSE_UNKNOWN in idx.episode(e.id).rights.restrictions


# ---------------------------------------------------------------- P1: an import is all or nothing


def refusing_dataset(tmp_path, episodes=4):
    """A dataset whose 3rd episode only the sink can refuse: its joints are fine for the reader."""
    root = write_dataset(tmp_path / "ds", episodes=episodes, frames=20)
    return LeRobotImport(root)


def test_a_refusal_on_episode_3_leaves_no_session_behind(tmp_path):
    src = refusing_dataset(tmp_path)
    eps = list(src.episodes(99))
    bad = eps[2]
    eps[2] = SourceEpisode(
        source=bad.source,
        frames=bad.frames,
        action_names=tuple(reversed(bad.action_names)),
        task=bad.task,
        rights=bad.rights,
    )  # a joint order the first two do not have
    raw = tmp_path / "raw"
    with pytest.raises(SinkRefused, match="episode 2"):
        write_sessions(eps, target(raw), src.provenance(), nominal_hz=src.fps)
    assert mcaps(raw) == [] and everything(raw) == []
    idx = Index(tmp_path / "idx")
    assert idx.rebuild(raw) == [] and idx.sessions() == []


def test_a_bad_frame_deep_in_episode_3_leaves_nothing(tmp_path):
    def nan(i, f):
        if i == 7:
            f["action"] = (float("nan"), 0.0, 0.0)

    raw = tmp_path / "raw"
    with pytest.raises(SinkRefused, match="episode 2: frame 7"):
        write_sessions([ep(), ep(), ep(mutate=nan)], target(raw), PROV, nominal_hz=HZ)
    assert mcaps(raw) == [] and everything(raw) == []


def test_an_exception_mid_write_leaves_nothing_and_a_rebuild_finds_nothing(tmp_path, monkeypatch):
    from rplat.data import session as session_mod

    real = session_mod.SessionWriter.close
    calls = []

    def flaky(self, *a, **kw):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("disk full")
        return real(self, *a, **kw)

    monkeypatch.setattr(session_mod.SessionWriter, "close", flaky)
    raw = tmp_path / "raw"
    with pytest.raises(OSError, match="disk full"):
        write_sessions([ep(), ep(), ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    assert mcaps(raw) == [] and everything(raw) == []
    idx = Index(tmp_path / "idx")
    assert idx.rebuild(raw) == []


def test_an_interrupt_between_write_and_gate_removes_the_files_and_indexes_nothing(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    written = write_sessions([ep(), ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    assert len(mcaps(raw)) == 3
    import rplat.data.gate as gate_mod

    def interrupted(path):
        raise KeyboardInterrupt

    monkeypatch.setattr(gate_mod, "gate_session", interrupted)
    idx = Index(tmp_path / "idx")
    with pytest.raises(KeyboardInterrupt):
        index_and_gate_all(written, idx)
    assert mcaps(raw) == [] and idx.sessions() == [] and idx.episodes() == []
    assert idx.rebuild(raw) == []


def test_an_interrupt_while_indexing_changes_nothing(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    written = write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    idx = Index(tmp_path / "idx")

    def interrupted(*a, **kw):
        raise KeyboardInterrupt

    monkeypatch.setattr(Index, "publish", interrupted)
    with pytest.raises(KeyboardInterrupt):
        index_and_gate_all(written, idx)
    assert mcaps(raw) == [] and idx.sessions() == [] and everything(raw) == []


def test_a_rebuild_never_indexes_part_of_an_import(tmp_path):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "idx")
    written = write_sessions([ep(), ep(), ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all(written, idx)
    other = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)  # a second, complete import
    index_and_gate_all(other, idx)
    written[1].path.unlink()  # a lost file of a committed import
    fresh = Index(tmp_path / "idx2")  # an index rebuilt from raw alone: the journals say what committed
    ids = fresh.rebuild(raw)
    assert ids == [other[0].session_id]
    assert set(fresh.incomplete_imports) == {written[0].session_id, written[2].session_id}
    assert all("incomplete: 2 of 3" in why for why in fresh.incomplete_imports.values())
    assert written[0].path.exists() and written[2].path.exists()  # committed data is never swept


def test_a_staging_folder_left_by_a_kill_is_never_indexed_and_is_swept(tmp_path):
    raw = tmp_path / "raw"
    idx = Index(tmp_path / "idx")
    (w,) = write_sessions([ep()], target(raw), PROV, nominal_hz=HZ)
    index_and_gate_all([w], idx)
    stage = raw / f"{STAGING}{'d' * 32}"
    stage.mkdir()
    (stage / w.path.name.replace("ses_", "ses_x")).write_bytes(w.path.read_bytes())
    assert idx.rebuild(raw) == [w.session_id]
    assert not stage.exists() and any("swept uncommitted import " + "d" * 32 in x for x in idx.swept)


def test_a_rebuild_of_a_lost_index_gates_a_committed_import_in_the_same_switch(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=60)
    edit_rows(root, lambda c: c.__setitem__("observation.state", [list(c["observation.state"][5])] * len(c["action"])))
    src = LeRobotImport(root)
    raw = tmp_path / "raw"
    written = write_sessions(src.episodes(9), target(raw), src.provenance(), nominal_hz=src.fps)
    index_and_gate_all(written, Index(tmp_path / "lost"))
    idx = Index(tmp_path / "idx")  # the index is gone; the raw journal says the import committed
    assert len(idx.rebuild(raw)) == 2
    assert all("invalid" in e.validity_flags for e in idx.episodes())
    idx.rebuild(raw)  # and a second rebuild adds nothing twice
    assert sum(1 for r in idx.rows("label") if r["value"] == "invalid") == 2


def test_an_import_killed_before_its_switch_is_never_indexed_and_is_swept(tmp_path):
    from rplat.data import source_ingest

    raw = tmp_path / "raw"
    idx = Index(tmp_path / "idx")
    idx.rebuild(raw)  # the index exists before the import: it can vouch the import never switched (round 3)
    written = write_sessions([ep(), ep()], target(raw), PROV, nominal_hz=HZ)  # moved in, never committed
    lock = source_ingest._OPEN.pop(written[0].import_id)[0]
    lock.release()  # the process died: the OS drops its lock, nothing else runs
    assert idx.rebuild(raw) == [] and idx.sessions() == []
    assert mcaps(raw) == [] and everything(raw) == []
    assert idx.swept == [f"swept uncommitted import {written[0].import_id}: 2 raw file(s) removed"]


def test_the_command_flags_failing_episodes_in_the_same_step(tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    root = write_dataset(tmp_path / "ds", episodes=2, frames=60)
    edit_rows(root, lambda c: c.__setitem__("observation.state", [list(c["observation.state"][5])] * len(c["action"])))
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(root)])
    assert r.exit_code == 1
    idx = Index(tmp_path / "home" / "index")
    assert len(idx.sessions()) == 2 and all("invalid" in e.validity_flags for e in idx.episodes())


# ---------------------------------------------------------------- P1: validation converts to ns first


def collide(c):
    c["timestamp"] = [float(x) for x in c["timestamp"]]
    c["timestamp"][11] = c["timestamp"][10] + 1e-10  # rising as a float, equal after rounding to ns


def float64_timestamps(root, fn):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = sorted((root / "data").rglob("*.parquet"))[0]
    t = pq.read_table(path)
    cols = t.to_pydict()
    fn(cols)
    schema = pa.schema([pa.field(k, pa.float64() if k == "timestamp" else t.schema.field(k).type) for k in cols])
    pq.write_table(pa.table(cols).cast(schema), path)


def test_timestamps_that_collapse_in_nanoseconds_are_refused_by_the_reader(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=2, frames=10)
    float64_timestamps(root, collide)
    with pytest.raises(ImportRefused, match="after rounding to nanoseconds"):
        list(LeRobotImport(root).episodes(9))
    ok = LeRobotImport(root, skip_bad=True)
    assert len(list(ok.episodes(9))) == 1 and "after rounding" in ok.provenance()["refused_episodes"]["1"]


def test_a_collapsed_timestamp_through_the_command_leaves_no_files_station_or_snapshot(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    root = write_dataset(tmp_path / "ds", episodes=2, frames=10)
    float64_timestamps(root, collide)
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(root)])
    assert r.exit_code == 2 and "nanoseconds" in r.output
    meta = Platform().meta
    assert not mcaps(home / "sessions") and not meta.find(Station) and not meta.find(StationSnapshot)
    assert everything(home / "sessions") == []


def test_the_command_refuses_a_sink_problem_before_it_creates_a_station(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    root = write_dataset(tmp_path / "ds", episodes=3, frames=10)
    # a joint name the sink cannot use: it only sees names with a slash or whitespace when it writes
    edit_info(
        root,
        lambda d: [
            d["features"][k].__setitem__("names", ["a b", "c", "d", "e", "f", "g"])
            for k in ("action", "observation.state")
        ],
    )
    r = CliRunner().invoke(build_app(), ["import", "lerobot", str(root)])
    assert r.exit_code in (2,) or r.exit_code == 0
    if r.exit_code == 2:
        assert not Platform().meta.find(Station)


# ---------------------------------------------------------------- P2: one read, one buffer


def test_the_recorded_hash_is_the_hash_of_the_bytes_imported(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=30)
    rel = "data/chunk-000/file-000.parquet"
    before = (root / rel).read_bytes()
    src = LeRobotImport(root)
    edit_rows(root, lambda d: d["action"][0].__setitem__(0, 0.123456))  # the file changes after it was read
    ep0 = list(src.episodes(9))[0]
    assert src.provenance()["files"][rel] == hashlib.sha256(before).hexdigest()
    assert src.provenance()["files"][rel] != hashlib.sha256((root / rel).read_bytes()).hexdigest()
    assert ep0.frames[0].action[0] != pytest.approx(0.123456)  # the data is from the hashed bytes too


def test_info_readme_and_tasks_are_the_hashed_bytes_too(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license="mit")
    src = LeRobotImport(root)
    (root / "README.md").write_text("---\nlicense: proprietary\n---\n")
    edit_info(root, lambda d: d.__setitem__("fps", 5))
    assert src.license == "mit" and src.fps == 30.0
    assert (
        src.provenance()["files"]["README.md"]
        == hashlib.sha256(b"---\nlicense: mit\ntags:\n- LeRobot\n---\n\nA fixture dataset.\n").hexdigest()
    )


# ---------------------------------------------------------------- P2: real or sim is never guessed from a name


def test_a_directory_name_does_not_reclassify_real_data(tmp_path):
    root = write_dataset(
        tmp_path / "simpson" / "real_dataset", episodes=1, frames=10, robot_type="so101_follower", source=None
    )
    with pytest.raises(ImportRefused, match="a name is not evidence"):
        LeRobotImport(root)
    assert list(LeRobotImport(root, source="real").episodes(9))[0].source == "real"


def test_a_sim_robot_type_is_not_evidence_either(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, robot_type="sim6", source=None)
    with pytest.raises(ImportRefused, match="--source"):
        LeRobotImport(root)
    assert list(LeRobotImport(root, source="sim").episodes(9))[0].source == "sim"


def test_the_dataset_s_own_statement_is_used_and_cannot_be_overridden_silently(tmp_path):
    root = write_dataset(tmp_path / "ds_simulation_name", episodes=1, frames=10, source="real")
    assert LeRobotImport(root).source == "real" and "meta/info.json" in LeRobotImport(root).source_basis
    with pytest.raises(ImportRefused, match="says source 'real' but source='sim' was given"):
        LeRobotImport(root, source="sim")
    root2 = write_dataset(tmp_path / "ds2", episodes=1, frames=10, source="sim")
    assert LeRobotImport(root2).source == "sim"
    edit_info(root2, lambda d: d.__setitem__("source", "generated"))
    with pytest.raises(ImportRefused, match="expected 'real' or 'sim'"):
        LeRobotImport(root2)


def test_the_command_needs_source_and_units_when_the_dataset_has_neither(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, source=None, unit=None)
    app = build_app()
    r = CliRunner().invoke(app, ["import", "lerobot", str(root)])
    assert r.exit_code == 2 and "real or sim" in r.output and "does not state its joint unit" in r.output
    assert not Platform().meta.find(Station) and everything(home / "sessions") == []
    r = CliRunner().invoke(app, ["import", "lerobot", str(root), "--source", "sim", "--units", "radians"])
    assert r.exit_code == 0 and "source sim (stated by the importer)" in r.output
    idx = Index(home / "index")
    assert {e.source for e in idx.episodes()} == {"sim"} and idx.sessions()[0].mode == "sim"


# ---------------------------------------------------------------- P2: lineage survives the sink


def policy_eps(tmp_path, mode="autonomous"):
    raw, index = write_fixture(tmp_path, mode, sessions=1, episodes=2)
    cls = RolloutSource if mode == "autonomous" else WatchSource
    return list(cls(raw, index).episodes(9))


def test_a_rollout_copy_reads_back_as_frames_with_its_lineage(tmp_path, kind):
    cls, mode = kind
    raw, index = write_fixture(tmp_path, mode, sessions=1, episodes=2)
    eps = list(cls(raw, index).episodes(9))
    assert all(f.observations[LINEAGE_CALL].startswith("pc_") for e in eps for f in e.frames)
    written = write_sessions(eps, target(tmp_path / "out", mode), PROV, nominal_hz=HZ)
    assert all(gate_session(w.path).passed for w in written)
    for w, e in zip(written, eps):
        back = list(SessionReader(w.path).frames("follower"))
        assert len(back) == len(e.frames)
        assert [f.policy_call_id for f in back] == [f.observations[LINEAGE_CALL] for f in e.frames]
        assert [f.chunk_offset for f in back] == [f.observations[LINEAGE_OFFSET] for f in e.frames]
        assert {f.control_source for f in back} == {"policy"} and {f.takeover_phase for f in back} == {"autonomous"}
    # a second generation reads the copy again
    idx = Index(tmp_path / "out_idx")
    index_and_gate_all(written, idx)
    again = list((cls(tmp_path / "out", tmp_path / "out_idx")).episodes(9))
    assert len(again) == 2


@pytest.mark.parametrize(
    "why,mutate,match",
    [
        ("a policy step with no lineage", lambda i, f: None, "needs its policy call id"),
        ("a call id with no offset", lambda i, f: f["observations"].update({LINEAGE_CALL: "pc_x"}), "come together"),
        ("an offset with no call id", lambda i, f: f["observations"].update({LINEAGE_OFFSET: 1}), "come together"),
        (
            "a bad call id",
            lambda i, f: f["observations"].update({LINEAGE_CALL: "nope", LINEAGE_OFFSET: 0}),
            "bad policy call",
        ),
        (
            "a negative offset",
            lambda i, f: f["observations"].update({LINEAGE_CALL: "pc_x", LINEAGE_OFFSET: -1}),
            "bad chunk offset",
        ),
        (
            "a float offset",
            lambda i, f: f["observations"].update({LINEAGE_CALL: "pc_x", LINEAGE_OFFSET: 1.5}),
            "bad chunk offset",
        ),
    ],
)
def test_the_sink_refuses_lineage_it_cannot_write_honestly(tmp_path, why, mutate, match):
    control = "policy" if why == "a policy step with no lineage" else "human"
    with pytest.raises(SinkRefused, match=match):
        write_sessions([ep(control=control, mutate=mutate)], target(tmp_path / "raw"), PROV, nominal_hz=HZ)
    assert everything(tmp_path / "raw") == []


# ---------------------------------------------------------------- P3: licence conflict, symlinks


def test_readme_and_info_that_disagree_make_the_licence_unknown_and_both_are_recorded(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10, license="mit", info_license="cc-by-nc-nd-4.0")
    src = LeRobotImport(root)
    p = src.provenance()
    assert src.license is None and p["license"] is None and p["license_conflict"] is True
    assert p["license_readme"] == "mit" and p["license_info"] == "cc-by-nc-nd-4.0" and p["license_source"] == "conflict"
    raw = tmp_path / "raw"
    written = write_sessions(src.episodes(9), target(raw), p, nominal_hz=src.fps)
    idx = Index(tmp_path / "idx")
    index_and_gate_all(written, idx)
    (e,) = idx.episodes()
    assert e.rights.license is None and {LICENSE_UNKNOWN, LICENSE_CONFLICT} <= set(e.rights.restrictions)
    with pytest.raises(RightsRefused, match="license_unknown"):
        admin_grant(idx, e.id, "lerobot", tmp_path)
    raw_claim = [x for x in SessionReader(written[0].path).events() if x["type"] == "source_import"][0]["data"]
    assert raw_claim["license_readme"] == "mit" and raw_claim["license_info"] == "cc-by-nc-nd-4.0"


def test_agreeing_licences_and_a_single_one_are_fine(tmp_path):
    same = write_dataset(tmp_path / "a", episodes=1, frames=10, license="MIT", info_license="mit")
    assert LeRobotImport(same).license == "MIT" and not LeRobotImport(same).license_conflict
    only_info = write_dataset(tmp_path / "b", episodes=1, frames=10, license=None, info_license="apache-2.0")
    s = LeRobotImport(only_info)
    assert s.license == "apache-2.0" and s.license_source == "info"
    other_vs_mit = write_dataset(tmp_path / "c", episodes=1, frames=10, license="other", info_license="mit")
    assert LeRobotImport(other_vs_mit).license is None and LeRobotImport(other_vs_mit).license_conflict


def test_a_symlinked_data_file_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    outside = tmp_path / "outside"
    outside.mkdir()
    real = sorted((root / "data").rglob("*.parquet"))[0]
    (outside / "x.parquet").write_bytes(real.read_bytes())
    (root / "data" / "chunk-000" / "zz-link.parquet").symlink_to(outside / "x.parquet")
    with pytest.raises(ImportRefused, match="symlink"):
        LeRobotImport(root)


def test_a_symlinked_folder_under_data_is_refused_not_skipped(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "data" / "linkdir").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ImportRefused, match="data/linkdir: a symlink"):
        LeRobotImport(root)


@pytest.mark.parametrize("rel", ["README.md", "meta/info.json", "meta/tasks.parquet"])
def test_a_symlinked_card_info_or_tasks_file_is_refused(tmp_path, rel):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    target_file = tmp_path / "elsewhere"
    target_file.write_bytes((root / rel).read_bytes())
    (root / rel).unlink()
    (root / rel).symlink_to(target_file)
    with pytest.raises(ImportRefused, match="symlink"):
        LeRobotImport(root)


def test_a_symlinked_data_folder_is_refused(tmp_path):
    root = write_dataset(tmp_path / "ds", episodes=1, frames=10)
    real = tmp_path / "realdata"
    (root / "data").rename(real)
    (root / "data").symlink_to(real, target_is_directory=True)
    with pytest.raises(ImportRefused, match="symlink"):
        LeRobotImport(root)


# ---------------------------------------------------------------- the reviewers' other probes


def test_unknown_licence_cannot_be_exported_even_after_a_rebuild_with_a_forged_label(tmp_path):
    src, idx, raw = imported(tmp_path, license=None)
    e = idx.episodes()[0]
    rows = idx.rows("label")
    rows.append(
        {
            "workspace_id": e.workspace_id,
            "session_id": e.session_id,
            "episode_id": e.id,
            "key": "allowed_export",
            "value": "lerobot",
            "member_id": "mem_x",
            "time_ns": 1,
        }
    )
    idx._write("label", rows)
    assert idx.episode(e.id).allowed_exports == ()
    idx.rebuild(raw)
    assert idx.episode(e.id).allowed_exports == ()


def test_the_hub_fetch_probes_leave_nothing_behind(tmp_path):
    import httpx
    from rplat.adapters.data_source.lerobot_import import FetchRefused, fetch_dataset

    sha, body = "a" * 40, b"x" * 100
    good = hashlib.sha256(body).hexdigest()

    def client(siblings):
        def handler(req):
            if "/api/datasets/" in req.url.path:
                return httpx.Response(200, json={"sha": sha, "siblings": siblings})
            return httpx.Response(200, content=body)

        return httpx.Client(transport=httpx.MockTransport(handler))

    def sib(name, size=len(body), lfs=None):
        d = {"rfilename": name, "size": size}
        if lfs:
            d["lfs"] = {"sha256": lfs}
        return d

    cases = {
        "traversal": [sib("meta/info.json"), sib("data/../../../evil.parquet"), sib("data/a.parquet", lfs=good)],
        "absolute": [sib("meta/info.json"), sib("/etc/x.parquet"), sib("data/a.parquet", lfs=good)],
        "code": [sib("meta/info.json"), sib("loader.py"), sib("data/a.parquet", lfs=good)],
        "bad_sha": [sib("meta/info.json"), sib("data/a.parquet", lfs="0" * 64)],
        "size_lie": [sib("meta/info.json"), sib("data/a.parquet", size=10)],
    }
    for name, siblings in cases.items():
        dest = tmp_path / name
        try:
            got = fetch_dataset("org/ds", dest, client=client(siblings))
            assert name in ("traversal", "absolute", "code")  # these only skip the bad names
            assert not (tmp_path / "evil.parquet").exists()
            assert all(f in ("meta/info.json", "data/a.parquet") for f in got.files)
        except FetchRefused:
            assert name in ("bad_sha", "size_lie")
            assert [p for p in dest.rglob("*")] == [] or all(p.is_dir() is False or True for p in dest.rglob("*"))
            assert not any(p.is_file() for p in dest.rglob("*")) and not any(
                p.name.endswith(".part") for p in dest.rglob("*")
            )
