"""A07 round 1 review, the data side: labels and the index in one locked step (finding 4), the teleop import honours
the commit's ``last_sequence`` and maps joints by name (5, 2), and a session writer that fails while it is made or
sealed tells the truth about the file (7, 9). Each test failed before its fix.

The races are made deterministic by a hook at the exact point the review found: the other writer is started there and
given time to finish. Before the fix it finished inside the gap; with the lock it waits and lands after.
"""
import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from data_helpers import JOINTS, STEP, Clock, jpeg, new_meta, new_writer, record_episode

from rplat.adapters.data_source.teleop import TeleopDataSource
from rplat.data.index import Built, Index, LabelRefused
from rplat.data.session import SessionReader, SessionWriter
from rplat.schema import Event, new_id
from rplat.station.collect import attach_label

GIVE = 0.5  # seconds the other writer gets to finish inside the gap


def one_session(folder: Path, *, finish: bool = True) -> tuple[Path, str, SessionWriter, Clock]:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{new_id('ses')}.mcap"
    w, clock = new_writer(path)
    ep, _ = record_episode(w, clock, finish=finish)
    if finish:
        w.close()
    return path, ep, w, clock


def committed_at_write(idx: Index, ep: str) -> dict:
    """What the index says about ``ep`` right now, read from its tables."""
    row = next(r for r in idx.rows("episode") if r["episode_id"] == ep)
    ses = next(r for r in idx.rows("session") if r["session_id"] == row["session_id"])
    ev = [r for r in idx.rows("event") if r["session_id"] == row["session_id"]]
    return {"sealed": ses["sealed"], "failed": any(r["type"] == "record_failed" for r in ev),
            "committed": "incomplete" not in row["validity_flags"] and any(
                r["type"] == "episode_commit" and r["episode_id"] == ep for r in ev)}


def gap_hook(monkeypatch, other):
    """Run ``other`` in a thread when ``add_label`` reads the episode row, the last read before its write, and give
    it ``GIVE`` seconds. Returns the thread holder (joined by the caller)."""
    real = Index.rows
    box = {"t": None}

    def rows(self, table):
        out = real(self, table)
        if table == "episode" and box["t"] is None and sys._getframe(1).f_code.co_name == "add_label":
            box["t"] = threading.Thread(target=other)
            box["t"].start()
            box["t"].join(GIVE)
        return out

    monkeypatch.setattr(Index, "rows", rows)
    return box


def spy_label_writes(monkeypatch, idx, ep):
    """Record what the index says about ``ep`` at the moment each label row is written."""
    seen = []
    real = Index._write

    def write(self, table, rows):
        if table == "label":
            seen.append(committed_at_write(Index(self.root), ep))
        return real(self, table, rows)

    monkeypatch.setattr(Index, "_write", write)
    return seen


# ---------------------------------------------------------------- finding 4: one locked check and write


@pytest.mark.parametrize("bad_kind", ["unsealed", "uncommitted", "failed"])
def test_a_label_is_checked_and_written_in_one_locked_step(tmp_path, monkeypatch, bad_kind):
    path, ep, _, clock = one_session(tmp_path / "raw")
    idx = Index(tmp_path / "index")
    good = idx.ingest(path)
    if bad_kind == "unsealed":
        bad = Built(good.session.model_copy(update={"sealed": False}), good.episodes, good.streams, good.events)
    elif bad_kind == "uncommitted":
        bad = Built(good.session, [e.model_copy(update={"validity_flags": ("incomplete",)}) for e in good.episodes],
                    good.streams, [e for e in good.events if e.type != "episode_commit"])
    else:
        failure = Event(workspace_id=good.session.workspace_id, session_id=good.session.id, type="record_failed",
                        log_time_ns=clock.t, data={"error": "disk full"})
        bad = Built(good.session, good.episodes, good.streams, [*good.events, failure])
    seen = spy_label_writes(monkeypatch, idx, ep)
    box = gap_hook(monkeypatch, lambda: Index(tmp_path / "index")._replace([bad]))
    attach_label(idx, ep, "outcome", "success")
    box["t"].join()
    assert seen == [{"sealed": True, "failed": False, "committed": True}]  # true at the write, not only at a check
    with pytest.raises(LabelRefused):  # and now that it is not, a new label is refused
        attach_label(idx, ep, "label", "again")


def test_a_stale_ingest_cannot_land_between_the_label_check_and_its_write(tmp_path, monkeypatch):
    """Codex's public race: an ingest that read the file while it was still being written installs its rows."""
    raw = tmp_path / "raw"
    path, ep, w, clock = one_session(raw, finish=False)
    stale = Index(tmp_path / "index")._prepare(path)  # read while unsealed: recovered, episode incomplete
    w.end_episode(t_ns=clock.t)
    t = clock.tick(STEP)
    w.joint_states("follower", t, [0.0] * len(JOINTS))
    w.image("cam_top", t, jpeg(0))
    w.close()
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    seen = spy_label_writes(monkeypatch, idx, ep)
    box = gap_hook(monkeypatch, lambda: Index(tmp_path / "index")._replace([stale]))
    attach_label(idx, ep, "outcome", "success")
    box["t"].join()
    assert seen == [{"sealed": True, "failed": False, "committed": True}]


def test_a_rebuild_cannot_orphan_a_label_and_moves_one_whose_episode_is_gone(tmp_path, monkeypatch):
    path, ep, _, _ = one_session(tmp_path / "raw")
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    (tmp_path / "empty").mkdir()
    rebuilder = Index(tmp_path / "index")
    box = gap_hook(monkeypatch, lambda: rebuilder.rebuild(tmp_path / "empty"))
    try:
        attach_label(idx, ep, "label", "kept")
    except LabelRefused:
        pass  # refused because the episode was already gone at the write: also never an orphan
    box["t"].join()
    episodes = {r["episode_id"] for r in idx.rows("episode")}
    assert all(r["episode_id"] in episodes for r in idx.rows("label"))  # no label points at nothing
    dropped = [(r["episode_id"], r["value"]) for r in idx.rows("label_dropped")]
    assert dropped == [(ep, "kept")] and [r["episode_id"] for r in rebuilder.dropped_labels] == [ep]
    assert "not in any raw file" in idx.rows("label_dropped")[0]["reason"]


def test_a_rebuild_keeps_labels_whose_episodes_it_rebuilt(tmp_path):
    path, ep, _, _ = one_session(tmp_path / "raw")
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    attach_label(idx, ep, "label", "kept")
    before = idx.rows("label")
    idx.rebuild(tmp_path / "raw")
    assert idx.rows("label") == before and idx.dropped_labels == [] and idx.rows("label_dropped") == []


def test_a_rebuild_never_drops_a_session_ingested_while_it_read(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    first, _, _, _ = one_session(raw)
    idx = Index(tmp_path / "index")
    idx.ingest(first)
    real = Index._prepare
    box: dict = {}

    def ingest_second():
        second, ep2, _, _ = one_session(raw)
        box["second"] = Index(tmp_path / "index").ingest(second).session.id

    def prepare(self, p, *a, **k):
        built = real(self, p, *a, **k)
        if "t" not in box:  # the rebuild's first read: another collect ingests a new session now
            box["t"] = threading.Thread(target=ingest_second)
            box["t"].start()
            box["t"].join(GIVE)
        return built

    monkeypatch.setattr(Index, "_prepare", prepare)
    idx.rebuild(raw)
    box["t"].join()
    sessions = {r["session_id"] for r in idx.rows("session")}
    assert box["second"] in sessions and len(sessions) == 2


# ---------------------------------------------------------------- finding 5: the teleop import honours last_sequence


def test_the_teleop_import_drops_a_joint_sample_that_came_after_its_commit(tmp_path):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_dataset_review_round3 import record_with_a_late_joint_sample

    from rplat.data.loader import read_tracks

    p = tmp_path / "late.mcap"
    record_with_a_late_joint_sample(p)
    assert sum(e["type"] == "late_sample_dropped" for e in SessionReader(p).events()) == 1
    (ep,) = list(TeleopDataSource(sessions=[p]).episodes(1))
    got = [next(iter(f.observations.values())).tolist() for f in ep.frames]
    track = next(iter(read_tracks(p).arms.values()))
    assert all(777.0 not in s for s in got)
    assert np.allclose(got, track.state[: len(got)])  # the same states the A03 loader trains on


# ---------------------------------------------------------------- finding 2 at import: joints by name


def test_the_teleop_import_maps_the_commanded_action_to_the_joint_names_by_name(tmp_path):
    from rplat.data.session import applied_topic, commanded_topic, control_topic, joint_topic

    clock = Clock()
    path = tmp_path / "rev.mcap"
    w = SessionWriter(path, new_meta(started_at_ns=clock.t), clock_ns=clock)
    rev = tuple(reversed(JOINTS))
    w.add_stream(joint_topic("follower"), kind="joint_states", role="follower", names=JOINTS, nominal_hz=30.0,
                 sensor=True)
    w.add_stream(commanded_topic("follower"), kind="action_commanded", role="follower", names=rev, nominal_hz=30.0)
    w.add_stream(applied_topic("follower"), kind="action_applied", role="follower", names=rev, nominal_hz=30.0)
    w.add_stream(control_topic("follower"), kind="control_step", role="follower", names=rev, nominal_hz=30.0)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    for i in range(5):
        t = clock.tick(STEP)
        w.joint_states("follower", t, [1.0, 2.0, 3.0])
        w.action_commanded("follower", t, [30.0, 20.0, 10.0])  # gripper, elbow, pan: the commanded stream's order
        w.action_applied("follower", t + 1000, [30.0, 20.0, 10.0])
        w.control_step("follower", t, i, control_source="human", takeover_phase="autonomous",
                       applied_time_ns=t + 1000)
    w.end_episode(t_ns=clock.t)
    w.joint_states("follower", clock.tick(STEP), [1.0, 2.0, 3.0])
    w.close()
    (ep,) = list(TeleopDataSource(sessions=[path]).episodes(1))
    assert ep.action_names == tuple(f"follower/{j}" for j in JOINTS)
    assert all(f.action == (10.0, 20.0, 30.0) for f in ep.frames)  # pan, elbow, gripper: by name


def test_the_simulated_take_refuses_a_reading_time_that_is_not_finite(monkeypatch):
    from rplat.adapters.teleop.sim_leader import SimLeader
    from rplat.slots import TeleopReading

    real = SimLeader.read

    def read(self):
        r = real(self)
        return TeleopReading(float("nan"), r.values, r.engaged)

    monkeypatch.setattr(SimLeader, "read", read)
    with pytest.raises(ValueError, match="not a finite"):
        list(TeleopDataSource().episodes(1))


# ---------------------------------------------------------------- findings 7 and 9: the writer tells the truth


def test_a_session_writer_that_fails_in_its_constructor_removes_its_file(tmp_path, monkeypatch):
    def fail(self, topic, **kw):
        raise RuntimeError("disk full while registering streams")

    monkeypatch.setattr(SessionWriter, "add_stream", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        new_writer(tmp_path / "s.mcap")
    assert not (tmp_path / "s.mcap").exists()


def test_a_session_writer_interrupted_in_its_constructor_removes_its_file(tmp_path, monkeypatch):
    def ctrl_c(self, *a, **kw):
        raise KeyboardInterrupt()

    monkeypatch.setattr("rplat.adapters.mcap_io.FileWriter.sync", ctrl_c)
    with pytest.raises(KeyboardInterrupt):
        SessionWriter(tmp_path / "s.mcap", new_meta(started_at_ns=1))
    assert not (tmp_path / "s.mcap").exists()


def test_a_file_writer_that_cannot_start_removes_its_file(tmp_path, monkeypatch):
    from rplat.adapters import mcap_io

    def fail(self, *a, **kw):
        raise OSError("no space left on device")

    monkeypatch.setattr(mcap_io.Writer, "start", fail)
    with pytest.raises(OSError):
        mcap_io.FileWriter(tmp_path / "f.mcap")
    assert not (tmp_path / "f.mcap").exists()


def test_a_session_writer_never_removes_a_file_that_was_already_there(tmp_path):
    from rplat.data.session import SessionError

    (tmp_path / "s.mcap").write_bytes(b"someone else's")
    with pytest.raises(SessionError, match="exists"):
        new_writer(tmp_path / "s.mcap")
    assert (tmp_path / "s.mcap").read_bytes() == b"someone else's"


def test_a_sealed_file_whose_chmod_fails_is_sealed_with_a_warning(tmp_path, monkeypatch):
    real = os.chmod

    def chmod(path, mode):
        if str(path).endswith(".mcap"):
            raise PermissionError(1, "Operation not permitted", str(path))
        return real(path, mode)

    w, clock = new_writer(tmp_path / "s.mcap")
    record_episode(w, clock)
    monkeypatch.setattr(os, "chmod", chmod)
    with pytest.warns(UserWarning, match="sealed but could not be made read-only"):
        w.close()
    assert SessionReader(tmp_path / "s.mcap").sealed and w.read_only is False


# ---------------------------------------------------------------- the builder's Grok pass


def _two_arm_session(path: Path, *, same_time: bool) -> None:
    clock = Clock()
    w = SessionWriter(path, new_meta(started_at_ns=clock.t, mode="teleop"), clock_ns=clock)
    for role in ("follower", "leader"):
        w.add_arm(role, JOINTS, 30.0)
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    t = clock.tick(STEP)
    for role, cmd in (("follower", [1.0, 2.0, 3.0]), ("leader", [7.0, 8.0, 9.0])):
        stamp = t if same_time else clock.tick(STEP)
        w.joint_states(role, stamp, cmd)
        w.action_commanded(role, stamp, cmd)
        w.action_applied(role, stamp + 1000, cmd)
        w.control_step(role, stamp, 0, control_source="human", takeover_phase="autonomous",
                       applied_time_ns=stamp + 1000)
    w.end_episode(t_ns=clock.t)
    for role in ("follower", "leader"):
        w.joint_states(role, clock.tick(STEP), [0.0] * len(JOINTS))
    w.close()


@pytest.mark.parametrize("same_time", [True, False])
def test_the_teleop_import_refuses_an_episode_with_two_arms_never_mixing_their_names(tmp_path, same_time):
    _two_arm_session(tmp_path / "two.mcap", same_time=same_time)
    with pytest.raises(ValueError, match="one arm per episode"):
        list(TeleopDataSource(sessions=[tmp_path / "two.mcap"]).episodes(5))


@pytest.mark.parametrize("bad", ["state", "command"])
def test_the_teleop_import_refuses_a_value_that_is_not_finite(tmp_path, bad):
    clock = Clock()
    path = tmp_path / "nan.mcap"
    w, clock = new_writer(path, clock, cams=())
    w.begin_episode(new_id("ep"), t_ns=clock.t, source="sim")
    t = clock.tick(STEP)
    w.joint_states("follower", t, [float("nan") if bad == "state" else 0.0, 0.0, 0.0])
    w.action_commanded("follower", t, [float("inf") if bad == "command" else 0.0, 0.0, 0.0])
    w.action_applied("follower", t + 1000, [0.0, 0.0, 0.0])
    w.control_step("follower", t, 0, control_source="human", takeover_phase="autonomous", applied_time_ns=t + 1000)
    w.end_episode(t_ns=clock.t)
    w.joint_states("follower", clock.tick(STEP), [0.0, 0.0, 0.0])
    w.close()
    with pytest.raises(ValueError, match="finite"):
        list(TeleopDataSource(sessions=[path]).episodes(1))


def test_a_rebuild_that_fails_to_publish_its_label_archive_loses_no_label(tmp_path, monkeypatch):
    path, ep, _, _ = one_session(tmp_path / "kept")
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    attach_label(idx, ep, "label", "keep-me")
    (tmp_path / "raw").mkdir()
    real = os.replace

    def replace(src, dst):
        if str(dst).endswith("label_dropped.parquet"):
            raise OSError(28, "No space left on device", str(dst))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError):
        idx.rebuild(tmp_path / "raw")  # the label's episode is not in raw: it would be archived
    monkeypatch.setattr(os, "replace", real)
    assert [r["value"] for r in idx.rows("label")] == ["keep-me"]  # nothing lost
    assert list((tmp_path / "index").glob("*.tmp")) == []  # no staged file left behind
    idx.rebuild(tmp_path / "raw")
    assert idx.rows("label") == [] and [r["value"] for r in idx.rows("label_dropped")] == ["keep-me"]
    idx.rebuild(tmp_path / "raw")
    assert [r["value"] for r in idx.rows("label_dropped")] == ["keep-me"]  # archived once


def test_a_label_both_archived_and_live_is_archived_once(tmp_path, monkeypatch):
    path, ep, _, _ = one_session(tmp_path / "kept")
    idx = Index(tmp_path / "index")
    idx.ingest(path)
    attach_label(idx, ep, "label", "keep-me")
    (tmp_path / "raw").mkdir()
    real = os.replace

    def replace(src, dst):
        if str(dst).endswith("label.parquet"):
            raise OSError(28, "No space left on device", str(dst))
        return real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError):
        idx.rebuild(tmp_path / "raw")
    monkeypatch.setattr(os, "replace", real)
    assert [r["value"] for r in idx.rows("label")] == ["keep-me"]
    idx.rebuild(tmp_path / "raw")
    assert idx.rows("label") == [] and [r["value"] for r in idx.rows("label_dropped")] == ["keep-me"]
