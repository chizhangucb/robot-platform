"""A07 round 2 review: each blocker and ride-along as a test that failed before its fix.

Catch-up indexes only a file that says positively it is whole (blocker 1); a session whose index row landed
without its meta records is completed (2); two first collects make one station and one task (3); a sealed file
that fails validation is skipped by name (ride-along); an interrupted seal is retried (ride-along); a writer that
cannot start removes its file even when the close fails (ride-along).
"""

import json
import os
import signal
import threading
from pathlib import Path

import pytest

from rplat import stop_signals
from rplat.adapters import mcap_io
from rplat.adapters.mcap_io import FileWriter
from rplat.data.index import MANIFEST, Index
from rplat.data.session import META_END, SessionMeta, SessionReader, SessionWriter
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import ActionPart, ActionSpec, Checkpoint, Episode, Session, Station, Task, new_id
from rplat.station import snapshot as snap
from rplat.station.collect import collect_sim_session
from rplat.station.discovery import SimWiring
from rplat.station.loop import (
    FILE_FAILED,
    FILE_INDEXED,
    FILE_NOT_INDEXED,
    WHOLE,
    SessionInterrupted,
    ensure_checkpoint,
    ensure_task,
    index_pending,
    index_session,
    scripted_policy,
)

WS = snap.LOCAL_WORKSPACE_ID


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def collect(p, **kw):
    args = dict(
        teleop="sim_leader", episodes=1, episode_s=0.2, workspace_id=WS, allow_fakes=True, sim_time=True, threaded=False
    )
    return collect_sim_session(p, SimWiring(control_hz=50.0), **{**args, **kw})


def small_file(folder, *, sid=None, whole=True, bad_policy=False):
    """A sealed session file with no episodes: ``whole`` writes the run's positive marker, ``bad_policy`` a
    ``policy_load`` whose hash does not match its spec (indexing it is refused)."""
    folder.mkdir(parents=True, exist_ok=True)
    sid = sid or new_id("ses")
    path = folder / f"{sid}.mcap"
    meta = SessionMeta(
        session_id=sid,
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        planner_adapter="none",
        started_at_ns=1_000,
    )
    t = [1_000]
    w = SessionWriter(path, meta, clock_ns=lambda: t[0])
    if bad_policy:
        spec = ActionSpec(
            parts=[
                ActionPart(
                    arm="follower",
                    space="joint_position",
                    reference="absolute",
                    units="rad",
                    components=("shoulder_pan",),
                )
            ]
        )
        w.event(
            "policy_load",
            {
                "checkpoint_id": new_id("ck"),
                "norm_stats_id": None,
                "inference_config": {},
                "action_spec": spec.canonical_json(),
                "action_spec_sha256": "0" * 64,
            },
            t_ns=2_000,
        )
    if whole:
        w.event(WHOLE, {"episodes": 0}, t_ns=3_000)
    t[0] = 4_000
    w.close()
    return path


# ---------------------------------------------------------------- blocker 1: positive marker


def test_catchup_never_indexes_a_failed_file_whose_failure_event_also_failed(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    event = SessionWriter.event

    def fail_action(self, *a, **kw):
        raise OSError("injected transient write error")

    def fail_marker(self, typ, *a, **kw):
        if typ == "record_failed":
            raise OSError("injected write error while recording the failure")
        return event(self, typ, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(SessionWriter, "action_commanded", fail_action)
        m.setattr(SessionWriter, "event", fail_marker)
        first = collect(p)
    # round 4 (Grok): a recording with a failed write is never sealed; it is left for recover_unsealed
    assert first.file_state == FILE_FAILED and not SessionReader(first.path).sealed
    types = {e["type"] for e in SessionReader(first.path).events()}
    assert "record_failed" not in types and WHOLE not in types  # neither word made it to the file
    report: list[str] = []
    assert index_pending(p, report) == []
    assert not Index(p.home / "index").sessions()
    assert report == [
        f"not indexed: sessions/{first.session_id}.mcap: not sealed (a run may still be writing it, or a crash left it)"
    ]


def test_catchup_skips_a_sealed_file_that_never_said_it_was_whole(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    path = small_file(p.home / "sessions", whole=False)
    report: list[str] = []
    assert index_pending(p, report) == []
    assert len(report) == 1 and path.name in report[0] and WHOLE in report[0]


def test_a_whole_collect_says_so_and_is_indexed(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    assert out.file_state == FILE_INDEXED
    assert [e["type"] for e in SessionReader(out.path).events()].count(WHOLE) == 1


# ---------------------------------------------------------------- blocker 2: index row without meta records


def _meta_complete(p, sid):
    idx = Index(p.home / "index")
    eps = [r["episode_id"] for r in idx.rows("episode") if r["session_id"] == sid]
    return (
        p.meta.try_get(Session, sid) is not None
        and len(eps) > 0
        and all(p.meta.try_get(Episode, e) is not None for e in eps)
    )


@pytest.mark.parametrize("kind", ["session", "episode"])
def test_ctrl_c_between_the_index_row_and_the_meta_puts_is_completed_by_the_next_collect(tmp_path, kind):
    p = Platform.ephemeral(tmp_path / "home")
    real = p.meta.put

    def put(record):
        if record.record_kind() == kind:
            raise KeyboardInterrupt()
        return real(record)

    p.meta.put = put
    try:
        with pytest.raises(SessionInterrupted) as got:
            collect(p, episodes=2)
    finally:
        p.meta.put = real
    first = got.value.result
    assert first.file_state == FILE_NOT_INDEXED  # set to indexed only once index_session returns
    assert first.session_id in [r["session_id"] for r in Index(p.home / "index").rows("session")]
    assert not _meta_complete(p, first.session_id)
    again = collect(p)
    assert first.session_id in again.caught_up
    assert _meta_complete(p, first.session_id)
    rows = [r["session_id"] for r in Index(p.home / "index").rows("session")]
    assert sorted(rows) == sorted([first.session_id, again.session_id])  # one row each, nothing twice
    idx_eps = {r["episode_id"] for r in Index(p.home / "index").rows("episode") if r["session_id"] == first.session_id}
    meta_eps = {e.id for e in p.meta.find(Episode, session_id=first.session_id)}
    assert idx_eps == meta_eps and len(idx_eps) == 2
    assert index_pending(p) == []  # now whole on both sides: done


def test_index_session_run_twice_changes_nothing(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    before = Index(p.home / "index").rows("session")
    index_session(p, out.path)
    assert Index(p.home / "index").rows("session") == before


# ---------------------------------------------------------------- blocker 3: two first collects


class Pause:
    """Holds the first caller whose find comes back empty for ``kind`` until a second caller's find of the same
    kind returns, or ``wait_s``. Without a lock both finds come back empty and both put; with the lock the second
    find waits for the first put."""

    def __init__(self, meta, cls, match, wait_s=1.5):
        self.real, self.cls, self.match, self.wait_s = meta.find, cls, match, wait_s
        self.in_window, self.other = threading.Event(), threading.Event()
        self.empty = 0

    def __call__(self, cls, **kw):
        out = self.real(cls, **kw)
        if cls is self.cls and self.match(kw):
            if not out:
                self.empty += 1
            if not self.in_window.is_set() and not out:
                self.in_window.set()
                self.other.wait(self.wait_s)
            elif self.in_window.is_set():
                self.other.set()
        return out


def test_two_first_collects_on_one_station_make_one_station_and_one_task(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    pause = Pause(p.meta, Station, lambda kw: kw.get("name") == "sim6")
    p.meta.find = pause
    outs, errs = [], []

    def run(wait=None):
        try:
            if wait is not None:
                assert wait.wait(30)
            outs.append(collect(p))
        except BaseException as e:  # noqa: BLE001
            errs.append(f"{type(e).__name__}: {e}")

    a = threading.Thread(target=run)
    b = threading.Thread(target=run, args=(pause.in_window,))
    with stop_signals.watching():  # round 7: an episode off the main thread arms only inside a main thread scope
        a.start()
        b.start()
        a.join(120)
        b.join(120)
    p.meta.find = pause.real
    assert errs == [] and len(outs) == 2
    stations = [s for s in p.meta.find(Station, name="sim6") if s.workspace_id == WS]
    assert len(stations) == 1
    assert {o.station_id for o in outs} == {stations[0].id}
    assert len([t for t in p.meta.find(Task, key="ball_into_tray") if t.workspace_id == WS]) == 1
    rows = Index(p.home / "index").rows("session")
    assert len(rows) == 2 and {r["station_id"] for r in rows} == {stations[0].id}


def _race(meta, make, pause):
    meta_find = meta.find
    meta.find = pause
    got, errs = [], []

    def run(wait=None):
        try:
            if wait is not None:
                assert wait.wait(30)
            got.append(make())
        except BaseException as e:  # noqa: BLE001
            errs.append(f"{type(e).__name__}: {e}")

    ts = [threading.Thread(target=run), threading.Thread(target=run, args=(pause.in_window,))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    meta.find = meta_find
    return got, errs


def test_ensure_station_under_the_index_lock_makes_one(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    idx = Index(p.home / "index")
    pause = Pause(p.meta, Station, lambda kw: kw.get("name") == "bench")
    got, errs = _race(p.meta, lambda: snap.ensure_station(p.meta, "bench", WS, idx.locked()), pause)
    assert errs == [] and len({s.id for s in got}) == 1 and pause.empty == 1
    assert len(p.meta.find(Station, name="bench")) == 1


def test_ensure_task_under_the_index_lock_makes_one(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    idx = Index(p.home / "index")
    pause = Pause(p.meta, Task, lambda kw: kw.get("key") == "ball_into_tray")
    got, errs = _race(p.meta, lambda: ensure_task(p.meta, WS, idx.locked()), pause)
    assert errs == [] and len({t.id for t in got}) == 1 and pause.empty == 1


def test_ensure_checkpoint_under_the_index_lock_makes_one(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    idx = Index(p.home / "index")
    task = ensure_task(p.meta, WS)
    policy = scripted_policy("follower", 50.0)
    pause = Pause(p.meta, Checkpoint, lambda kw: kw.get("task_id") == task.id)
    got, errs = _race(p.meta, lambda: ensure_checkpoint(p.meta, task, policy, "scripted", 5, idx.locked()), pause)
    assert errs == [] and len({c.id for c in got}) == 1
    assert len(p.meta.find(Checkpoint, task_id=task.id)) == 1


# ---------------------------------------------------------------- ride-along: a poisoned sealed file


def test_a_poisoned_sealed_file_is_skipped_by_name_and_the_good_file_after_it_is_indexed(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    bad = small_file(p.home / "sessions", sid="ses_0000000000000000", bad_policy=True)
    good = small_file(p.home / "sessions", sid="ses_zzzzzzzzzzzzzzzz")
    for _ in range(2):  # every later catch-up too: the bad file never wedges the good ones
        report: list[str] = []
        done = index_pending(p, report)
        assert len(report) == 1 and report[0].startswith(f"not indexed: sessions/{bad.name}: refused while indexing")
        assert "action_spec_sha256 does not match" in report[0]
    assert done == [] and [s.id for s in Index(p.home / "index").sessions()] == ["ses_zzzzzzzzzzzzzzzz"]
    assert good.exists() and bad.exists()  # nothing deleted
    out = collect(p)  # and a collect after it runs and indexes its own session
    assert out.file_state == FILE_INDEXED and any(bad.name in line for line in out.catch_up_skipped)


# ---------------------------------------------------------------- ride-along: Ctrl-C while sealing


def test_ctrl_c_inside_finish_is_retried_and_the_session_is_sealed_and_indexed(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    real = FileWriter.finish
    calls = []

    def finish(self):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt()
        return real(self)

    monkeypatch.setattr(FileWriter, "finish", finish)
    with pytest.raises(SessionInterrupted) as got:
        collect(p)
    out = got.value.result
    assert len(calls) == 2
    assert SessionReader(out.path).sealed and out.file_state == FILE_INDEXED
    assert [s.id for s in Index(p.home / "index").sessions()] == [out.session_id]
    ends = [m for m in mcap_io.RawFile(out.path).metadata if m[0] == META_END]
    assert len(ends) == 1  # the retry did not write the session end twice


def test_a_sigint_in_the_middle_of_the_footer_is_held_until_the_file_is_sealed(tmp_path, monkeypatch):
    path = tmp_path / "x.mcap"
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        planner_adapter="none",
        started_at_ns=1_000,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: 2_000)
    w.event(WHOLE, {}, t_ns=2_000)
    real = mcap_io.Writer.finish
    stats = []

    def finish(self):  # the signal lands after the library has started the footer
        stats.append(1)
        os.kill(os.getpid(), signal.SIGINT)
        return real(self)

    monkeypatch.setattr(mcap_io.Writer, "finish", finish)
    with pytest.raises(KeyboardInterrupt):
        w.close()
    assert len(stats) == 1 and SessionReader(path).sealed and w.read_only
    w.close()  # a retry after it is a no-op
    assert len(stats) == 1 and SessionReader(path).sealed


# ---------------------------------------------------------------- ride-along: constructor cleanup


def test_filewriter_constructor_removes_its_file_even_when_the_close_fails(tmp_path, monkeypatch):
    import builtins

    target = tmp_path / "fw.mcap"
    real_open = builtins.open

    def start(self, *a, **k):
        raise OSError("no space left on device")

    class Handle:
        def __init__(self, f):
            self._f = f

        def __getattr__(self, name):
            return getattr(self._f, name)

        def close(self):
            self._f.close()
            raise OSError("close failed")

    def opener(path, mode="r", *a, **k):
        f = real_open(path, mode, *a, **k)
        return Handle(f) if str(path) == str(target) and "x" in mode else f

    monkeypatch.setattr(mcap_io.Writer, "start", start)
    monkeypatch.setattr(builtins, "open", opener)
    with pytest.raises(OSError):
        FileWriter(target)
    monkeypatch.undo()
    assert not target.exists()


# ---------------------------------------------------------------- Grok self-check pass on the round 2 fixes


def _magics(path):
    return Path(path).read_bytes().count(mcap_io.MAGIC)


def test_a_retry_after_a_failed_fsync_writes_the_footer_once(tmp_path, monkeypatch):
    path = tmp_path / "f.mcap"
    meta = SessionMeta(
        session_id=new_id("ses"),
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="ab" * 32,
        mode="sim",
        planner_adapter="none",
        started_at_ns=1_000,
    )
    w = SessionWriter(path, meta, clock_ns=lambda: 2_000)
    real = FileWriter.sync
    failed = []

    def sync(self):
        if self._footer and not failed:  # the footer is on the file, then the fsync fails once
            failed.append(1)
            raise OSError(5, "Input/output error")
        return real(self)

    monkeypatch.setattr(FileWriter, "sync", sync)
    with pytest.raises(OSError):
        w.close()
    w.close()
    assert SessionReader(path).sealed and _magics(path) == 2  # one header, one footer


def test_a_ctrl_c_during_a_failed_fsync_keeps_the_io_error_and_writes_one_footer(tmp_path, monkeypatch):
    p = Platform.ephemeral(tmp_path / "home")
    real_sync, real_finish = FileWriter.sync, mcap_io.Writer.finish
    failed = []

    def finish(self):
        os.kill(os.getpid(), signal.SIGINT)  # held until the seal is done
        return real_finish(self)

    def sync(self):
        if self._footer and not failed:
            failed.append(1)
            raise OSError(5, "Input/output error")
        return real_sync(self)

    monkeypatch.setattr(mcap_io.Writer, "finish", finish)
    monkeypatch.setattr(FileWriter, "sync", sync)
    with pytest.raises(SessionInterrupted) as got:
        collect(p)
    out = got.value.result
    assert "Input/output error" in (out.stopped or "")
    assert SessionReader(out.path).sealed and _magics(out.path) == 2


def test_ctrl_c_while_the_loop_closes_still_marks_a_whole_recording_and_indexes_it(tmp_path, monkeypatch):
    from rplat.station.executor import ChunkExecutor

    p = Platform.ephemeral(tmp_path / "home")
    real = ChunkExecutor.close

    def close(self):
        real(self)
        raise KeyboardInterrupt()

    monkeypatch.setattr(ChunkExecutor, "close", close)
    with pytest.raises(SessionInterrupted) as got:
        collect(p)
    out = got.value.result
    assert out.file_state == FILE_INDEXED
    assert WHOLE in {e["type"] for e in SessionReader(out.path).events()}


def test_a_ctrl_c_right_after_the_marker_still_indexes_the_whole_file(tmp_path, monkeypatch):
    # Round 3 ruling: nothing is written after the marker (a later write is refused, see
    # test_collect_review_round3.py), so the run and a catch-up judge the file the same way. A Ctrl-C held until
    # the marker was written leaves the loop's mark_whole without a result; the writer knows the marker is there.
    from rplat.station.loop import ControlLoop

    p = Platform.ephemeral(tmp_path / "home")
    real = ControlLoop.mark_whole

    def mark_whole(self, interrupted=False):
        real(self, interrupted) if interrupted else real(self)
        raise KeyboardInterrupt()

    monkeypatch.setattr(ControlLoop, "mark_whole", mark_whole)
    with pytest.raises(SessionInterrupted) as got:
        collect(p)
    out = got.value.result
    assert out.file_state == FILE_INDEXED
    assert [s.id for s in Index(p.home / "index").sessions()] == [out.session_id]
    assert index_pending(p) == []  # catch-up agrees: nothing left to index


def test_a_session_row_whose_episode_rows_are_gone_is_not_done(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    out = collect(p)
    man = p.home / "index" / MANIFEST  # an index whose session row is there and whose episode rows are gone
    doc = json.loads(man.read_text())
    doc["tables"].pop("episode")
    man.write_text(json.dumps(doc))
    assert index_pending(p) == [out.session_id]
    assert [r["session_id"] for r in Index(p.home / "index").rows("episode")] == [out.session_id]
