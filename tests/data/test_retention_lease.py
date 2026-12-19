"""C05 round 3, finding 1: recovery never lifts a live run's fence.

Every ``retention apply`` holds a lease (``rplat.data.retention_lease``): a ``flock`` on a lease file under the home
and a lease row it renews. Recovery acts on a marker only when its lease is provably gone; an unresolved index
during recovery changes nothing. The two-process tests run real ``retention apply`` processes
(``retention_worker.py``). Each test here failed on 183de20.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from dataset_helpers import World
from export_helpers import pattern_specs

from rplat.data import retention, retention_lease
from rplat.data.retention_lease import Lease, LeaseLost
from rplat.data.revision import deleting_sessions
from rplat.schema import Event, Trial, new_id
from rplat.store.integrity import Fenced

T0 = 1_800_000_000_000_000_000
NOW = T0 + 100 * 86400 * 10**9
RULE = retention.Rule(older_than_days=30)
WORKER = Path(__file__).with_name("retention_worker.py")


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def session_of(world, name):
    ids = world.add(pattern_specs(1), name=name)
    ses = world.ds.session(world.ds.episode(ids[0]).session_id)
    world.ds.blob.put(ses.raw_log_key, world.ds.session_path(ses.id).read_bytes())
    world.ds.meta.put(ses)
    return ses, ids


def trial_of(ses, episode_id):
    return Trial(
        workspace_id=ses.workspace_id,
        plan_id=new_id("tp"),
        index=0,
        checkpoint_id=new_id("ck"),
        station_id=ses.station_id,
        episode_id=episode_id,
        success=True,
    )


def markers(world):
    return world.ds.meta.find(Event, type=retention.DELETING)


def verdict(plan, sid):
    return next(v for v in plan.verdicts if v.session_id == sid)


def dead_mark(world, ses):
    """A marker whose run is over: written under a lease that was then released (the run ended or died)."""
    with Lease(world.ds) as lease:
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
    return markers(world)[0]


# ---------------------------------------------------------------- in one process (the Codex probe)


def test_recovery_must_not_lift_live_run_fence(world, monkeypatch):
    """Codex round 3: an overlapping recovery, with no episode index, met the live run's marker while the run was
    deleting. It used to abort the marker (the run's own pid counted as abandoned), a trial was then stored, and
    its raw data deleted. Now the live run's lease protects the marker: nothing is touched, the trial is refused."""
    ses, ids = session_of(world, "a")
    trial = trial_of(ses, ids[0])
    seen = {}
    real = world.ds.blob.delete

    def overlapping_recovery(key):
        index, world.ds.index = world.ds.index, None
        try:
            seen["recovered"] = retention.recover(world.ds, now_ns=NOW)
        finally:
            world.ds.index = index
        seen["markers"] = len(markers(world))
        with pytest.raises(Fenced):
            world.ds.meta.put(trial)
        return real(key)

    monkeypatch.setattr(world.ds.blob, "delete", overlapping_recovery)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert seen == {"recovered": [], "markers": 1}
    assert world.ds.meta.try_get(Trial, trial.id) is None
    assert verdict(result, ses.id).reason == "deleted" and not world.ds.blob.exists(ses.raw_log_key)


def test_an_unresolved_index_during_recovery_changes_nothing(world):
    """The marker's run is gone, but the index cannot be read: keep everything, change nothing (round 2 aborted
    the marker, lifting the fence, or recorded the delete as done)."""
    ses, ids = session_of(world, "b")
    mark = dead_mark(world, ses)
    world.ds.index = None
    got = retention.recover(world.ds, now_ns=NOW)
    assert [(v.session_id, v.reason, v.keep) for v in got] == [(ses.id, retention.UNRESOLVED, True)]
    assert world.ds.meta.get(Event, mark.id).type == retention.DELETING
    assert world.ds.meta.get(Event, mark.id).data["lease"] == mark.data["lease"]  # not even taken over
    assert world.ds.blob.exists(ses.raw_log_key)
    with pytest.raises(Fenced):
        world.ds.meta.put(trial_of(ses, ids[0]))


def test_a_marker_of_a_live_lease_in_this_process_is_left_alone(world):
    ses, _ = session_of(world, "c")
    with Lease(world.ds) as live:
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, live)
        assert retention.recover(world.ds, now_ns=NOW) == []
        result = retention.apply(world.ds, RULE, now_ns=NOW)  # nor does another run start deleting it
        assert verdict(result, ses.id).reason == "deleting" and live.run in verdict(result, ses.id).detail
    assert world.ds.blob.exists(ses.raw_log_key) and len(markers(world)) == 1


def test_a_marker_of_a_gone_lease_is_taken_over_then_finished(world):
    ses, _ = session_of(world, "d")
    mark = dead_mark(world, ses)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(v.session_id, v.reason) for v in result.recovered] == [(ses.id, "deleted")]
    done = world.ds.meta.get(Event, mark.id)
    assert done.type == retention.DELETED and done.data["taken_from"] == mark.data["lease"]["run"]
    assert done.data["lease"]["run"] != mark.data["lease"]["run"]
    assert not world.ds.blob.exists(ses.raw_log_key)


def test_two_groups_of_one_gone_run_are_both_recovered(world):
    """The proof that a run is over is kept for the whole recovery: its second group is not mistaken for live
    (this run holds the dead run's lease file by then)."""
    a, _ = session_of(world, "e1")
    b, _ = session_of(world, "e2")
    with Lease(world.ds) as lease:
        for s in (a, b):
            retention._mark(world.ds, s, (s.raw_log_key,), RULE, {s.id}, lease)
    got = retention.recover(world.ds, now_ns=NOW)
    assert sorted((v.session_id, v.reason) for v in got) == sorted([(a.id, "deleted"), (b.id, "deleted")])


def test_two_overlapping_applies_never_both_delete_one_session(world, monkeypatch):
    """Found while writing the two-process proof: run A plans a session deletable, run B deletes it, then A
    fenced and "deleted" it again (two raw_session_deleted events, a delete of bytes already gone). A now sees
    B's marker after writing its own and leaves the session to B."""
    ses, _ = session_of(world, "o")
    real = retention.plan
    nested = []

    def plan_then_other_run(ds, rule, **kw):
        got = real(ds, rule, **kw)
        if not nested:
            nested.append(1)
            assert verdict(retention.apply(ds, rule, **kw), ses.id).reason == "deleted"  # run B, whole
        return got

    monkeypatch.setattr(retention, "plan", plan_then_other_run)
    result = retention.apply(world.ds, RULE, now_ns=NOW)  # run A
    v = verdict(result, ses.id)
    assert v.reason == "deleting" and v.keep and "another retention run" in v.detail
    kinds = sorted(e.type for e in world.ds.meta.find(Event, session_id=ses.id) if e.type.startswith("raw_session"))
    assert kinds == [retention.CANCELLED, retention.DELETED]


def test_a_session_with_a_gone_marker_and_a_live_one_is_left_alone(world):
    """Recovery reads every marker of a session, not only the last: one live run among them keeps it untouched."""
    ses, _ = session_of(world, "q")
    gone = dead_mark(world, ses)
    with Lease(world.ds) as live:
        retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, live)
        assert retention.recover(world.ds, now_ns=NOW) == []
        assert world.ds.meta.get(Event, gone.id).type == retention.DELETING and world.ds.blob.exists(ses.raw_log_key)


# ---------------------------------------------------------------- the lease row (another host)


def _foreign(world, ses, monkeypatch, *, release: bool):
    """A marker written on another host: only its lease row can say whether its run is over."""
    lease = Lease(world.ds, renew=False).__enter__()
    retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
    mark = markers(world)[0]
    world.ds.meta.update(Event, mark.id, data={**mark.data, "lease": {**mark.data["lease"], "host": "elsewhere"}})
    retention_lease._HELD.discard(lease.run)  # as seen from another process
    if release:
        lease.__exit__(None, None, None)
    return lease, mark


def test_a_foreign_marker_whose_row_is_renewed_is_left_alone(world, monkeypatch):
    ses, _ = session_of(world, "f")
    lease, mark = _foreign(world, ses, monkeypatch, release=False)
    try:
        assert retention.recover(world.ds, now_ns=NOW) == []
        assert world.ds.blob.exists(ses.raw_log_key) and world.ds.meta.get(Event, mark.id).type == retention.DELETING
    finally:
        retention_lease._HELD.add(lease.run)
        lease.__exit__(None, None, None)


def test_a_foreign_marker_whose_row_expired_is_taken_over(world, monkeypatch):
    ses, _ = session_of(world, "g")
    lease, mark = _foreign(world, ses, monkeypatch, release=False)
    os.close(lease._fd)  # the other host's lock is not visible here anyway
    lease._fd = None
    later = retention_lease.clock() + int((retention_lease.TTL_S + retention_lease.GRACE_S + 1) * 1e9)
    monkeypatch.setattr(retention_lease, "clock", lambda: later)
    got = retention.recover(world.ds, now_ns=NOW)
    assert [(v.session_id, v.reason) for v in got] == [(ses.id, "deleted")]
    row = next(e for e in world.ds.meta.find(Event, type=retention_lease.LEASE_EVENT) if e.data["run"] == lease.run)
    assert row.data["state"] == "taken"
    with pytest.raises(LeaseLost):  # the run, were it only paused, stops at its next renewal
        lease.check()


def test_a_released_foreign_row_is_recovered_at_once(world, monkeypatch):
    ses, _ = session_of(world, "h")
    _foreign(world, ses, monkeypatch, release=True)
    assert [v.reason for v in retention.recover(world.ds, now_ns=NOW)] == ["deleted"]


def test_a_run_whose_lease_was_taken_over_stops_before_its_next_delete(world, monkeypatch):
    a, _ = session_of(world, "i1")
    b, _ = session_of(world, "i2")
    real = world.ds.blob.delete
    deleted = []

    def delete(key):
        deleted.append(key)
        if len(deleted) == 1:  # another run takes this run's lease row over (its lease looked expired there)
            row = world.ds.meta.find(Event, type=retention_lease.LEASE_EVENT)[0]
            world.ds.meta.update(Event, row.id, data={**row.data, "state": "taken", "taken_by": "run-other"})
        return real(key)

    monkeypatch.setattr(world.ds.blob, "delete", delete)
    with pytest.raises(LeaseLost, match="run-other"):
        retention.apply(world.ds, RULE, now_ns=NOW)
    assert len(deleted) == 1
    left = [s for s in (a, b) if world.ds.blob.exists(s.raw_log_key)]
    assert len(left) == 1 and deleting_sessions(world.ds, [left[0].id]) == [left[0].id]  # still fenced


# ---------------------------------------------------------------- two real processes


def _spawn(*args):
    return subprocess.Popen(
        [sys.executable, str(WORKER), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def _result(proc, timeout=120):
    out, err = proc.communicate(timeout=timeout)
    assert proc.returncode == 0, err
    return json.loads(out.strip().splitlines()[-1])


def _wait_for(path: Path, proc, timeout=60.0):
    deadline = time.monotonic() + timeout
    while not path.exists():
        if proc.poll() is not None:
            raise AssertionError(f"worker exited early: {proc.communicate()[1]}")
        assert time.monotonic() < deadline, f"no {path.name} in {timeout} s"
        time.sleep(0.02)


@pytest.fixture
def two(world, tmp_path):
    ses, ids = session_of(world, "p")
    signals = tmp_path / "signals"
    signals.mkdir()
    return ses, ids, signals


@pytest.mark.parametrize("no_index", [False, True])
def test_a_second_apply_process_never_lifts_the_first_ones_fence(world, two, no_index):
    """Process A holds its fence at the blob delete. Process B runs a whole apply meanwhile (with and without an
    episode index): A's marker is untouched, a trial naming the session is refused, then A finishes."""
    ses, ids, signals = two
    a = _spawn("hold", world.home, NOW, signals, "before")
    try:
        _wait_for(signals / "fenced", a)
        b = _result(_spawn("apply", world.home, NOW, *(["no-index"] if no_index else [])))
        assert b["recovered"] == [] and b["deleting_markers"] == 1
        assert [s["reason"] for s in b["sessions"] if s["session_id"] == ses.id] == ["deleting"]
        with pytest.raises(Fenced):
            world.ds.meta.put(trial_of(ses, ids[0]))
        (signals / "go").touch()
        got = _result(a)
    finally:
        if a.poll() is None:
            a.kill()
    assert got["deleted"] == [ses.id] and not world.ds.blob.exists(ses.raw_log_key)


@pytest.mark.parametrize("when", ["before", "after"])
def test_a_killed_apply_process_is_finished_by_the_next(world, two, when):
    """Process A is killed (SIGKILL) with its fence up, before or after its blob delete. The OS drops its lease
    file lock, so process B can prove it is gone and finishes the delete."""
    ses, ids, signals = two
    a = _spawn("hold", world.home, NOW, signals, when)
    _wait_for(signals / "fenced", a)
    a.send_signal(signal.SIGKILL)
    a.wait(timeout=30)
    b = _result(_spawn("apply", world.home, NOW))
    assert [(r["session_id"], r["reason"]) for r in b["recovered"]] == [(ses.id, "deleted")]
    assert b["deleting_markers"] == 0 and not world.ds.blob.exists(ses.raw_log_key)
    assert [e.type for e in world.ds.meta.find(Event, session_id=ses.id) if e.type.startswith("raw_session")] == [
        retention.DELETED
    ]
