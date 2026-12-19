"""D1 retention and export follow-ups. CHI-995: a marker whose lease cannot be read has a named way out, and a
refused export reports the retractions it retried. CHI-999: retention re-checks published exports whose check after
the rename never finished, removes lease files of killed runs, and ``retention run --apply`` exits 3 when an export
is still readable. Each test here failed on origin/main 2a11c1e."""

import os
import shutil
from pathlib import Path

import pytest
import typer
from dataset_helpers import World
from export_helpers import pattern_specs, revision
from typer.testing import CliRunner

from rplat.data import retention, retention_lease
from rplat.data.export import ExportRefused, base, export_revision
from rplat.data.export.base import CANCELLED_EVENT, EXPORT_EVENT, RETRACTION_FAILED, RetractionFailed
from rplat.data.retention_lease import Lease
from rplat.schema import Episode, Event, Trial, new_id
from rplat.store.integrity import Fenced

NOW = 1_800_000_000_000_000_000 + 100 * 86400 * 10**9
RULE = retention.Rule(older_than_days=30)
CHECKED_EVENT = "export_checked"  # base.CHECKED_EVENT, named here so each test fails on its own on origin/main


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


def cli(world, monkeypatch, *args):
    from rplat.cli import export as cmd

    monkeypatch.setattr(cmd, "_datasets", lambda index, raw_dir: world.ds)
    app = typer.Typer()
    cmd.register(app)
    return CliRunner().invoke(app, list(args))


# ---------------------------------------------------------------- CHI-995: a marker whose lease cannot be read


def unreadable_mark(world, ses):
    """A marker whose ``lease`` field cannot be read (damaged by hand, or by a bug): no proof can say whether its
    run is over."""
    with Lease(world.ds) as lease:
        mark = retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
    return world.ds.meta.update(Event, mark.id, data={**mark.data, "lease": "run-??? (damaged)"})


def test_an_unreadable_lease_stays_fenced_and_the_dry_run_names_the_way_out(world):
    ses, ids = session_of(world, "a")
    mark = unreadable_mark(world, ses)
    result = retention.apply(world.ds, RULE, now_ns=NOW)
    assert result.recovered == [] and world.ds.meta.get(Event, mark.id).type == retention.DELETING
    v = next(v for v in result.verdicts if v.session_id == ses.id)
    assert v.reason == "deleting" and f"rplat retention resolve {mark.id} --run-is-over" in v.detail
    with pytest.raises(Fenced):
        world.ds.meta.put(trial_of(ses, ids[0]))


def test_resolve_finishes_the_delete_when_nothing_depends_on_it(world, monkeypatch):
    ses, _ = session_of(world, "b")
    mark = unreadable_mark(world, ses)
    r = cli(world, monkeypatch, "retention", "resolve", mark.id)
    assert r.exit_code == 2 and "--run-is-over" in r.output  # never without the person's word
    assert world.ds.meta.get(Event, mark.id).type == retention.DELETING
    r = cli(world, monkeypatch, "retention", "resolve", mark.id, "--run-is-over")
    assert r.exit_code == 0, r.output
    assert f"{ses.id}  deleted" in r.output
    done = world.ds.meta.get(Event, mark.id)
    assert done.type == retention.DELETED and done.data["declared_over"]["lease_was"] == repr("run-??? (damaged)")
    assert not world.ds.blob.exists(ses.raw_log_key)


def test_resolve_aborts_and_lifts_the_fence_when_something_depends_on_it(world):
    ses, ids = session_of(world, "c")
    keep = trial_of(ses, ids[0])
    world.ds.meta.put(keep)  # stored before the marker: the delete must not go on
    mark = unreadable_mark(world, ses)
    got = retention.resolve_unreadable(world.ds, mark.id)
    assert [(v.session_id, v.keep, v.reason) for v in got] == [(ses.id, True, "has_dependents")]
    assert world.ds.meta.get(Event, mark.id).type == retention.ABORTED
    assert world.ds.blob.exists(ses.raw_log_key)
    world.ds.meta.put(trial_of(ses, ids[0]))  # the fence is lifted


def test_resolve_refuses_anything_but_a_marker_with_an_unreadable_lease(world):
    ses, _ = session_of(world, "d")
    with Lease(world.ds) as lease:
        readable = retention._mark(world.ds, ses, (ses.raw_log_key,), RULE, {ses.id}, lease)
        with pytest.raises(ValueError, match="readable lease"):
            retention.resolve_unreadable(world.ds, readable.id)  # its run is live: never declared over by hand
    other = world.ds.meta.put(Event(workspace_id=ses.workspace_id, type="something"))
    with pytest.raises(ValueError, match="not a raw_session_deleting marker"):
        retention.resolve_unreadable(world.ds, other.id)
    with pytest.raises(ValueError, match="no event"):
        retention.resolve_unreadable(world.ds, new_id("ev"))
    assert world.ds.meta.get(Event, readable.id).type == retention.DELETING


def test_resolve_leaves_the_group_when_another_marker_in_it_is_live(world):
    """Two sessions sharing a blob key: one marker's lease cannot be read, the other's run is live. Declaring the
    first over does not touch the group."""
    a, _ = session_of(world, "e")
    b = type(a).model_validate({**a.model_dump(), "id": new_id("ses")})
    world.ds.meta.put(b)  # holds the same key
    mark = unreadable_mark(world, a)
    with Lease(world.ds) as live:
        retention._mark(world.ds, b, (b.raw_log_key,), RULE, {a.id, b.id}, live)
        with pytest.raises(LookupError, match="left as is"):
            retention.resolve_unreadable(world.ds, mark.id)
    assert world.ds.meta.get(Event, mark.id).type == retention.DELETING and world.ds.blob.exists(a.raw_log_key)


# ---------------------------------------------------------------- CHI-995: a refused export reports retried retractions


def _failed_retraction(world, tmp_path, monkeypatch):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    real = base.os.replace

    def replace(src, dst):
        if Path(src) == out:
            raise OSError(5, "I/O error")
        got = real(src, dst)
        if Path(dst) == out:
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
        return got

    monkeypatch.setattr(base.os, "replace", replace)
    with pytest.raises(RetractionFailed):
        export_revision(world.ds, rev, "lerobot", out)
    monkeypatch.undo()
    return rev, ids, out, world.ds.meta.find(Event, type=RETRACTION_FAILED)[0]


def test_a_refused_export_reports_the_retractions_it_retried(world, tmp_path, monkeypatch):
    rev, ids, out, failed = _failed_retraction(world, tmp_path, monkeypatch)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "x").write_text("x")
    with pytest.raises(ExportRefused, match="not an empty directory") as e:  # refused before anything is read
        export_revision(world.ds, rev, "rlds", taken)
    assert [(r["export_id"], r["state"]) for r in e.value.retractions] == [(failed.id, "retracted")]
    assert not out.exists() and world.ds.meta.get(Event, failed.id).type == CANCELLED_EVENT


def test_a_refusal_during_the_job_reports_them_too_and_the_cli_prints_them(world, tmp_path, monkeypatch):
    rev, ids, out, failed = _failed_retraction(world, tmp_path, monkeypatch)
    r = cli(world, monkeypatch, "export", "rlds", rev.id, "--out", str(tmp_path / "next"))  # rlds not allowed
    assert r.exit_code == 1, r.output
    assert f"earlier export {failed.id}: retracted" in r.output


# ---------------------------------------------------------------- CHI-999: re-check published exports


def _killed_before_the_check(world, monkeypatch):
    """The export process dies right after its second permission read would have started: the export is visible
    and recorded, and nothing says it was checked."""
    real = world.ds.meta.put

    def put(rec):
        if isinstance(rec, Event) and rec.type == CHECKED_EVENT:
            raise SystemExit("killed")  # never stored; and a real kill runs no except block: undone below
        return real(rec)

    monkeypatch.setattr(world.ds.meta, "put", put)


def _export_then_kill(world, tmp_path, monkeypatch):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    stop = {}
    real_retract = base._retract
    monkeypatch.setattr(base, "_retract", lambda *a, **k: stop.setdefault("killed", []))  # a kill retracts nothing
    _killed_before_the_check(world, monkeypatch)
    with pytest.raises(SystemExit):
        export_revision(world.ds, rev, "lerobot", out)
    monkeypatch.undo()
    assert base._retract is real_retract and (out / base.MANIFEST).exists()
    return rev, ids, out, world.ds.meta.find(Event, type=EXPORT_EVENT)[0]


def test_retention_retracts_a_published_export_whose_permission_narrowed_before_its_check(world, tmp_path, monkeypatch):
    rev, ids, out, ev = _export_then_kill(world, tmp_path, monkeypatch)
    world.ds.meta.update(Episode, ids[0], allowed_exports=())  # narrowed in the instant before the check
    dry = retention.plan(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in dry.retractions] == [
        (ev.id, "pending (not re-checked since it became visible)")
    ]
    assert out.exists()  # a dry run changes nothing
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(ev.id, "retracted")]
    assert "does not allow a lerobot export" in done.retractions[0]["detail"]
    assert not out.exists() and world.ds.meta.get(Event, ev.id).type == CANCELLED_EVENT


def test_retention_records_a_published_export_that_still_may_stand(world, tmp_path, monkeypatch):
    rev, ids, out, ev = _export_then_kill(world, tmp_path, monkeypatch)
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(ev.id, "rechecked")]
    assert out.exists() and world.ds.meta.get(Event, ev.id).type == EXPORT_EVENT
    assert [e.data["export_id"] for e in world.ds.meta.find(Event, type=CHECKED_EVENT)] == [ev.id]
    assert base.CHECKED_EVENT == CHECKED_EVENT
    assert retention.apply(world.ds, RULE, now_ns=NOW).retractions == []  # checked once


def test_a_permission_change_that_still_allows_the_format_voids_it_too(world, tmp_path, monkeypatch):
    """Grok self-check: the re-check is the read the killed export never made, ``settle`` with the snapshot the
    manifest binds. A change that still allows the export (another format withdrawn) voids it all the same: the
    manifest would no longer say what the permissions are. (A licence decided again is refused outright since R2:
    the copy names a superseded decision.)"""
    from export_helpers import admin_of

    rev, ids, out, ev = _export_then_kill(world, tmp_path, monkeypatch)
    meta = world.platform.meta
    world.index.decide_export([ids[0]], "gr00t", allow=False, member_id=admin_of(meta, world.ws), meta=meta)
    world.ds.refresh()
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(ev.id, "retracted")]
    assert "permissions changed" in done.retractions[0]["detail"] and not out.exists()


def test_an_export_that_finished_its_check_is_re_checked_too(world, tmp_path):
    """D1 round 1, F3: a revoke after a normal export (checked) is caught by the next apply as well (this test said
    the opposite before; ``test_d1_r1.py`` has the full F3 tests)."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    export_revision(world.ds, rev, "lerobot", out)
    world.ds.meta.update(Episode, ids[0], allowed_exports=())
    assert [r["state"] for r in retention.apply(world.ds, RULE, now_ns=NOW).retractions] == ["retracted"]
    assert not out.exists()


# ---------------------------------------------------------------- CHI-999: exit 3 when still readable


def test_retention_apply_exits_3_when_an_export_is_still_readable(world, tmp_path, monkeypatch):
    parent = tmp_path / "pub"
    parent.mkdir()
    rev, ids = revision(world, pattern_specs(1))
    out = parent / "out"
    real = base.os.replace

    def revoke_and_lock(src, dst):
        got = real(src, dst)
        if Path(dst) == out:
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
            parent.chmod(0o555)
        return got

    monkeypatch.setattr(base.os, "replace", revoke_and_lock)
    try:
        with pytest.raises(RetractionFailed):
            export_revision(world.ds, rev, "lerobot", out)
        monkeypatch.setattr(base.os, "replace", real)
        dry = cli(world, monkeypatch, "retention", "run", "--older-than-days", "30")
        assert dry.exit_code == 0, dry.output  # a dry run only reports
        r = cli(world, monkeypatch, "retention", "run", "--older-than-days", "30", "--apply")
        assert r.exit_code == 3, r.output
        assert "still readable" in r.output.lower() and str(out) in r.output
    finally:
        parent.chmod(0o755)
    r = cli(world, monkeypatch, "retention", "run", "--older-than-days", "30", "--apply")
    assert r.exit_code == 0 and not out.exists()


# ---------------------------------------------------------------- CHI-999: lease files of killed runs


def killed_lease(world):
    """A lease as a killed run leaves it: its file stays, its lock is gone (the OS dropped it)."""
    lease = Lease(world.ds, renew=False).__enter__()
    os.close(lease._fd)
    lease._fd = None
    with retention_lease._HELD_LOCK:
        retention_lease._HELD.discard(lease.run)
    return lease


def test_the_lease_file_of_a_killed_run_is_removed(world):
    dead = killed_lease(world)
    assert dead.file.exists()
    done = retention.apply(world.ds, RULE, now_ns=NOW)
    assert done.lease_files_removed == [str(dead.file)] and not dead.file.exists()
    assert not list((world.home / "retention" / "leases").glob("*.lease"))  # the apply's own went too


def test_a_live_or_still_needed_lease_file_is_kept(world):
    import fcntl

    ses, _ = session_of(world, "f")
    live = killed_lease(world)
    fd = os.open(live.file, os.O_RDWR)  # another process holds it: live
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    named = killed_lease(world)  # its run's marker still names it: recovery's proof
    world.ds.meta.put(
        Event(
            workspace_id=ses.workspace_id,
            type=retention.DELETING,
            session_id=new_id("ses"),
            data={"lease": {"run": named.run, "host": "elsewhere", "file": str(named.file)}},
        )
    )
    fresh = world.home / "retention" / "leases" / "run-0000000000000000.lease"
    fresh.write_bytes(b"")  # being created: its run has not written its name yet
    try:
        done = retention.apply(world.ds, RULE, now_ns=NOW)
    finally:
        os.close(fd)
    assert done.lease_files_removed == []
    assert live.file.exists() and named.file.exists() and fresh.exists()


def test_an_export_retracted_by_another_process_first_is_never_called_still_readable(world, tmp_path, monkeypatch):
    """A retention re-check (another process) took the export away while the export itself was retracting it: the
    export's own rename then finds nothing. It used to say "STILL READABLE" (RetractionFailed, exit 3) about a path
    that holds nothing."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    real = base.os.replace

    def replace(src, dst):
        got = real(src, dst)
        if Path(dst) == out:
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
            shutil.rmtree(out)  # the other process moved it out of place and removed it
        return got

    monkeypatch.setattr(base.os, "replace", replace)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", out)
    assert not isinstance(e.value, RetractionFailed) and "STILL READABLE" not in str(e.value)
    assert not out.exists() and world.ds.meta.find(Event, type=EXPORT_EVENT) == []


def test_a_retry_whose_export_was_taken_away_meanwhile_is_not_still_readable(world, tmp_path, monkeypatch):
    """The same race in ``retry_retractions``: another run took the export out of place between the check and the
    rename. Nothing is readable, so it is finished, not reported "still readable"."""
    rev, ids, out, failed = _failed_retraction(world, tmp_path, monkeypatch)
    real = base.os.replace

    def replace(src, dst):
        if Path(src) == out:
            shutil.rmtree(out)
            raise FileNotFoundError(2, "No such file or directory", str(src))
        return real(src, dst)

    monkeypatch.setattr(base.os, "replace", replace)
    got = base.retry_retractions(world.ds)
    assert [(r["export_id"], r["state"]) for r in got] == [(failed.id, "retracted")]
    assert world.ds.meta.get(Event, failed.id).type == CANCELLED_EVENT
