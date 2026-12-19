"""C05 round 3 for exports: a retraction never claims cancelled while the export is readable (finding 2), the drift
refusal names the measured rate and the way out (finding 4), and a refusal names its captured episode once
(finding 5). Each test here failed on 183de20."""

import shutil
from pathlib import Path

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import allow, pattern_specs, revision

from rplat.data import retention
from rplat.data.export import ExportRefused, base, export_revision
from rplat.data.export.base import CANCELLED_EVENT, RETRACTION_FAILED, RetractionFailed
from rplat.schema import Episode, Event

NOW = 1_800_000_000_000_000_000 + 100 * 86400 * 10**9


@pytest.fixture
def world(tmp_path):
    return World(tmp_path / "w")


def types(world):
    return sorted(e.type for e in world.ds.meta.find(Event) if e.type.startswith("dataset_export"))


def hidden(tmp_path):
    return [p for p in tmp_path.iterdir() if base.RETRACTING in p.name]


def revoke_once_visible(world, ids, out, monkeypatch, *, fail_rename=None):
    """Narrow the episode's permissions the moment the export becomes visible, so it must be retracted.
    ``fail_rename``: an OSError for the rename that takes it out of place."""
    real = base.os.replace

    def replace(src, dst):
        if Path(src) == out and fail_rename is not None:
            raise fail_rename
        got = real(src, dst)
        if Path(dst) == out:
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
        return got

    monkeypatch.setattr(base.os, "replace", replace)


# ---------------------------------------------------------------- finding 2: retraction


def test_retraction_filesystem_failure(world, tmp_path, monkeypatch):
    """Codex round 3: the rename out of place and the delete both fail (a read-only parent). The export stayed
    readable while its event said cancelled. Now its event says retraction failed, the error names the path, and
    the next export start, once the filesystem allows it, retracts it and reports it."""
    rev, ids = revision(world, pattern_specs(1))
    world.ds.mirror([world.ds.episode(ids[0])])
    parent = tmp_path / "pub"
    parent.mkdir()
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
        with pytest.raises(RetractionFailed) as e:
            export_revision(world.ds, rev, "lerobot", out)
        assert e.value.path == out and f"STILL READABLE at {out}" in str(e.value)
        assert (out / base.MANIFEST).exists()
        assert types(world) == [RETRACTION_FAILED]  # never cancelled while readable
        failed = world.ds.meta.find(Event, type=RETRACTION_FAILED)[0]
        assert "PermissionError" in failed.data["retraction_failed"] and failed.severity == "error"
        assert (
            retention.plan(world.ds, retention.Rule(older_than_days=30), now_ns=NOW)
            .retractions[0]["state"]
            .startswith("pending")
        )
    finally:
        parent.chmod(0o755)
    monkeypatch.undo()
    allow(world, ids, ("rlds",))
    rev2 = world.revise([{"step": "curate"}]).revision
    done = export_revision(world.ds, rev2, "rlds", tmp_path / "next")
    assert [(r["export_id"], r["state"]) for r in done.retractions] == [(failed.id, "retracted")]
    assert f"earlier export {failed.id}: retracted (" in done.render()
    assert not out.exists() and not hidden(parent)
    assert world.ds.meta.get(Event, failed.id).type == CANCELLED_EVENT


def test_a_failed_rename_keeps_the_event_out_of_cancelled(world, tmp_path, monkeypatch):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    revoke_once_visible(world, ids, out, monkeypatch, fail_rename=OSError(5, "I/O error"))
    with pytest.raises(RetractionFailed, match="STILL READABLE"):
        export_revision(world.ds, rev, "lerobot", out)
    assert out.exists() and types(world) == [RETRACTION_FAILED]
    refusal = world.ds.meta.find(Event, type="dataset_refused")[-1]
    assert str(out) in refusal.data["reason"]


def test_a_failed_cancel_after_the_rename_is_finished_by_retention(world, tmp_path, monkeypatch):
    """The rename worked (nothing readable at the published name) but marking the event cancelled failed: the
    hidden copy is the record, and ``rplat retention run --apply`` finishes the retraction and reports it."""
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    revoke_once_visible(world, ids, out, monkeypatch)
    real_update = world.ds.meta.update

    def update(cls, id, **kw):
        if kw.get("type") == CANCELLED_EVENT:
            raise ConnectionError("meta store unreachable")
        return real_update(cls, id, **kw)

    monkeypatch.setattr(world.ds.meta, "update", update)
    with pytest.raises(ExportRefused, match="could not be marked cancelled"):
        export_revision(world.ds, rev, "lerobot", out)
    assert not out.exists() and len(hidden(tmp_path)) == 1
    assert types(world) == ["dataset_exported"]  # not cancelled: but nothing is readable at its path
    monkeypatch.undo()
    dry = retention.plan(world.ds, retention.Rule(older_than_days=30), now_ns=NOW)
    assert [r["state"] for r in dry.retractions] == ["pending (hidden copy left)"] and hidden(tmp_path)
    result = retention.apply(world.ds, retention.Rule(older_than_days=30), now_ns=NOW)
    assert [r["state"] for r in result.retractions] == ["retracted"] and "  retracted: " in result.render()
    assert not hidden(tmp_path) and types(world) == [CANCELLED_EVENT]


def test_a_failed_delete_after_the_cancel_is_retried_at_the_next_export(world, tmp_path, monkeypatch):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    revoke_once_visible(world, ids, out, monkeypatch)
    real_rmtree = base.shutil.rmtree

    def rmtree(path, *a, **k):
        if base.RETRACTING in Path(path).name:
            raise PermissionError(13, "Permission denied", str(path))
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(base.shutil, "rmtree", rmtree)
    with pytest.raises(ExportRefused, match="hidden copy .* could not be removed"):
        export_revision(world.ds, rev, "lerobot", out)
    assert not out.exists() and types(world) == [CANCELLED_EVENT] and len(hidden(tmp_path)) == 1
    monkeypatch.undo()
    allow(world, ids, ("rlds",))
    done = export_revision(world.ds, world.revise([{"step": "curate"}]).revision, "rlds", tmp_path / "next")
    assert [r["state"] for r in done.retractions] == ["retracted"] and not hidden(tmp_path)


def _failed_retraction(world, tmp_path, monkeypatch):
    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    revoke_once_visible(world, ids, out, monkeypatch, fail_rename=OSError(5, "I/O error"))
    with pytest.raises(RetractionFailed):
        export_revision(world.ds, rev, "lerobot", out)
    monkeypatch.undo()
    return out, world.ds.meta.find(Event, type=RETRACTION_FAILED)[0]


def test_a_retry_never_retracts_another_export_at_the_same_path(world, tmp_path, monkeypatch):
    out, failed = _failed_retraction(world, tmp_path, monkeypatch)
    shutil.rmtree(out)  # removed by hand, and another export written there since
    out.mkdir()
    (out / base.MANIFEST).write_text('{"export_id": "ev_0000000000000000"}')
    got = base.retry_retractions(world.ds)
    assert [r["state"] for r in got] == ["retracted"] and (out / base.MANIFEST).exists()
    assert types(world) == [CANCELLED_EVENT]


@pytest.mark.parametrize("damage", ["unreadable", "truncated", "missing"])
def test_a_retry_that_cannot_read_the_manifest_never_claims_retracted(world, tmp_path, monkeypatch, damage):
    """Grok round 3: an unreadable or cut-short manifest was taken as "another export's directory", so the event
    was marked cancelled while the parquet files stayed published. Not knowing whose it is leaves it all as is."""
    out, failed = _failed_retraction(world, tmp_path, monkeypatch)
    manifest = out / base.MANIFEST
    if damage == "unreadable":
        manifest.chmod(0)
    elif damage == "truncated":
        manifest.write_bytes(manifest.read_bytes()[:24])
    else:
        manifest.unlink()
    try:
        got = base.retry_retractions(world.ds)
    finally:
        if manifest.exists():
            manifest.chmod(0o644)
    assert [r["state"] for r in got] == ["still readable"] and "cannot be read" in got[0]["detail"]
    assert out.exists() and types(world) == [RETRACTION_FAILED]


def test_the_cli_exits_3_and_prints_the_path_when_a_retraction_fails(world, tmp_path, monkeypatch):
    from rplat.cli import export as cli

    rev, ids = revision(world, pattern_specs(1))
    out = tmp_path / "out"
    revoke_once_visible(world, ids, out, monkeypatch, fail_rename=OSError(5, "I/O error"))
    monkeypatch.setattr(cli, "_datasets", lambda index, raw_dir: world.ds)
    import typer
    from typer.testing import CliRunner

    app = typer.Typer()
    cli.register(app)
    r = CliRunner().invoke(app, ["export", "lerobot", rev.id, "--out", str(out)])
    assert r.exit_code == 3 and str(out) in r.output and "still readable" in r.output.lower()


def test_an_export_that_never_became_visible_is_still_cancelled_at_once(world, tmp_path, monkeypatch):
    """Unchanged: a refusal before the rename has nothing readable to take away."""
    rev, ids = revision(world, pattern_specs(1))
    real = world.ds.meta.put

    def put(rec):
        if isinstance(rec, Event) and rec.type == "dataset_exported":
            world.ds.meta.update(Episode, ids[0], allowed_exports=())
        return real(rec)

    world.ds.mirror([world.ds.episode(ids[0])])
    monkeypatch.setattr(world.ds.meta, "put", put)
    with pytest.raises(ExportRefused):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert types(world) == [CANCELLED_EVENT] and not hidden(tmp_path)


# ---------------------------------------------------------------- finding 4: the drift refusal helps


def _at(world, step_ns, frames, hz):
    """A station that states ``hz`` and whose clock runs at 1e9 / ``step_ns`` (CHI-979: slightly off a whole rate).
    Since CHI-1014 the stated rate is exact (a stated 29.97 Hz has no whole export rate), so the drift is the clock's,
    judged by the export's drift check."""
    ids = world.add([EpSpec(lead=4, move=frames - 8, trail=4)], step_ns=step_ns, hz=hz)
    allow(world, ids)
    return world.revise([{"step": "curate"}]).revision, ids


def test_a_29_97_hz_recording_is_refused_with_its_rate_and_a_way_out(world, tmp_path):
    rev, _ = _at(world, round(1e9 / 29.97), 1100, 30.0)
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    msg = str(e.value)
    assert "recorded at 29.970 Hz" in msg and "exported at 30 Hz (its stated rate)" in msg
    assert "drifts one period after 999 frames" in msg
    assert "shorter than 999 frames" in msg and "trim_idle" in msg and "Resampling on export is not built" in msg
    with pytest.raises(ExportRefused, match="declared 30 Hz"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out", fps=30)


def test_a_49_9_hz_recording_names_its_rate_too(world, tmp_path):
    rev, _ = _at(world, round(1e9 / 49.9), 600, 50.0)
    with pytest.raises(ExportRefused, match=r"recorded at 49\.900 Hz.*after 499 frames"):
        export_revision(world.ds, rev, "lerobot", tmp_path / "out")


def test_the_rule_is_not_loosened_a_short_29_97_hz_episode_still_exports(world, tmp_path):
    rev, _ = _at(world, round(1e9 / 29.97), 600, 30.0)
    done = export_revision(world.ds, rev, "lerobot", tmp_path / "out")
    assert done.fps == 30 and done.frames > 500


def test_wandering_frame_times_are_named_as_such():
    import numpy as np

    from rplat.data.export.base import EpisodeData, split_at_gaps

    t = np.cumsum([0] + [46_000_000] * 10 + [20_000_000] * 10 + [33_333_333] * 10).astype(np.int64)
    n = len(t)
    e = EpisodeData(
        "ep_x",
        "ses_x",
        "t",
        t,
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), np.float32),
        np.zeros((n, 1), bool),
        np.full((n, 1), "autonomous", object),
        np.full((n, 1), "policy", object),
        np.arange(n).reshape(n, 1),
    )
    with pytest.raises(ExportRefused, match="frame times wander"):
        split_at_gaps(e, 30, [])


# ---------------------------------------------------------------- finding 5: named once


def test_a_refusal_at_the_captured_source_names_it_once(world, tmp_path):
    ids = world.add(pattern_specs(1), name="s0")
    allow(world, ids, ("lerobot", "gr00t"))
    rev = world.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    derived = rev.episode_ids[0]
    world.ds.meta.update(Episode, ids[0], allowed_exports=("lerobot",))  # the captured copy narrows
    with pytest.raises(ExportRefused) as e:
        export_revision(world.ds, rev, "gr00t", tmp_path / "out")
    msg = str(e.value)
    assert f"captured episode {ids[0]} (as derived episode {derived}) does not allow a gr00t export" in msg
    assert f"(its source {ids[0]})" not in msg and msg.count(ids[0]) == 1
