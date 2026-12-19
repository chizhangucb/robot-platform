"""PR 35 round 3 finding: rights re-reads compared values at points in time. Every test here was red at c863edc
(the store tests by a missing method).

Two gaps: a ``no_train`` stored after the last rights read and before the checkpoint record still published the
checkpoint, and a ``no_train`` stored for the whole job and put back before the last read matched every value read.
The ruling: the record is stored only if no rights record of any trained episode or source, in either copy, was
written at any time since the first read. Each read takes every copy's write marker (meta row version, count of index
label rows), and the last check and the insert are one step under the locks rights writes take.
"""

import fcntl
from pathlib import Path
from typing import Any

import pytest
from a10_kit import datasets, recipe
from sqlalchemy import event
from rplat import slots
from rplat.adapters.meta._base import SQLBackedStore
from rplat.adapters.meta._sql import SQLRecords
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.data.index import Index
from rplat.data.loader import training_view
from rplat.improve import checkpoint as cp
from rplat.schema import Checkpoint, Episode, TrainingJob, new_id
from rplat.store.integrity import StaleVersion

SOURCES = ["meta", "index"]


class Compute:
    """The local compute slot, with a hook on ``wait`` (the job is running by then). As in round 2's tests; not
    imported from there, since ``tests/safety`` has a module of the same name."""

    def __init__(self, root, on_wait=None):
        self.real = slots.create("compute", "local", root=root)
        self.on_wait = on_wait

    def submit(self, spec):
        return self.real.submit(spec)

    def wait(self, cid, timeout=None):
        if self.on_wait is not None:
            self.on_wait()
        return self.real.wait(cid, timeout=timeout)

    def __getattr__(self, name):
        return getattr(self.real, name)


def new_jobs(meta, before: set[str]) -> list[Any]:
    return [j for j in meta.find(TrainingJob) if j.id not in before]


def first_episode(trained: Any) -> str:
    return training_view(datasets(trained.platform), trained.revised.revision).episodes[0].id


def admin_of(meta: Any, workspace_id: str) -> str:
    """A live person member holding the admin role in ``workspace_id`` (a licence decision names one, ADR 0016).
    Same records as ``admin_of`` in tests/data/export_helpers.py, which this directory cannot import."""
    from rplat.schema import Member, Role, Workspace
    from rplat.schema.ids import derived_id

    mem = derived_id("mem", workspace_id, "test-admin")
    if meta.try_get(Member, mem) is None:
        if meta.try_get(Workspace, workspace_id) is None:
            meta.put(Workspace(id=workspace_id, workspace_id=workspace_id, name="test workspace"))
        meta.put(
            Member(
                id=mem,
                workspace_id=workspace_id,
                kind="person",
                display_name="admin@example.com",
                login_subject="test-admin",
            )
        )
        meta.put(
            Role(
                id=derived_id("role", mem, "admin"),
                workspace_id=workspace_id,
                member_id=mem,
                name="admin",
                granted_by=mem,
            )
        )
    return mem


def write_rights(trained: Any, eid: str, source: str, value: str) -> None:
    """One rights write from another connection or index handle, as another process would make it. ``value`` is a
    restriction word for the meta copy (``""``: none) and a license for the index copy (its only rights label)."""
    if source == "meta":
        other = trained.platform.meta.reopen()
        ep = other.get(Episode, eid)
        other.update(Episode, eid, rights=ep.rights.model_copy(update={"restrictions": (value,) if value else ()}))
    else:
        index = Index(trained.platform.home / "index")
        meta = trained.platform.meta.reopen()
        index.add_label(eid, "license", value, member_id=admin_of(meta, index.episode(eid).workspace_id), meta=meta)


def train(trained: Any, compute: Compute, **over: Any) -> Any:
    return cp.train_checkpoint(
        trained.platform,
        revision_id=trained.revised.revision.id,
        recipe=recipe(**over),
        member_id=trained.member,
        compute=compute,
    )


def assert_failed_with_no_record(trained: Any, err: Any, eid: str, before_jobs: set, before_cks: set) -> None:
    meta = trained.platform.meta
    assert eid in str(err.value)
    assert {c.id for c in meta.find(Checkpoint)} == before_cks
    jobs = new_jobs(meta, before_jobs)
    assert [j.id for j in jobs] == [err.value.job_id]
    assert jobs[0].status == "failed" and jobs[0].output_checkpoint_id is None and eid in jobs[0].log


# a new training (fresh seed) and one that gives the golden checkpoint's bytes again (nothing new to store)
RUNS = {"new": {"seed": 311, "steps": 10}, "reused": {}}


@pytest.mark.parametrize("run", sorted(RUNS))
@pytest.mark.parametrize("source", SOURCES)
def test_a_rights_write_after_the_last_read_fails_the_job(trained, monkeypatch, tmp_path, source, run):
    """Codex's race: the write lands after the last read before the record step (``after the job finished``)."""
    meta = trained.platform.meta
    before_jobs, before_cks = {j.id for j in meta.find(TrainingJob)}, {c.id for c in meta.find(Checkpoint)}
    eid = first_episode(trained)
    real = cp._rights_again
    wrote = []

    def again(ds, ids, decided, when):
        out = real(ds, ids, decided, when)
        if when == "after the job finished" and not wrote:
            write_rights(trained, eid, source, "no_train" if source == "meta" else "revoked")
            wrote.append(when)
        return out

    monkeypatch.setattr(cp, "_rights_again", again)
    with pytest.raises(cp.TrainingFailed, match="when the checkpoint was recorded") as e:
        train(trained, Compute(tmp_path / "jobs"), **RUNS[run])
    assert wrote
    assert_failed_with_no_record(trained, e, eid, before_jobs, before_cks)


@pytest.mark.parametrize("run", sorted(RUNS))
@pytest.mark.parametrize("source", ["meta", "index_read"])
def test_a_rights_change_during_the_existing_checkpoint_lookup_fails_the_job(
    trained, monkeypatch, tmp_path, run, source
):
    """Grok's probe: ``no_train`` set through the same store, in the same thread, inside ``try_get(Checkpoint)``
    (the reuse lookup, after every earlier read). ``index_read``: Codex's form, the index copy read as ``no_train``
    from then on (no index write can run here: the record step holds the index lock). The lookup runs first in the
    record step, so the full read after it sees the change."""
    meta = trained.platform.meta
    before_jobs, before_cks = {j.id for j in meta.find(TrainingJob)}, {c.id for c in meta.find(Checkpoint)}
    eid = first_episode(trained)
    real = meta.try_get
    wrote = []

    def try_get(cls, id):
        if cls is Checkpoint and not wrote:
            if source == "meta":
                cur = meta.get(Episode, eid)
                meta.update(Episode, eid, rights=cur.rights.model_copy(update={"restrictions": ("no_train",)}))
            else:
                read = Index.episode

                def episode(self, key):
                    got = read(self, key)
                    return (
                        got
                        if key != eid
                        else got.model_copy(
                            update={"rights": got.rights.model_copy(update={"restrictions": ("no_train",)})}
                        )
                    )

                monkeypatch.setattr(Index, "episode", episode)
            wrote.append(id)
        return real(cls, id)

    monkeypatch.setattr(meta, "try_get", try_get)
    with pytest.raises(cp.TrainingFailed, match="when the checkpoint was recorded") as e:
        train(trained, Compute(tmp_path / "jobs"), **RUNS[run])
    assert wrote
    monkeypatch.undo()
    assert_failed_with_no_record(trained, e, eid, before_jobs, before_cks)


@pytest.mark.parametrize("source", SOURCES)
def test_rights_revoked_for_the_whole_job_then_put_back_fail_the_job(trained, monkeypatch, tmp_path, source):
    """Codex's second case: restricted from submit to the end of the job, then put back exactly as it was, so every
    value read after the job matches the first read. The write markers moved, so the job fails."""
    meta = trained.platform.meta
    eid = first_episode(trained)
    if source == "index":  # a license to put back: the index's only rights label
        write_rights(trained, eid, "index", "internal")
    before_jobs, before_cks = {j.id for j in meta.find(TrainingJob)}, {c.id for c in meta.find(Checkpoint)}
    original = meta.get(Episode, eid).rights
    compute = Compute(tmp_path / "jobs")
    real_submit, real_wait = compute.submit, compute.wait
    states = []

    def submit(spec):
        write_rights(trained, eid, source, "no_train" if source == "meta" else "revoked")
        states.append("revoked")
        return real_submit(spec)

    def wait(cid, timeout=None):
        st = real_wait(cid, timeout=timeout)
        assert st.state == "succeeded"
        write_rights(trained, eid, source, "" if source == "meta" else "internal")
        states.append("put back")
        return st

    monkeypatch.setattr(compute, "submit", submit)
    monkeypatch.setattr(compute, "wait", wait)
    with pytest.raises(cp.TrainingFailed, match="rights") as e:
        train(trained, compute, seed=312, steps=10)
    assert states == ["revoked", "put back"]
    assert meta.get(Episode, eid).rights == original  # every value is back as it was
    assert_failed_with_no_record(trained, e, eid, before_jobs, before_cks)


@pytest.mark.parametrize("source", SOURCES)
def test_a_rights_write_inside_the_record_step_waits_until_the_record_is_stored(trained, monkeypatch, tmp_path, source):
    """A rights write tried at the moment the checkpoint row is inserted, after every check: it cannot land in
    between. The hook tries it without waiting (SQLite busy timeout 0, a non-blocking lock on the index's lock file),
    so the test needs no sleep: before the fix it landed, now it finds the lock held and lands after the commit."""
    meta = trained.platform.meta
    eid = first_episode(trained)
    impatient = SQLRecords(f"sqlite:///{meta.path}", {"timeout": 0})
    seen: list[str] = []

    def try_write() -> None:
        if source == "meta":
            ep = impatient.get(Episode, eid)
            try:
                impatient.update(Episode, eid, rights=ep.rights.model_copy(update={"restrictions": ("no_train",)}))
                seen.append("landed")
            except Exception as e:  # noqa: BLE001
                assert "locked" in str(e), e
                seen.append("blocked")
        else:
            with open(Path(trained.platform.home) / "index" / ".lock", "a") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    seen.append("blocked")
                    return
                fcntl.flock(f, fcntl.LOCK_UN)
            write_rights(trained, eid, "index", "revoked")
            seen.append("landed")

    def before(conn, cursor, statement, parameters, context, executemany):
        if not seen and statement.startswith("INSERT INTO records") and "checkpoint" in tuple(parameters or ()):
            try_write()

    event.listen(meta.engine, "before_cursor_execute", before)
    try:
        out = train(trained, Compute(tmp_path / "jobs"), seed=313, steps=10)
    finally:
        event.remove(meta.engine, "before_cursor_execute", before)
    assert seen == ["blocked"]
    assert out.job.status == "succeeded"
    assert meta.get(Checkpoint, out.checkpoint.id).training_job_id == out.job.id
    write_rights(trained, eid, source, "no_train" if source == "meta" else "revoked")  # now it lands: after the record


@pytest.mark.parametrize("run", sorted(RUNS))
def test_unchanged_rights_still_train_new_and_reused(trained, tmp_path, run):
    out = train(trained, Compute(tmp_path / "jobs"), **RUNS[run])
    assert out.job.status == "succeeded" and out.reused == (run == "reused")
    assert trained.platform.meta.get(Checkpoint, out.checkpoint.id).id == out.checkpoint.id


def test_a_write_to_an_episode_outside_the_revision_does_not_refuse(trained, monkeypatch, tmp_path):
    """The markers are per episode: rights written on data training does not use refuse nothing."""
    meta = trained.platform.meta
    used = {e.id for e in training_view(datasets(trained.platform), trained.revised.revision).episodes}
    other = Episode.model_validate(
        {**meta.get(Episode, first_episode(trained)).model_dump(), "id": new_id("ep"), "index": 99}
    )
    meta.put(other)
    assert other.id not in used
    compute = Compute(tmp_path / "jobs", on_wait=lambda: write_rights(trained, other.id, "meta", "no_train"))
    out = train(trained, compute, seed=314, steps=10)
    assert out.job.status == "succeeded"


def test_a_meta_store_without_row_versions_refuses_training(trained, monkeypatch, tmp_path):
    """Fail closed: a store that cannot tell whether a record was written since it was read cannot train."""
    monkeypatch.delattr(SQLBackedStore, "put_if_unmoved")
    with pytest.raises(cp.TrainingRefused, match="cannot tell whether rights were written"):
        train(trained, Compute(tmp_path / "jobs"), seed=315, steps=10)


# ---------------------------------------------------------------- the store step itself


def stores(tmp_path: Path):
    yield "sqlite", SQLiteStore(str(tmp_path / "m.sqlite"))
    yield "fake", FakeMetaStore()


@pytest.mark.parametrize("kind", ["sqlite", "fake"])
def test_put_if_unmoved_stores_nothing_when_any_row_moved(tmp_path, kind):
    from rplat.schema.examples import one_of_each

    meta = dict(stores(tmp_path))[kind]
    recs = one_of_each()
    ep = next(r for r in recs if isinstance(r, Episode))
    ck = next(r for r in recs if isinstance(r, Checkpoint))
    for r in recs:
        if not isinstance(r, Checkpoint):
            meta.put(r)
    _, v = meta.get_versioned(Episode, ep.id)
    expect = {("episode", ep.id): v, ("episode", new_id("ep")): None}
    meta.update(Episode, ep.id, rights=ep.rights.model_copy(update={"restrictions": ("no_train",)}))
    meta.update(Episode, ep.id, rights=ep.rights)  # put back: the value matches, the version does not
    with pytest.raises(StaleVersion, match=ep.id):
        meta.put_if_unmoved(ck, expect)
    assert meta.try_get(Checkpoint, ck.id) is None
    with pytest.raises(StaleVersion, match=ep.id):
        meta.put_if_unmoved(None, expect)
    _, v2 = meta.get_versioned(Episode, ep.id)
    assert meta.put_if_unmoved(ck, {**expect, ("episode", ep.id): v2}) == ck
    assert meta.get(Checkpoint, ck.id) == ck
    assert meta.put_if_unmoved(ck, {}) == ck  # the same record again: nothing changes
    with pytest.raises(ValueError, match="already stored"):  # never a merge, even of a mutable record
        meta.put_if_unmoved(ck.model_copy(update={"metrics": {"x": 1.0}}), {})
