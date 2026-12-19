"""PR 35 round 1 findings, one test or more each. Every one was red at 6269451.

1. A failed twin job's cleanup deleted the artifact a successful twin had just committed (check, then delete).
2. Cancel and timeout returned once the job's first process exited; a child ignoring SIGTERM kept running.
3. A job outlived the process that submitted it when that process was killed (SIGTERM, SIGKILL).
4. ``rplat train --member <malformed>`` crashed with a traceback after the export, instead of exit 2 before it.
5. ``pytest tests/station tests/improve`` did not collect (two modules named ``conftest``).
"""

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest
import yaml
from a10_kit import recipe, recipe_dict
from typer.testing import CliRunner

from rplat import slots
from rplat.adapters.compute import local
from rplat.cli import build_app
from rplat.improve.checkpoint import TrainingRefused, open_checkpoint, train_checkpoint
from rplat.schema import Checkpoint, TrainingJob
from rplat.slots import JobSpec

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- 1. never delete what another job may hold


def test_a_failed_twins_cleanup_never_deletes_the_artifact_a_successful_twin_committed(trained, monkeypatch):
    """Two jobs train the same bytes. The failing one pauses at the start of its cleanup (on the old code: right
    after its reference check found no checkpoint, before its delete). The other commits its checkpoint in that
    gap. Released, the failing job must not take the bytes away."""
    meta, blob = trained.platform.meta, trained.platform.blob
    # the checkpoint record's one write is ``put_if_unmoved`` (round 3: under the rights locks)
    real_put, real_find, real_update, real_delete = meta.put_if_unmoved, meta.find, meta.update, blob.delete
    paused, release = threading.Event(), threading.Event()
    deleted, failed = [], {}

    def failing():
        return threading.current_thread().name == "failing-twin"

    def pause_once():
        if failing() and not paused.is_set():
            paused.set()
            assert release.wait(120)

    def put(rec, expect):
        if isinstance(rec, Checkpoint) and failing():
            raise OSError("checkpoint record not stored")
        return real_put(rec, expect)

    def find(cls, **filters):
        out = real_find(cls, **filters)
        if cls is Checkpoint and "artifact_key" in filters:
            pause_once()  # the old gap: references checked, the delete next
        return out

    def update(cls, id, **fields):
        if cls is TrainingJob and fields.get("status") == "failed":
            pause_once()  # the first step of the cleanup today
        return real_update(cls, id, **fields)

    def delete(key):
        if failing():
            deleted.append(key)
        return real_delete(key)

    monkeypatch.setattr(meta, "put_if_unmoved", put)
    monkeypatch.setattr(meta, "find", find)
    monkeypatch.setattr(meta, "update", update)
    monkeypatch.setattr(blob, "delete", delete)

    def train():
        return train_checkpoint(
            trained.platform, revision_id=trained.revised.revision.id, recipe=recipe(seed=99), member_id=trained.member
        )

    def run_failing():
        try:
            train()
        except BaseException as e:  # noqa: BLE001
            failed["e"] = e

    t = threading.Thread(target=run_failing, name="failing-twin")
    t.start()
    try:
        assert paused.wait(120), "the failing twin never reached its cleanup"
        ok = train()
        assert ok.job.status == "succeeded"
    finally:
        release.set()
        t.join(120)
    monkeypatch.undo()
    assert isinstance(failed.get("e"), OSError), failed
    key = ok.checkpoint.artifact_key
    assert deleted == []
    assert blob.exists(key)
    assert open_checkpoint(meta, blob, ok.checkpoint.id).policy.artifact_sha256 == ok.artifact_sha256
    assert list((trained.platform.home / "work" / "training").iterdir()) == []  # its own staging is gone


def test_a_rights_restriction_stored_while_frames_are_read_refuses_the_export(trained, monkeypatch):
    """Round 1 Grok pass: rights were read once, before the frames. A restriction stored while an episode's frames
    were read was exported and trained on (a validity flag at the same moment was refused)."""
    from rplat.data.loader import TrainingView
    from rplat.schema import Episode

    meta = trained.platform.meta
    real = TrainingView.episode_frames
    hit = []

    def restrict_at_read(view, ep):
        if not hit:
            cur = meta.get(Episode, ep.id)
            meta.update(Episode, ep.id, rights=cur.rights.model_copy(update={"restrictions": ("no_train",)}))
            hit.append(ep.id)
        return real(view, ep)

    monkeypatch.setattr(TrainingView, "episode_frames", restrict_at_read)
    cks, jobs = len(meta.find(Checkpoint)), len(meta.find(TrainingJob))
    with pytest.raises(TrainingRefused, match="rights restrictions"):
        train_checkpoint(
            trained.platform, revision_id=trained.revised.revision.id, recipe=recipe(seed=21), member_id=trained.member
        )
    assert hit and len(meta.find(Checkpoint)) == cks and len(meta.find(TrainingJob)) == jobs
    assert list((trained.platform.home / "work" / "training").iterdir()) == []


# ---------------------------------------------------------------- 2. a job is over only when its group is gone


def _spawning_job(tmp_path, *, parent_sleep: float = 60.0):
    """A job whose first process starts a child that ignores SIGTERM and writes a heartbeat."""
    pidfile, beat = tmp_path / "child.pid", tmp_path / "beat"
    child = (
        "import signal,time,pathlib;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        f"p=pathlib.Path({str(beat)!r});\n"
        "while True:\n p.write_text(str(time.monotonic_ns()));time.sleep(0.02)"
    )
    parent = (
        f"import subprocess,sys,time,pathlib;p=subprocess.Popen([sys.executable,'-c',{child!r}]);"
        f"pathlib.Path({str(pidfile)!r}).write_text(str(p.pid));time.sleep({parent_sleep})"
    )
    return (sys.executable, "-c", parent), pidfile, beat


def _wait_for(path: Path, seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not (path.exists() and path.read_text()) and time.monotonic() < end:
        time.sleep(0.01)
    assert path.exists(), f"{path} never written"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def _gone_within(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.02)
    return not _alive(pid)


@pytest.mark.parametrize("how", ["cancel", "timeout", "exits_leaving_it"])
def test_a_child_that_ignores_sigterm_is_gone_before_the_job_reports_an_end(tmp_path, how):
    cmd, pidfile, beat = _spawning_job(tmp_path, parent_sleep=0.3 if how == "exits_leaving_it" else 60.0)
    c = slots.create("compute", "local", root=tmp_path / "jobs")
    jid = c.submit(JobSpec(name="t", command=cmd, max_cost_usd=0.0, max_seconds=1.0 if how == "timeout" else 60.0))
    child = None
    try:
        _wait_for(pidfile)
        child = int(pidfile.read_text())
        _wait_for(beat)  # the child runs, its SIGTERM ignored
        st = c.cancel(jid) if how == "cancel" else c.wait(jid, timeout=30)
        assert st.done
        assert not _alive(child), f"{how}: job reported {st.state} ({st.detail}) with its child alive"
        before = beat.read_text()
        time.sleep(0.15)
        assert beat.read_text() == before
        want = {
            "cancel": ("cancelled", "process group stopped"),
            "timeout": ("failed", "timed out"),
            "exits_leaving_it": ("failed", "processes it started were still running"),
        }[how]
        assert st.state == want[0] and want[1] in st.detail, st
        assert jid not in c.active()
    finally:
        if child is not None and _alive(child):
            os.kill(child, signal.SIGKILL)
        c.stop_all()


def test_a_finished_job_keeps_its_exit_status_and_a_clean_one_still_succeeds(tmp_path):
    c = slots.create("compute", "local", root=tmp_path / "jobs")
    ok = c.wait(c.submit(JobSpec(name="t", command=("sh", "-c", "exit 0"), max_cost_usd=0.0, max_seconds=30.0)))
    sig = c.wait(
        c.submit(
            JobSpec(
                name="t",
                command=(sys.executable, "-c", "import os;os.kill(os.getpid(),9)"),
                max_cost_usd=0.0,
                max_seconds=30.0,
            )
        )
    )
    assert (ok.state, ok.detail) == ("succeeded", "exit status 0")
    assert (sig.state, sig.detail) == ("failed", "killed by signal 9")


# ---------------------------------------------------------------- 3. the owner dies: its jobs go with it


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_jobs_do_not_outlive_the_process_that_submitted_them(tmp_path, sig):
    cmd, pidfile, beat = _spawning_job(tmp_path)
    owner = tmp_path / "owner.py"
    owner.write_text(
        textwrap.dedent(f"""
        import time
        from rplat.adapters.compute.local import LocalCompute
        from rplat.slots import JobSpec
        c = LocalCompute(root={str(tmp_path / "jobs")!r})
        c.submit(JobSpec(name="t", command={cmd!r}, max_cost_usd=0.0, max_seconds=120.0))
        time.sleep(120)
    """)
    )
    proc = subprocess.Popen([sys.executable, str(owner)])
    child = None
    try:
        _wait_for(pidfile, 20)
        child = int(pidfile.read_text())
        os.kill(proc.pid, sig)
        proc.wait(10)
        assert _gone_within(child, local.GRACE_S + 5.0), f"owner killed by {sig!r}: its job's child still runs"
    finally:
        if proc.poll() is None:
            proc.kill()
        if child is not None and _alive(child):
            os.kill(child, signal.SIGKILL)


# ---------------------------------------------------------------- 4. refuse before work


@pytest.mark.parametrize("member", ["bob", "mem_", "ck_0000000000000000", ""])
def test_rplat_train_refuses_a_malformed_member_before_any_export(trained, tmp_path, monkeypatch, member):
    monkeypatch.setenv("RPLAT_HOME", str(trained.platform.home))
    f = tmp_path / "bc.yaml"
    f.write_text(yaml.safe_dump(recipe_dict(seed=5)))
    jobs = len(trained.platform.meta.find(TrainingJob))
    exported = []
    import rplat.improve.checkpoint as ckm

    monkeypatch.setattr(
        ckm,
        "export_view",
        lambda *a, **k: (
            exported.append(1) or (_ for _ in ()).throw(AssertionError("exported before the member was checked"))
        ),
    )
    r = CliRunner().invoke(
        build_app(), ["train", "--revision", trained.revised.revision.id, "--recipe", str(f), "--member", member]
    )
    assert r.exit_code == 2, r.output
    assert "member" in r.output and "not a member id" in r.output and "Traceback" not in r.output
    assert exported == [] and len(trained.platform.meta.find(TrainingJob)) == jobs


@pytest.mark.parametrize(
    "over, why",
    [
        ({"member_id": "bob"}, "not a member id"),
        ({"revision_id": "rev-1"}, "not a dataset revision id"),
        ({"recipe": {"name": "x"}}, "not a TrainRecipe"),
        ({"raw_dir": "/no/such/dir"}, "not a directory"),
        ({"wait_slack_s": float("nan")}, "wait_slack_s"),
    ],
)
def test_train_checkpoint_checks_every_argument_before_it_reads_anything(trained, monkeypatch, over, why):
    import rplat.improve.checkpoint as ckm

    def no(*a, **k):
        raise AssertionError("read before the arguments were checked")

    monkeypatch.setattr(ckm, "export_view", no)
    monkeypatch.setattr("rplat.data.revision.Datasets.from_platform", no)
    kw = {"revision_id": trained.revised.revision.id, "recipe": recipe(), "member_id": trained.member, **over}
    with pytest.raises(TrainingRefused, match=why):
        train_checkpoint(trained.platform, **kw)


def test_rplat_train_refuses_an_index_that_is_not_a_directory(trained, tmp_path, monkeypatch):
    monkeypatch.setenv("RPLAT_HOME", str(trained.platform.home))
    f = tmp_path / "bc.yaml"
    f.write_text(yaml.safe_dump(recipe_dict()))
    r = CliRunner().invoke(
        build_app(),
        [
            "train",
            "--revision",
            trained.revised.revision.id,
            "--recipe",
            str(f),
            "--member",
            trained.member,
            "--index",
            str(tmp_path / "nope"),
        ],
    )
    assert r.exit_code == 2 and "is not a directory" in r.output
    assert not (tmp_path / "nope").exists()


# ---------------------------------------------------------------- 5. tests/improve collects next to tests/station


@pytest.mark.parametrize("dirs", [("tests/station", "tests/improve"), ("tests/station", "tests/lessons/checkpoint")])
def test_improve_and_checkpoint_lessons_collect_next_to_station(dirs):
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "--co", "-q", "-p", "no:cacheprovider", *dirs],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
