"""The real paid compute adapters (hf_jobs, skypilot), offline, against stand-ins for the vendor clients.

No network, no vendor package: each adapter gets a small stand-in client with the methods it calls. What is proven:
the price comes from the provider's table, a job over its cap starts nothing, the provider-side limit keeps the charge
inside the cap, an unknown provider state counts as billing, resources() is provider truth, the token never leaves
its one place, and the adapters are listed unavailable (naming the package) where the vendor package is missing.
"""
import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rplat import slots
from rplat.adapters.compute import hf_jobs, skypilot
from rplat.adapters.compute._paid import CHECKPOINT_ENV, tracking_problems
from rplat.adapters.compute.hf_jobs import HFJobs
from rplat.adapters.compute.skypilot import SkyPilot
from rplat.slots import AuthError, JobSpec, OverBudget

TOKEN = "hf_canary_token_0123456789"
T0 = 1_000_000.0


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def job(cmd=("python", "train.py"), cap=10.0, seconds=600.0, **kw):
    return JobSpec(name="t", command=tuple(cmd), max_cost_usd=cap, max_seconds=seconds, **kw)


def write(d: Path, **files):
    d.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (d / k).write_bytes(v)
    return d


@pytest.fixture(autouse=True)
def _no_ambient_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)


# ======================================================================== Hugging Face Jobs


class NotFound(Exception):
    response = SimpleNamespace(status_code=404)


def hw(name, price, label="minute", availability="available"):
    return SimpleNamespace(name=name, unit_cost_usd=price, unit_label=label, availability=availability)


class FakeHf:
    """The calls hf_jobs makes on HfApi, with jobs, a hardware table and a dataset repo kept in memory."""

    def __init__(self, clock):
        self.clock = clock
        self.hardware = [hw("cpu-basic", 0.001), hw("t4-small", 0.01), hw("l4x1", 0.8, "hour"),
                         hw("weird-unit", 0.5, "fortnight"), hw("nan-price", float("nan")), hw("zero", 0),
                         hw("no-price", None), hw("sold-out", 0.2, availability="not_available"),
                         hw("no-availability", 0.2, availability=None)]
        self.jobs = {}
        self.calls = []
        self.files = {}
        self.fail_run = None
        self.log_lines = ["step 1", "step 2"]

    def of(self, method):
        return [kw for m, kw in self.calls if m == method]

    def list_jobs_hardware(self):
        return list(self.hardware)

    def run_job(self, **kw):
        self.calls.append(("run_job", kw))
        if self.fail_run:
            raise self.fail_run
        jid = f"job-{len(self.jobs) + 1}"
        self.jobs[jid] = SimpleNamespace(id=jid, labels=dict(kw["labels"]), flavor=kw["flavor"],
                                         created_at=self.clock(), status=SimpleNamespace(stage="RUNNING", message=None))
        return self.jobs[jid]

    def foreign(self, jid="theirs-1", stage="RUNNING", labels=None):
        self.jobs[jid] = SimpleNamespace(id=jid, labels=labels or {}, flavor="t4-small", created_at=self.clock(),
                                         status=SimpleNamespace(stage=stage, message=None))

    def stage(self, jid, stage, message=None, finished_at=None):
        self.jobs[jid].status = SimpleNamespace(stage=stage, message=message)
        if finished_at is not None:
            self.jobs[jid].finished_at = finished_at

    def inspect_job(self, job_id):
        if job_id not in self.jobs:
            raise NotFound(job_id)
        return self.jobs[job_id]

    def cancel_job(self, job_id):
        self.calls.append(("cancel_job", {"job_id": job_id}))
        self.stage(job_id, "CANCELED")

    def list_jobs(self):
        return list(self.jobs.values())

    def fetch_job_logs(self, job_id):
        return iter(self.log_lines)

    def create_repo(self, **kw):
        self.calls.append(("create_repo", kw))

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type):
        self.calls.append(("upload_file", {"path_in_repo": path_in_repo, "repo_id": repo_id}))
        self.files[(repo_id, path_in_repo)] = Path(path_or_fileobj).read_bytes()

    def list_repo_files(self, repo_id, repo_type=None):
        return [p for (r, p) in self.files if r == repo_id]

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(self.files[(repo_id, filename)])
        return str(dst)

    def delete_folder(self, **kw):
        self.calls.append(("delete_folder", kw))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def hf(clock):
    return FakeHf(clock)


def hfj(hf, clock, **kw):
    return HFJobs(hf, clock=clock, token=kw.pop("token", TOKEN), **kw)


def test_hf_estimate_is_the_providers_price_times_the_duration_in_its_unit(hf, clock):
    a = hfj(hf, clock)
    est = a.estimate(job(gpu="t4-small", seconds=90))  # 90 s is 2 whole minutes at 0.01 USD per minute
    assert est.basis == "estimate" and est.usd == pytest.approx(0.02)
    assert "t4-small" in est.detail and "minute" in est.detail and "0.01" in est.detail
    assert a.estimate(job(gpu="l4x1", seconds=1)).usd == pytest.approx(0.8)  # one whole hour
    assert a.estimate(job(seconds=60)).usd == pytest.approx(0.001)  # no gpu named: the CPU default


@pytest.mark.parametrize("gpu, why", [("no-such-gpu", "no machine"), ("weird-unit", "unknown unit"),
                                      ("nan-price", "no usable price"), ("zero", "no usable price"),
                                      ("no-price", "no usable price"), ("sold-out", "not available"),
                                      ("no-availability", "not available")])
def test_hf_estimate_refuses_what_it_cannot_price(hf, clock, gpu, why):
    with pytest.raises(ValueError, match=why) as e:
        hfj(hf, clock).estimate(job(gpu=gpu))
    assert gpu in str(e.value)


@pytest.mark.parametrize("bad", [dict(cmd=()), dict(cmd=("a", "")), dict(seconds=float("nan")), dict(seconds=0),
                                 dict(seconds=float("inf")), dict(cap=-1.0), dict(cap=float("nan")),
                                 dict(workdir="/tmp/x"), dict(gpu="  "), dict(env={"RPLAT_X": "1"}),
                                 dict(env={"A": 1})])
def test_hf_refuses_a_job_that_is_blank_unbounded_or_ambiguous(hf, clock, bad):
    with pytest.raises(ValueError):
        hfj(hf, clock).submit(job(**bad))
    assert hf.of("run_job") == []


def test_hf_over_its_cap_nothing_starts(hf, clock):
    a = hfj(hf, clock)
    with pytest.raises(OverBudget):
        a.submit(job(gpu="t4-small", seconds=3600, cap=0.5))  # 60 minutes is 0.6 USD
    with pytest.raises(OverBudget):
        a.submit(job(gpu="t4-small", seconds=60, cap=0.0))
    assert hf.calls == [] or hf.of("run_job") == []
    assert a.active() == ()


@pytest.mark.parametrize("seconds, cap", [(120, 0.02), (59.5, 0.01), (3600, 0.6), (1, 0.01), (7200, 5.0)])
def test_hf_the_provider_timeout_never_lets_the_charge_pass_the_cap(hf, clock, seconds, cap):
    a = hfj(hf, clock)
    a.submit(job(gpu="t4-small", seconds=seconds, cap=cap))
    kw = hf.of("run_job")[0]
    assert isinstance(kw["timeout"], int) and 1 <= kw["timeout"] <= math.ceil(seconds)
    assert 0.01 * math.ceil(kw["timeout"] / 60) <= cap  # whole minutes at the provider's price
    assert kw["flavor"] == "t4-small" and kw["labels"]["rplat"] == "1"


def test_hf_a_cap_a_float_rounding_away_from_the_estimate_is_refused_not_stretched(hf, clock):
    hf.hardware.append(hw("tenth", 0.1))
    a = hfj(hf, clock)
    assert a.submit(job(gpu="tenth", seconds=120, cap=0.3))  # 2 minutes is 0.2
    with pytest.raises(OverBudget):
        a.submit(job(gpu="tenth", seconds=180, cap=0.3))  # 0.1 * 3 is 0.30000000000000004 in floats: over
    assert len(hf.of("run_job")) == 1


@pytest.mark.parametrize("stage, state", [("RUNNING", "running"), ("COMPLETED", "succeeded"), ("ERROR", "failed"),
                                          ("CANCELED", "cancelled"), ("DELETED", "cancelled"),
                                          ("PENDING", "queued")])
def test_hf_status_maps_the_provider_stage(hf, clock, stage, state):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small"))
    hf.stage(jid, stage, message="why")
    st = a.status(jid)
    assert st.state == state and stage in st.detail and "why" in st.detail
    assert st.done == (state in ("succeeded", "failed", "cancelled"))


def test_hf_an_unknown_provider_state_stays_running_and_billing(hf, clock):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small"))
    hf.stage(jid, "SUSPENDED_FOR_REVIEW")
    st = a.status(jid)
    assert st.state == "running" and not st.done and "SUSPENDED_FOR_REVIEW" in st.detail
    assert jid in a.active()
    (r,) = a.resources()
    assert r.state == "running" and r.billing and "SUSPENDED_FOR_REVIEW" in r.detail


def test_hf_cost_is_an_upper_bound_from_the_observed_times_and_the_price(hf, clock):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small", seconds=120, cap=1.0))
    clock.t += 61
    st = a.status(jid)
    assert st.cost_usd == pytest.approx(0.02) and "upper bound" in st.detail  # 61 s is 2 started minutes
    clock.t += 5000  # nobody looked for a long time: the provider timeout (120 s) is the most it can have run
    assert a.status(jid).cost_usd == pytest.approx(0.02)
    hf.stage(jid, "COMPLETED", finished_at=T0 + 30)
    assert a.status(jid).cost_usd == pytest.approx(0.01)


def test_hf_cancel_stops_it_and_a_finished_job_stays_as_it_ended(hf, clock):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small"))
    assert a.cancel(jid).state == "cancelled"
    assert [kw["job_id"] for kw in hf.of("cancel_job")] == [jid]
    assert a.cancel(jid).state == "cancelled" and len(hf.of("cancel_job")) == 1
    done = a.submit(job(gpu="t4-small"))
    hf.stage(done, "COMPLETED")
    assert a.cancel(done).state == "succeeded" and len(hf.of("cancel_job")) == 1
    assert a.active() == ()


def test_hf_unknown_and_foreign_jobs_are_key_errors_and_never_touched(hf, clock):
    a = hfj(hf, clock)
    hf.foreign("theirs-1")
    for call in (a.status, a.cancel, a.logs, a.dropped, a.terminate):
        with pytest.raises(KeyError):
            call("no-such-job")
        with pytest.raises(KeyError):
            call("theirs-1")
    assert hf.of("cancel_job") == []


def test_hf_resources_is_provider_truth_for_labelled_jobs_only(hf, clock):
    a = hfj(hf, clock)
    mine = a.submit(job(gpu="t4-small"))
    ended = a.submit(job(gpu="t4-small"))
    hf.stage(ended, "COMPLETED", finished_at=T0 + 10)
    hf.foreign("theirs-1")
    rs = {r.id: r for r in a.resources()}
    assert set(rs) == {mine, ended}
    assert rs[mine].state == "running" and rs[mine].usd_per_hour == pytest.approx(0.6)
    assert rs[ended].state == "stopped" and rs[ended].stopped_at == T0 + 10
    other = HFJobs(hf, clock=clock, token=TOKEN)  # a process that forgot its jobs still finds them
    assert {r.id for r in other.resources()} == {mine, ended}
    assert other.active() == (mine,)
    assert other.status(mine).state == "running"


def test_hf_terminate_asks_the_provider_to_cancel(hf, clock):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small"))
    a.terminate(jid)
    assert [kw["job_id"] for kw in hf.of("cancel_job")] == [jid]
    assert a.resources()[0].state == "stopped"
    a.terminate(jid)  # already over: nothing more to ask
    assert len(hf.of("cancel_job")) == 1


def test_hf_dropped_is_false_for_a_plain_command_failure(hf, clock):
    a = hfj(hf, clock)
    jid = a.submit(job(gpu="t4-small"))
    hf.stage(jid, "ERROR", message="exit code 1")
    assert a.status(jid).state == "failed" and a.dropped(jid) is False


def test_hf_the_token_is_only_ever_a_job_secret(hf, clock):
    a = hfj(hf, clock, mirror_repo="me/ckpt")
    jid = a.submit(job(("python", "train.py"), env={"LR": "0.1"}, gpu="t4-small"))
    (kw,) = hf.of("run_job")
    assert kw["secrets"] == {"HF_TOKEN": TOKEN}
    assert TOKEN not in repr({k: v for k, v in kw.items() if k != "secrets"})
    assert TOKEN not in repr([c for c in hf.calls if c[0] != "run_job"])
    hf.log_lines = [f"auth with {TOKEN} ok", "done"]
    assert TOKEN not in a.logs(jid) and "done" in a.logs(jid)
    hf.stage(jid, "ERROR", message=f"bad token {TOKEN}")
    assert TOKEN not in a.status(jid).detail
    assert TOKEN not in repr(a.resources())
    hf.fail_run = RuntimeError(f"401 for token {TOKEN}")
    with pytest.raises(RuntimeError) as e:
        a.submit(job(gpu="t4-small"))
    assert TOKEN not in str(e.value) and TOKEN not in repr(e.value)
    plain = hfj(hf, clock)  # without a mirror the job carries no secret at all
    hf.fail_run = None
    plain.submit(job(gpu="t4-small"))
    assert "secrets" not in hf.of("run_job")[-1]


def test_hf_the_token_comes_from_the_environment_when_not_given(monkeypatch, hf, clock):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    a = HFJobs(hf, clock=clock, mirror_repo="me/ckpt")
    a.submit(job(gpu="t4-small"))
    assert hf.of("run_job")[0]["secrets"] == {"HF_TOKEN": TOKEN}
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(AuthError):
        HFJobs(hf, clock=clock, mirror_repo="me/ckpt").submit(job(gpu="t4-small"))
    with pytest.raises(AuthError):
        HFJobs().estimate(job())  # no client given and no token: refused before any import or call


def test_hf_the_wrapped_command_runs_the_users_command_and_labels_the_checkpoint_path(hf, clock):
    a = hfj(hf, clock, mirror_repo="me/ckpt", mirror_interval_s=30)
    a.submit(job(("python", "train.py", "--lr", "0.1"), gpu="t4-small"))
    (kw,) = hf.of("run_job")
    assert kw["command"][:2] == ["sh", "-c"] and kw["command"][2] == hf_jobs.WRAPPER
    assert kw["command"][4:] == ["python", "train.py", "--lr", "0.1"]
    env = kw["env"]
    assert env[CHECKPOINT_ENV] == hf_jobs.CKPT_DIR and env["RPLAT_MIRROR_REPO"] == "me/ckpt"
    assert env["RPLAT_MIRROR_PATH"] == "rplat/" + kw["labels"]["rplat_ckpt"] and env["RPLAT_MIRROR_INTERVAL"] == "30"
    assert hf.of("create_repo")[0]["private"] is True


def test_hf_resume_needs_a_mirror_and_uploads_only_finished_files_before_the_job(tmp_path, hf, clock):
    src = write(tmp_path / "src", **{"a.pt": b"A", ".b.pt.part": b"half"})
    (src / "sub").mkdir()
    with pytest.raises(ValueError, match="mirror_repo"):
        hfj(hf, clock).submit_resumable(job(gpu="t4-small"), src)
    with pytest.raises(ValueError, match="not a directory"):
        hfj(hf, clock, mirror_repo="me/ckpt").submit_resumable(job(gpu="t4-small"), tmp_path / "nope")
    assert hf.calls == []
    a = hfj(hf, clock, mirror_repo="me/ckpt")
    a.submit_resumable(job(gpu="t4-small"), src)
    (kw,) = hf.of("run_job")
    path = kw["env"]["RPLAT_MIRROR_PATH"]
    assert [m for m, _ in hf.calls].index("upload_file") < [m for m, _ in hf.calls].index("run_job")
    assert hf.files == {("me/ckpt", f"{path}/a.pt"): b"A"} and kw["env"]["RPLAT_RESTORE_COUNT"] == "1"


def test_hf_a_job_that_does_not_start_leaves_no_resume_files_behind(tmp_path, hf, clock):
    src = write(tmp_path / "src", **{"a.pt": b"A"})
    hf.fail_run = RuntimeError("no capacity")
    with pytest.raises(RuntimeError, match="no capacity"):
        hfj(hf, clock, mirror_repo="me/ckpt").submit_resumable(job(gpu="t4-small"), src)
    assert hf.of("delete_folder")[0]["path_in_repo"].startswith("rplat/")


def test_hf_pull_copies_only_this_jobs_finished_files(tmp_path, hf, clock):
    a = hfj(hf, clock, mirror_repo="me/ckpt")
    jid = a.submit(job(gpu="t4-small"))
    path = hf.of("run_job")[0]["env"]["RPLAT_MIRROR_PATH"]
    hf.files.update({("me/ckpt", f"{path}/c1"): b"1", ("me/ckpt", f"{path}/.c2.part"): b"x",
                     ("me/ckpt", f"{path}/sub/c3"): b"3", ("me/ckpt", "rplat/other/c9"): b"9",
                     ("elsewhere/repo", f"{path}/c8"): b"8"})
    assert a.pull_checkpoints(jid, tmp_path / "out") == ["c1"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["c1"]
    fresh = HFJobs(hf, clock=clock, token=TOKEN, mirror_repo="me/ckpt")  # the path is in the job's labels
    assert fresh.pull_checkpoints(jid, tmp_path / "out2") == ["c1"]
    assert hfj(hf, clock).pull_checkpoints(jid, tmp_path / "out3") == []  # no mirror configured: nothing mirrored
    with pytest.raises(KeyError):
        a.pull_checkpoints("no-such-job", tmp_path / "x")


def _stub_hub(root: Path) -> dict:
    """A huggingface_hub that keeps its 'repo' in a local directory, and the environment to run the wrapper with."""
    pkg = root / "stub" / "huggingface_hub"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "import os, shutil\nfrom pathlib import Path\n"
        "class HfApi:\n"
        "    def __init__(self, *a, **k): self.root = Path(os.environ['STUB_REPO'])\n"
        "    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None):\n"
        "        dst = self.root / path_in_repo; dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        shutil.copyfile(path_or_fileobj, dst)\n"
        "    def list_repo_files(self, repo, repo_type=None):\n"
        "        return [str(p.relative_to(self.root)) for p in self.root.rglob('*') if p.is_file()]\n"
        "    def hf_hub_download(self, repo, filename, repo_type=None, local_dir=None):\n"
        "        dst = Path(local_dir) / filename; dst.parent.mkdir(parents=True, exist_ok=True)\n"
        "        shutil.copyfile(self.root / filename, dst); return str(dst)\n")
    bin_ = root / "bin"
    bin_.mkdir()
    (bin_ / "python3").symlink_to(sys.executable)
    return {"PATH": f"{bin_}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(root / "stub"),
            "STUB_REPO": str(root / "repo"), "RPLAT_MIRROR_REPO": "me/ckpt", "RPLAT_MIRROR_PATH": "rplat/k1",
            "RPLAT_MIRROR_INTERVAL": "1000"}


def _wrapper(env, ckpt, restore, *cmd):
    env = {**env, "RPLAT_CHECKPOINT_DIR": str(ckpt), "RPLAT_RESTORE_COUNT": str(restore)}
    return subprocess.run(["sh", "-c", hf_jobs.WRAPPER, "rplat-job", *cmd], env=env, capture_output=True, text=True,
                          timeout=60)


def test_hf_the_wrapper_mirrors_finished_files_and_restores_them_before_the_command(tmp_path):
    env = _stub_hub(tmp_path)
    r = _wrapper(env, tmp_path / "c1", 0, "sh", "-c",
                 'echo half > "$RPLAT_CHECKPOINT_DIR/.tmp"; echo two > "$RPLAT_CHECKPOINT_DIR/a.pt"; exit 3')
    assert r.returncode == 3, r.stderr  # the command's own exit status is the job's
    assert sorted(p.name for p in (tmp_path / "repo" / "rplat" / "k1").iterdir()) == ["a.pt"]
    r = _wrapper(env, tmp_path / "c2", 1, "sh", "-c", 'cat "$RPLAT_CHECKPOINT_DIR/a.pt"')
    assert r.returncode == 0 and r.stdout.strip() == "two", r.stderr
    r = _wrapper(env, tmp_path / "c3", 2, "sh", "-c", "echo should-not-run")  # fewer files than promised
    assert r.returncode == 97 and "should-not-run" not in r.stdout


def test_hf_the_wrapper_and_its_helpers_are_valid_code():
    assert subprocess.run(["sh", "-n"], input=hf_jobs.WRAPPER, text=True, capture_output=True).returncode == 0
    compile(hf_jobs._PUSH_PY, "push", "exec")
    compile(hf_jobs._RESTORE_PY, "restore", "exec")
    compile(hf_jobs._VERIFY_PY, "verify", "exec")
    assert "'" not in hf_jobs._PUSH_PY + hf_jobs._RESTORE_PY + hf_jobs._VERIFY_PY


def test_hf_is_listed_unavailable_naming_what_is_missing(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "huggingface_hub" else real(n, *a))
    ok, why = HFJobs.available()
    assert not ok and why == "missing package huggingface_hub"
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "huggingface_hub" else real(n, *a))
    ok, why = HFJobs.available()
    assert not ok and why == "missing env HF_TOKEN"
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    assert HFJobs.available() == (True, "")


def test_hf_manifest_and_tracking(hf, clock):
    m = HFJobs.manifest()
    assert (m.slot, m.name) == ("compute", "hf_jobs") and m.capabilities == {"paid", "gpu"} and not m.fake
    assert m.requires == ("pkg:huggingface_hub", "env:HF_TOKEN") and m.blocks and m.summary
    assert slots.adapters("compute")["hf_jobs"] is HFJobs
    assert tracking_problems(hfj(hf, clock)) == []


# ======================================================================== SkyPilot


class FakeSky:
    """The SkyPilot calls skypilot.py makes: async request ids, clusters with a job queue and files, a catalog."""

    def __init__(self):
        self.clusters = {"other-cluster": {"status": "UP", "jobs": [], "files": {}, "log": ""}}
        self.catalog = {"A100": [SimpleNamespace(cloud="RunPod", accelerator_count=1, price=1.2),
                                 SimpleNamespace(cloud="AWS", accelerator_count=1, price=3.0),
                                 SimpleNamespace(cloud="RunPod", accelerator_count=8, price=9.0)],
                        "H100": [SimpleNamespace(cloud="RunPod", accelerator_count=1, price=float("nan")),
                                 SimpleNamespace(cloud="RunPod", accelerator_count=1, price=None)]}
        self.calls = []
        self.results = {}
        self.fail_launch = None
        self.partial_cluster = False
        self.Task = self._task()
        self.Resources = lambda **kw: SimpleNamespace(**kw)

    def _task(self):
        class Task:
            def __init__(self, run=None, envs=None):
                self.run, self.envs, self.file_mounts, self.resources = run, envs, None, None

            def set_file_mounts(self, m):
                self.file_mounts = m

            def set_resources(self, r):
                self.resources = r
        return Task

    def of(self, method):
        return [kw for m, kw in self.calls if m == method]

    def _req(self, value):
        rid = f"req-{len(self.results) + 1}"
        self.results[rid] = value
        return rid

    def get(self, rid):
        return self.results[rid]

    def launch(self, task, cluster_name, down, idle_minutes_to_autostop):
        mounts = {dst: sorted(os.listdir(src)) for dst, src in (task.file_mounts or {}).items()}
        self.calls.append(("launch", {"task": task, "cluster_name": cluster_name, "down": down,
                                      "idle": idle_minutes_to_autostop, "mounts": mounts}))
        if self.partial_cluster or not self.fail_launch:
            self.clusters[cluster_name] = {"status": "UP", "jobs": [{"job_id": 1, "status": "RUNNING"}],
                                           "files": {}, "log": ""}
        if self.fail_launch:
            raise self.fail_launch
        return self._req((1, "handle"))

    def status(self, cluster_names=None):
        rows = [{"name": n, "status": c["status"]} for n, c in self.clusters.items()
                if cluster_names is None or n in cluster_names]
        return self._req(rows)

    def queue(self, name):
        return self._req(list(self.clusters[name]["jobs"]))

    def down(self, name):
        self.calls.append(("down", {"name": name}))
        del self.clusters[name]
        return self._req(None)

    def list_accelerators(self, name_filter=None, gpus_only=True):
        return self._req({k: v for k, v in self.catalog.items() if name_filter.lower() in k.lower()})


class FakeRun:
    """rsync and ``sky logs`` as the adapter runs them: files and a log come from the fake clusters."""

    def __init__(self, sky):
        self.sky = sky
        self.calls = []
        self.rsync_rc = None
        self.lose_copies = False  # the copy says 0 and writes nothing (as --no-recursive did with a directory)

    def __call__(self, argv, timeout=None):
        self.calls.append(list(argv))
        if argv[0] == "rsync":
            if self.rsync_rc is not None:
                return SimpleNamespace(returncode=self.rsync_rc, stdout="", stderr="ssh: connection refused")
            name, _, path = argv[-2].partition(":")
            cluster = self.sky.clusters.get(name)
            if cluster is None:
                return SimpleNamespace(returncode=255, stdout="", stderr="ssh: could not resolve hostname")
            assert path == skypilot.CKPT_DIR + "/" and "--exclude=.*" in argv and "-d" in argv
            files = {k: v for k, v in cluster["files"].items() if not k.startswith(".")}
            if "--list-only" in argv:
                lines = ["drwxr-xr-x          4,096 2026/12/15 00:00:00 ."]
                lines += [f"-rw-r--r--  {len(v):>13,} 2026/12/15 00:00:00 {k}" for k, v in files.items()]
                return SimpleNamespace(returncode=0, stdout="\n".join(lines) + "\n", stderr="")
            if not self.lose_copies:
                for k, v in files.items():
                    Path(argv[-1], k).write_bytes(v)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        assert argv[:2] == ["sky", "logs"]
        return SimpleNamespace(returncode=0, stdout=self.sky.clusters[argv[2]]["log"], stderr="")

    def rsyncs(self):
        return [c for c in self.calls if c[0] == "rsync"]


@pytest.fixture
def sky():
    return FakeSky()


def sk(sky, clock, run=None, **kw):
    kw.setdefault("infra", "runpod")
    return SkyPilot(sky, run or FakeRun(sky), clock=clock, **kw)


def a100(cmd=("python", "train.py"), **kw):
    return job(cmd, gpu="A100:1", **kw)


def test_sky_estimate_is_the_cheapest_priced_offering_times_the_duration(sky, clock):
    est = sk(sky, clock).estimate(a100(seconds=90))  # RunPod 1.2 USD/h; 90 s is 2 whole minutes, 1 for teardown
    assert est.basis == "estimate" and est.usd == pytest.approx(1.2 * 180 / 3600)
    assert "A100:1" in est.detail and "1.2" in est.detail
    assert sk(sky, clock, infra=None).estimate(a100()).usd == pytest.approx(1.2 * 660 / 3600)  # AWS 3.0 is dearer
    assert sk(sky, clock).estimate(job(gpu="A100", seconds=60)).usd == pytest.approx(0.04)  # one GPU by default
    assert sk(sky, clock, prices={"cpu": 0.3}).estimate(job(seconds=3600)).usd == pytest.approx(0.3 * 61 / 60)
    assert sk(sky, clock, prices={"A100:8": 7.0}).estimate(job(gpu="a100:8", seconds=3600)).usd == pytest.approx(7.0 * 61 / 60)


@pytest.mark.parametrize("gpu, why", [("B200:1", "no priced offering"), ("A100:2", "no priced offering"),
                                      ("H100:1", "no priced offering"), ("A100:x", "whole number"),
                                      ("A100:0", "count"), (":1", "count")])
def test_sky_estimate_refuses_what_it_cannot_price(sky, clock, gpu, why):
    with pytest.raises(ValueError, match=why):
        sk(sky, clock).estimate(job(gpu=gpu))


def test_sky_refuses_a_cpu_job_without_a_price_and_a_sky_without_a_catalog(sky, clock):
    with pytest.raises(ValueError, match="CPU default"):
        sk(sky, clock).estimate(job())
    sky.list_accelerators = None
    with pytest.raises(ValueError, match="no price catalog"):
        sk(sky, clock).estimate(a100())


@pytest.mark.parametrize("kw", [dict(prices={"cpu": float("nan")}), dict(prices={"cpu": 0}), dict(prices={"": 1.0}),
                                dict(idle_minutes=0), dict(billing_seconds=0), dict(infra=" ")])
def test_sky_refuses_a_bad_configuration(sky, clock, kw):
    with pytest.raises(ValueError):
        sk(sky, clock, **kw)


@pytest.mark.parametrize("bad", [dict(cmd=()), dict(seconds=float("nan")), dict(seconds=-1), dict(cap=float("inf")),
                                 dict(workdir="/tmp/x"), dict(env={"RPLAT_CHECKPOINT_DIR": "/x"})])
def test_sky_refuses_a_job_that_is_blank_unbounded_or_ambiguous(sky, clock, bad):
    with pytest.raises(ValueError):
        sk(sky, clock).submit(a100(**bad))
    assert sky.of("launch") == []


def test_sky_over_its_cap_nothing_starts(sky, clock):
    a = sk(sky, clock)
    with pytest.raises(OverBudget):
        a.submit(a100(seconds=3600, cap=1.0))
    assert sky.of("launch") == [] and a.active() == ()


def test_sky_a_job_is_launched_to_stop_itself_inside_the_cap(sky, clock):
    a = sk(sky, clock)
    cap = a.estimate(a100(seconds=3600)).usd
    name = a.submit(a100(("python", "train.py", "--note", "a b"), seconds=3600, cap=cap, env={"LR": "0.1"}))
    (kw,) = sky.of("launch")
    assert name.startswith("rplat-") and kw["cluster_name"] == name
    assert kw["down"] is True and kw["idle"] == 2
    task = kw["task"]
    assert task.resources.max_hourly_cost == 1.2 and task.resources.accelerators == "A100:1"
    assert task.resources.infra == "runpod"
    assert task.envs == {"LR": "0.1", CHECKPOINT_ENV: skypilot.CKPT_DIR}
    secs = int(task.run.split("timeout -k 30 ")[1].split()[0])
    assert secs + 2 * 60 <= 3600  # the command ends before the idle window can push the cluster past its limit
    assert "'a b'" in task.run and skypilot.CKPT_DIR in task.run
    assert 1.2 * 3600 / 3600 <= cap + 1e-9


def test_sky_a_time_limit_inside_the_idle_window_is_refused(sky, clock):
    with pytest.raises(ValueError, match="idle window"):
        sk(sky, clock).submit(a100(seconds=100))
    assert sky.of("launch") == []


@pytest.mark.parametrize("raw, state", [("INIT", "queued"), ("PENDING", "queued"), ("SETTING_UP", "running"),
                                        ("RUNNING", "running"), ("SUCCEEDED", "succeeded"), ("FAILED", "failed"),
                                        ("FAILED_SETUP", "failed"), ("CANCELLED", "cancelled")])
def test_sky_status_maps_the_job_state(sky, clock, raw, state):
    a = sk(sky, clock)
    name = a.submit(a100())
    sky.clusters[name]["jobs"][0]["status"] = raw
    assert a.status(name).state == state


def test_sky_an_unknown_state_stays_running_and_billing(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    sky.clusters[name]["jobs"][0]["status"] = "QUANTUM"
    st = a.status(name)
    assert st.state == "running" and "QUANTUM" in st.detail and name in a.active()
    sky.clusters[name]["status"] = "ODD"
    (r,) = a.resources()
    assert r.state == "running" and "ODD" in r.detail and r.billing


def test_sky_a_finished_job_is_logged_copied_and_its_cluster_taken_down(tmp_path, sky, clock):
    run = FakeRun(sky)
    a = sk(sky, clock, run)
    name = a.submit(a100())
    sky.clusters[name]["jobs"][0]["status"] = "SUCCEEDED"
    sky.clusters[name]["files"] = {"ck1": b"1", ".ck2.part": b"half"}
    sky.clusters[name]["log"] = "all done"
    clock.t += 90
    st = a.status(name)
    assert st.state == "succeeded" and st.done and "upper bound" in st.detail
    assert st.cost_usd == pytest.approx(1.2 * 120 / 3600)
    assert [kw["name"] for kw in sky.of("down")] == [name] and name not in a.active()
    assert a.logs(name) == "all done"
    assert a.pull_checkpoints(name, tmp_path / "out") == ["ck1"]  # served from the copy: the cluster is gone
    assert (tmp_path / "out" / "ck1").read_bytes() == b"1" and not (tmp_path / "out" / ".ck2.part").exists()
    (r,) = a.resources()
    assert r.state == "stopped" and r.stopped_at == clock.t
    assert a.status(name).state == "succeeded" and len(sky.of("down")) == 1


def test_sky_past_its_deadline_the_cluster_is_taken_down_and_the_job_failed(sky, clock):
    a = sk(sky, clock)
    cap = a.estimate(a100(seconds=3600)).usd
    name = a.submit(a100(seconds=3600, cap=cap))
    clock.t += 3599
    assert a.status(name).state == "running" and sky.of("down") == []
    clock.t += 1
    st = a.status(name)
    assert st.state == "failed" and "time limit" in st.detail
    assert [kw["name"] for kw in sky.of("down")] == [name]
    assert 0 < st.cost_usd <= cap + 1e-9


def test_sky_active_and_resources_enforce_the_deadline_without_a_status_call(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100(seconds=3600))
    clock.t += 4000
    assert a.active() == ()
    assert [kw["name"] for kw in sky.of("down")] == [name]
    assert a.resources()[0].state == "stopped"


def test_sky_a_cluster_that_vanished_unread_is_failed_never_succeeded_and_not_a_drop(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    del sky.clusters[name]
    st = a.status(name)
    assert st.state == "failed" and "cannot be told" in st.detail
    assert a.dropped(name) is False


def test_sky_a_plain_command_failure_is_not_a_drop(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    sky.clusters[name]["jobs"][0]["status"] = "FAILED"
    assert a.status(name).state == "failed" and a.dropped(name) is False


def test_sky_a_cluster_the_provider_says_was_preempted_is_a_drop(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    sky.clusters[name]["status"] = "PREEMPTED"
    assert a.dropped(name) is True and a.status(name).state == "failed"
    assert name not in sky.clusters  # taken down so nothing is left billing


def test_sky_cancel_takes_the_cluster_down_and_a_finished_job_stays_as_it_ended(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    assert a.cancel(name).state == "cancelled"
    assert [kw["name"] for kw in sky.of("down")] == [name]
    assert a.cancel(name).state == "cancelled" and len(sky.of("down")) == 1
    done = a.submit(a100())
    sky.clusters[done]["jobs"][0]["status"] = "SUCCEEDED"
    assert a.cancel(done).state == "succeeded"


def test_sky_unknown_jobs_are_key_errors(sky, clock):
    a = sk(sky, clock)
    for call in (a.status, a.cancel, a.logs, a.dropped):
        with pytest.raises(KeyError):
            call("no-such-job")
        with pytest.raises(KeyError):
            call("other-cluster")


def test_sky_resources_lists_rplat_clusters_only_and_terminate_calls_down(sky, clock):
    a = sk(sky, clock)
    mine = a.submit(a100())
    forgot = SkyPilot(sky, FakeRun(sky), clock=clock)  # another process: it knows nothing, the provider does
    rs = {r.id: r for r in forgot.resources()}
    assert set(rs) == {mine} and rs[mine].state == "running" and "price unknown" in rs[mine].detail
    assert {r.id for r in a.resources()} == {mine} and a.resources()[0].usd_per_hour == 1.2
    forgot.terminate(mine)
    assert [kw["name"] for kw in sky.of("down")] == [mine] and forgot.resources() == ()
    forgot.terminate(mine)  # already gone: nothing more to ask
    assert len(sky.of("down")) == 1
    with pytest.raises(ValueError, match="not a cluster this adapter started"):
        forgot.terminate("other-cluster")
    assert "other-cluster" in sky.clusters
    assert a.resources()[0].state == "stopped"
    assert a.status(mine).state == "failed"  # taken down by someone else before its result was read


def test_sky_pull_rsyncs_the_cluster_over_its_ssh_alias(tmp_path, sky, clock):
    run = FakeRun(sky)
    a = sk(sky, clock, run)
    name = a.submit(a100())
    sky.clusters[name]["files"] = {"ck1": b"1", ".tmp": b"x"}
    assert a.pull_checkpoints(name, tmp_path / "out") == ["ck1"]
    listing, copy = run.rsyncs()  # the cluster's own list first, then the copy checked against it
    assert "--list-only" in listing and "--list-only" not in copy
    assert all(argv[-2] == f"{name}:{skypilot.CKPT_DIR}/" and argv[0] == "rsync" for argv in (listing, copy))
    run.rsync_rc = 255
    with pytest.raises(RuntimeError, match="exited 255"):
        a.pull_checkpoints(name, tmp_path / "out2")
    run.rsync_rc = 24  # a file vanished while copying: not a failure
    assert a.pull_checkpoints(name, tmp_path / "out3") == []


def test_sky_resume_files_are_mounted_onto_the_checkpoint_path(tmp_path, sky, clock):
    src = write(tmp_path / "src", **{"a.pt": b"A", ".b.part": b"half"})
    a = sk(sky, clock)
    a.submit_resumable(a100(), src)
    assert sky.of("launch")[0]["mounts"] == {skypilot.CKPT_DIR: ["a.pt"]}
    a.submit_resumable(a100(), None)
    assert sky.of("launch")[1]["mounts"] == {}
    with pytest.raises(ValueError, match="not a directory"):
        a.submit_resumable(a100(), tmp_path / "nope")


def test_sky_a_launch_that_fails_midway_leaves_nothing_billing(sky, clock):
    sky.fail_launch, sky.partial_cluster = RuntimeError("quota"), True
    a = sk(sky, clock)
    with pytest.raises(RuntimeError, match="quota"):
        a.submit(a100())
    assert [k for k in sky.clusters if k.startswith("rplat-")] == [] and a.active() == ()
    assert len(sky.of("down")) == 1


def test_sky_logs_of_a_running_job_come_from_the_cluster(sky, clock):
    a = sk(sky, clock)
    name = a.submit(a100())
    sky.clusters[name]["log"] = "epoch 1"
    assert a.logs(name) == "epoch 1"


def test_sky_no_ambient_secret_is_ever_sent(monkeypatch, tmp_path, sky, clock):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    run = FakeRun(sky)
    a = sk(sky, clock, run)
    name = a.submit(a100())
    a.pull_checkpoints(name, tmp_path / "o")
    a.cancel(name)
    seen = repr(sky.calls) + repr(run.calls) + repr(a.status(name)) + repr(a.resources()) + a.logs(name)
    assert TOKEN not in seen


def test_sky_is_listed_unavailable_naming_the_package(monkeypatch):
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "sky" else real(n, *a))
    ok, why = SkyPilot.available()
    assert not ok and why == "missing package sky"
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: object() if n == "sky" else real(n, *a))
    assert SkyPilot.available() == (True, "")


def test_sky_manifest_and_tracking(sky, clock):
    m = SkyPilot.manifest()
    assert (m.slot, m.name) == ("compute", "skypilot") and m.capabilities == {"paid", "gpu"} and not m.fake
    assert m.requires == ("pkg:sky",) and m.blocks and m.summary
    assert slots.adapters("compute")["skypilot"] is SkyPilot
    assert tracking_problems(sk(sky, clock)) == []
    with SkyPilot.for_conformance(Path("/nonexistent")) as c:  # built with no arguments, touches nothing
        assert isinstance(c, SkyPilot)
    with HFJobs.for_conformance(Path("/nonexistent")) as c:
        assert isinstance(c, HFJobs)


def test_sky_a_deadline_seen_late_still_charges_inside_the_cap(sky, clock):
    """The runner sees the time limit at its next poll, a little after it: the teardown unit in the estimate pays
    for that, so the charge stays within what was admitted."""
    s = sk(sky, clock)
    cap = s.estimate(a100(seconds=3600)).usd
    name = s.submit(a100(seconds=3600, cap=cap))
    clock.t += 3600 + 1
    assert s.status(name).cost_usd <= cap + 1e-9


# ---------------------------------------------------------------- round 1 fixes (PR 77)


def _real_rsync_transport(remote: Path, calls: list):
    """rsync as the adapter runs it, for real, with a local directory standing in for ``<cluster>:<path>``."""
    def run(argv, timeout=None):
        if argv[0] == "sky":
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        local = list(argv)
        local[-2] = str(remote) + "/"
        r = subprocess.run(local, capture_output=True, text=True, timeout=timeout)
        calls.append((local, r.returncode, r.stdout))
        return r
    return run


@pytest.mark.skipif(not __import__("shutil").which("rsync"), reason="needs rsync on this machine")
def test_sky_the_checkpoint_copy_is_real_and_checked_before_the_cluster_goes(tmp_path, sky, clock):
    """Codex probe checkpoint_loss: rsync --no-recursive on a directory skipped it and said 0; the cluster went and
    the checkpoints with it."""
    remote = write(tmp_path / "remote", **{"step-10.ckpt": b"irreplaceable final weights", ".half.part": b"x"})
    (remote / "sub").mkdir()
    calls: list = []
    a = SkyPilot(sky, run=_real_rsync_transport(remote, calls), clock=clock, infra="runpod")
    name = a.submit(a100(seconds=600))
    sky.clusters[name]["jobs"][0]["status"] = "SUCCEEDED"
    assert a.status(name).state == "succeeded" and name not in sky.clusters
    assert a.pull_checkpoints(name, tmp_path / "restored") == ["step-10.ckpt"]
    assert (tmp_path / "restored" / "step-10.ckpt").read_bytes() == b"irreplaceable final weights"


def test_sky_a_copy_that_lacks_what_the_cluster_lists_keeps_the_cluster_until_its_deadline(tmp_path, sky, clock):
    run = FakeRun(sky)
    a = sk(sky, clock, run)
    cap = a.estimate(a100(seconds=600)).usd
    name = a.submit(a100(seconds=600, cap=cap))
    sky.clusters[name]["files"] = {"step-10.ckpt": b"weights"}
    sky.clusters[name]["jobs"][0]["status"] = "SUCCEEDED"
    run.lose_copies = True
    st = a.status(name)
    assert st.state == "succeeded" and "NOT copied" in st.detail and "kept up" in st.detail
    assert name in sky.clusters and sky.of("down") == [], "an unchecked copy never takes the cluster down"
    assert {r.id: r.state for r in a.resources()} == {name: "running"}
    with pytest.raises(RuntimeError, match="lacks"):
        a.pull_checkpoints(name, tmp_path / "half")
    run.lose_copies = False  # the next look copies it whole: then it goes
    clock.t += 30
    assert a.status(name).state == "succeeded" and name not in sky.clusters
    assert a.pull_checkpoints(name, tmp_path / "whole") == ["step-10.ckpt"]
    other = a.submit(a100(seconds=600, cap=cap))  # never copied: at its deadline the cap comes first, said aloud
    sky.clusters[other]["files"] = {"a.ckpt": b"a"}
    sky.clusters[other]["jobs"][0]["status"] = "SUCCEEDED"
    run.lose_copies = True
    assert other in sky.clusters and "kept up" in a.status(other).detail
    clock.t += 600
    st = a.status(other)
    assert other not in sky.clusters and "NOT copied" in st.detail and "without them" in st.detail
    assert st.cost_usd <= cap + 1e-9
    with pytest.raises(RuntimeError, match="not known to be whole"):
        a.pull_checkpoints(other, tmp_path / "never")


def test_sky_provisioning_and_the_teardown_copy_stay_inside_the_cap(sky, clock):
    """Codex probe cap_overrun: 300 s provisioning, then two 120 s reads after the deadline, charged 0.28 against
    0.22 admitted, and recorded at 0.20 from a timestamp taken before the reads."""
    t0 = clock()
    charged, timeouts = [], []
    real_down, real_launch = sky.down, sky.launch

    def down(name):
        charged.append(1.2 * math.ceil((clock() - t0) / 60) / 60)
        return real_down(name)

    def provisioning(*args, **kw):
        clock.t += 300
        return real_launch(*args, **kw)

    def slow(argv, timeout=None):
        timeouts.append(timeout)
        clock.t += min(120, timeout)  # each read is slow, and stops at its timeout as subprocess.run does
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    sky.down, sky.launch = down, provisioning
    a = SkyPilot(sky, run=slow, clock=clock, infra="runpod")
    cap = a.estimate(a100(seconds=600)).usd
    name = a.submit(a100(seconds=600, cap=cap))
    clock.t = t0 + 600
    st = a.status(name)
    (r,) = a.resources()
    assert charged and charged[-1] <= cap + 1e-9, f"charged {charged} against {cap}"
    assert r.cost_usd == pytest.approx(charged[-1]) and st.cost_usd == pytest.approx(charged[-1])
    assert "no time left" in st.detail
    # a job that ends with time to spare: each read only gets what is left before the deadline
    timeouts.clear()
    name = a.submit(a100(seconds=600, cap=cap))
    t1 = clock() - 300
    clock.t = t1 + 450
    sky.clusters[name]["jobs"][0]["status"] = "SUCCEEDED"
    a.status(name)
    assert timeouts and all(t <= 150 + 1e-9 for t in timeouts), timeouts
    (r,) = [x for x in a.resources() if x.id == name]
    assert r.cost_usd <= cap + 1e-9


def test_sky_a_launch_in_progress_is_in_flight_not_gone(sky, clock):
    """Codex probe sky_inflight: a resources() read during the launch set gone_at, so the live cluster read failed
    and cost 0.00."""
    a = sk(sky, clock)
    seen, real = [], sky.launch

    def slow_launch(*args, **kw):
        seen.append(a.resources())
        seen.append(a.active())
        clock.t += 60
        return real(*args, **kw)

    sky.launch = slow_launch
    name = a.submit(a100(seconds=600))
    assert seen[0] == () and seen[1] == (name,)
    st = a.status(name)
    clock.t += 60
    (r,) = a.resources()
    assert st.state == "running" and r.state == "running" and r.cost_usd == pytest.approx(1.2 * 120 / 3600)
    assert a._jobs[name].gone_at is None


def test_sky_a_sweep_during_a_launch_never_settles_it_at_zero(tmp_path):
    """Codex probe sky_inflight, end to end: the early gone_at became a settled 0.00 actual for 0.04 spent."""
    import time as _time

    from b14_kit import home, ledger_rows
    from b14_kit import run as run_job

    p = home(tmp_path)
    sky, clock = FakeSky(), Clock(_time.time())
    a = SkyPilot(sky, run=FakeRun(sky), clock=clock, infra="runpod")
    real = sky.launch

    def slow_launch(*args, **kw):
        a.resources()  # a sweep beside it, while the launch is only a pending request
        clock.t += 120
        out = real(*args, **kw)
        sky.clusters[kw["cluster_name"]]["jobs"][0]["status"] = "SUCCEEDED"
        return out

    sky.launch = slow_launch
    res = run_job(p, a, cmd=["true"], max_seconds=600, gpu="A100:1")
    assert res.state == "succeeded", res.reason
    assert [(r["kind"], r["amount"]) for r in ledger_rows(p)] == [("estimate", "0.22"), ("actual", "0.04")]


# ---------------------------------------------------------------- round 2 fixes (PR 77)


def _run_on(tmp_path, adapter, **kw):
    sys.path.insert(0, str(Path(__file__).parent))
    from b14_kit import home, run

    p = home(tmp_path)
    return p, run(p, adapter, **kw)


def test_sky_periodic_pulls_stay_inside_the_cap(tmp_path):
    """Codex probe sky_periodic_mirror_cap: each periodic pull was given 120 s whatever was left, so pulls ran past
    the deadline: 0.26 USD charged against 0.22 admitted. Each pull now gets only the time left before the deadline
    (a transport that honors its timeout here)."""
    import math

    clock, fs = Clock(), FakeSky()
    t0, charges = clock(), []
    launch, down = fs.launch, fs.down

    def slow_launch(*a, **k):
        out = launch(*a, **k)
        clock.t += 300  # billed provisioning
        return out

    def charged_down(name):
        charges.append(1.2 * math.ceil((clock() - t0) / 60) / 60)
        return down(name)

    fs.launch, fs.down = slow_launch, charged_down
    transport = FakeRun(fs)

    def honoring(argv, timeout=None):
        if argv[0] == "rsync":
            clock.t += min(120.0, timeout)  # a 120 s copy, cut at its timeout
        return transport(argv, timeout=timeout)

    p, r = _run_on(tmp_path, SkyPilot(fs, run=honoring, clock=clock, infra="runpod"), cmd=["true"], max_seconds=600,
                   gpu="A100:1")
    from b14_kit import ledger_rows

    est = ledger_rows(p)[0]
    assert est["kind"] == "estimate" and charges and charges[0] <= float(est["amount"]), (charges, est)


def test_sky_checkpoints_lost_at_the_deadline_fail_the_run_loudly(tmp_path):
    """Codex probe sky_unmirrored_deadline: final.ckpt never copied, the deadline came, the cluster was destroyed and
    nothing said so. The cap still wins, and now the run fails, the journal and an alert name final.ckpt."""
    from rplat.improve import jobs

    clock, fs = Clock(), FakeSky()
    launch = fs.launch

    def done_launch(task, cluster_name, down, idle_minutes_to_autostop):
        out = launch(task, cluster_name, down, idle_minutes_to_autostop)
        c = fs.clusters[cluster_name]
        c["files"], c["jobs"][0]["status"] = {"final.ckpt": b"irreplaceable weights"}, "SUCCEEDED"
        return out

    fs.launch = done_launch
    transport = FakeRun(fs)
    transport.lose_copies = True

    def slow(argv, timeout=None):
        if argv[0] == "rsync":
            clock.t += min(120.0, timeout)
        return transport(argv, timeout=timeout)

    p, r = _run_on(tmp_path, SkyPilot(fs, run=slow, clock=clock, infra="runpod"), cmd=["true"], max_seconds=600,
                   gpu="A100:1")
    from b14_kit import WS

    (a,) = r.attempts
    assert r.state == "failed" and a.lost == ["final.ckpt"] and "final.ckpt" in r.reason, r.reason
    assert not [n for n in fs.clusters if n.startswith("rplat-")], "the cap wins: the cluster is down"
    assert any(e.data["why"].startswith("checkpoints lost") and "final.ckpt" in e.data["why"]
               for e in jobs.leftover_alerts(p.meta, WS))
    assert jobs.journal(p.meta, WS, r.run_id).attempt_end(1)["lost"] == ["final.ckpt"]


def test_hf_a_final_upload_that_fails_is_never_success(tmp_path):
    """Codex probe hf_final_mirror_failure: final.ckpt written, its upload failed, the wrapper exited 0 and the run
    said succeeded with an empty mirror. Now the wrapper retries, checks the repo, exits 98 naming what is missing,
    and the run fails with the loss journaled and alerted."""
    from b14_kit import WS

    from rplat.improve import jobs

    root = tmp_path.resolve()
    env = _stub_hub(root)
    stub = root / "stub" / "huggingface_hub" / "__init__.py"
    stub.write_text(stub.read_text().replace(
        "        dst = self.root / path_in_repo; dst.parent.mkdir(parents=True, exist_ok=True)",
        '        raise RuntimeError("upload unavailable")'))
    ckpt, clock, seen = root / "remote-disk", Clock(), []
    fh = FakeHf(clock)
    submit = fh.run_job

    def completed(**kw):
        info = submit(**kw)
        res = subprocess.run(kw["command"], env={**env, **kw["env"], "RPLAT_CHECKPOINT_DIR": str(ckpt)},
                             capture_output=True, text=True, timeout=60)
        seen.append(res)
        fh.stage(info.id, "COMPLETED" if res.returncode == 0 else "ERROR", finished_at=clock() + 1)
        fh.log_lines = [res.stderr]
        return info

    fh.run_job = completed
    p, r = _run_on(tmp_path, HFJobs(fh, clock=clock, token=TOKEN, mirror_repo="me/ckpt"),
                   cmd=["sh", "-c", 'echo final-weights > "$RPLAT_CHECKPOINT_DIR/final.ckpt"'], max_seconds=60,
                   gpu="t4-small")
    (a,) = r.attempts
    assert r.state == "failed" and a.lost == ["final.ckpt"], r.reason
    assert seen[0].returncode == hf_jobs.UNMIRRORED_EXIT and "try 3 of 3" in seen[0].stderr
    assert any(e.data["why"].startswith("checkpoints lost") for e in jobs.leftover_alerts(p.meta, WS))


def test_hf_the_wrapper_exits_0_only_when_every_finished_file_is_in_the_repo(tmp_path):
    env = _stub_hub(tmp_path)
    r = _wrapper(env, tmp_path / "c1", 0, "sh", "-c", 'echo w > "$RPLAT_CHECKPOINT_DIR/final.ckpt"')
    assert r.returncode == 0 and '"lost": []' in r.stderr, r.stderr
    assert (tmp_path / "repo" / "rplat" / "k1" / "final.ckpt").read_text() == "w\n"
