"""ssh: the remote scripts run for real through a loopback runner (sh on this machine instead of ssh to a box)."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rplat.adapters.compute._paid import CHECKPOINT_ENV, tracking_problems
from rplat.adapters.compute.ssh import SUPERVISOR, SSHCompute
from rplat.slots import JobSpec


#: Boxes run Linux, where ``sh`` is usually dash: test with dash when this machine has it (macOS ships one).
SH = "/bin/dash" if Path("/bin/dash").exists() else "sh"


def loop(script: str, stdin: bytes = b"") -> tuple[int, bytes, bytes]:
    p = subprocess.run([SH, "-c", script], input=stdin, capture_output=True, timeout=60)
    return p.returncode, p.stdout, p.stderr


def box(tmp_path: Path) -> SSHCompute:
    return SSHCompute(host="box", base=str(tmp_path / "box"), run=loop)


def job(cmd, seconds=20.0, **kw):
    return JobSpec(name="t", command=tuple(cmd), max_cost_usd=0.0, max_seconds=seconds, **kw)


def test_it_is_tracked_and_free(tmp_path):
    c = box(tmp_path)
    assert tracking_problems(c) == [] and c.estimate(job(["true"])).usd == 0 and not c.has("paid")
    assert CHECKPOINT_ENV in SUPERVISOR


@pytest.mark.parametrize("host", ["-oProxyCommand=sh", "", "a b", "a;b", None])
def test_a_host_that_could_be_an_option_or_a_command_is_refused(host, monkeypatch):
    monkeypatch.delenv("RPLAT_SSH_HOST", raising=False)
    with pytest.raises(ValueError, match="plain host name"):
        SSHCompute(host=host)


def test_a_relative_or_quoted_base_is_refused():
    for base in ("rel/dir", "/a'b"):
        with pytest.raises(ValueError, match="absolute path"):
            SSHCompute(host="box", base=base)


def test_a_job_runs_resumes_and_mirrors(tmp_path):
    c = box(tmp_path)
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "step-1.ckpt").write_text("one")
    code = ("import os\nd=os.environ['RPLAT_CHECKPOINT_DIR']\nprint('seed', sorted(os.listdir(d)))\n"
            "open(os.path.join(d,'.t'),'w').write('two')\n"
            "os.replace(os.path.join(d,'.t'), os.path.join(d,'step-2.ckpt'))\n"
            "print('k', os.environ['K'])\n")
    jid = c.submit_resumable(job([sys.executable, "-c", code], env={"K": "v"}), seed)
    st = c.wait(jid, timeout=20)
    assert st.state == "succeeded" and st.cost_usd == 0
    assert "seed ['step-1.ckpt']" in c.logs(jid) and "k v" in c.logs(jid)
    assert c.pull_checkpoints(jid, tmp_path / "out") == ["step-1.ckpt", "step-2.ckpt"]
    assert (tmp_path / "out" / "step-2.ckpt").read_text() == "two"
    assert [r.state for r in c.resources()] == ["stopped"] and jid not in c.active()


def test_cancel_and_the_cap_stop_the_whole_group(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["sh", "-c", "sleep 30 & sleep 30"]))
    assert jid in c.active() and [r.billing for r in c.resources()] == [True]
    st = c.cancel(jid)
    assert st.state == "cancelled" and jid not in c.active()
    capped = c.wait(c.submit(job(["sleep", "30"], seconds=0.5)), timeout=20)
    assert capped.state == "failed" and "timed out" in capped.detail


def test_a_failing_command_is_failed_not_dropped(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["false"]))
    assert c.wait(jid, timeout=20).detail == "exit status 1" and not c.dropped(jid)


def test_a_supervisor_that_ends_between_two_checks_is_not_called_lost(tmp_path):
    """The supervisor writes exit.json and exits right after the probe looked for exit.json and before it checked
    the supervisor: the job ended, it was not lost. ``kill`` is replaced by a shell function that plays it."""
    c = box(tmp_path)
    jid = c.submit(job(["sleep", "0.2"]))
    c.wait(jid, timeout=20)
    d = tmp_path / "box" / jid
    (d / "exit.json").unlink()

    def racing(script, stdin=b""):
        shim = "kill() { echo '{\"rc\": 1, \"why\": \"exited\"}' > exit.json; return 1; }\n"
        return loop(shim + script, stdin)

    late = SSHCompute(host="box", base=str(tmp_path / "box"), run=racing)
    late._jobs[jid] = job(["true"])
    st = late.status(jid)
    assert st.state == "failed" and st.detail == "exit status 1" and not late.dropped(jid)


def test_a_box_that_lost_the_job_says_dropped(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["sleep", "3"]))
    d = tmp_path / "box" / jid
    pid = int((d / "sup.pid").read_text())
    os.kill(pid, signal.SIGKILL)  # the supervisor dies without writing exit.json: a reboot, a kill
    end = time.monotonic() + 10
    while c.status(jid).state == "running" and time.monotonic() < end:
        time.sleep(0.05)
    st = c.status(jid)
    assert st.state == "failed" and c.dropped(jid) and st.detail.startswith("dropped")


def test_an_unknown_answer_keeps_the_job_tracked(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["true"]))
    c.wait(jid, timeout=20)
    weird = SSHCompute(host="box", base=str(tmp_path / "box"), run=lambda s, i=b"": (0, b"MAYBE\n", b""))
    weird._jobs[jid] = job(["true"])
    st = weird.status(jid)
    assert st.state == "running" and "unknown answer" in st.detail


def test_a_failing_ssh_call_is_an_error_not_a_state(tmp_path):
    c = SSHCompute(host="box", base=str(tmp_path), run=lambda s, i=b"": (255, b"", b"Connection refused"))
    with pytest.raises(RuntimeError, match="Connection refused"):
        c.submit(job(["true"]))
    with pytest.raises(KeyError):
        c.status("ssh-000000000000")
    with pytest.raises(KeyError):
        c.status("../etc")


def test_refusals_before_anything_runs(tmp_path):
    c = box(tmp_path)
    for bad in (job([]), job(["true"], seconds=float("nan")), job(["true"], workdir="/tmp")):
        with pytest.raises(ValueError):
            c.submit(bad)
    assert not (tmp_path / "box").exists()


def test_a_command_whose_supervisor_was_killed_is_running_and_terminate_stops_it(tmp_path):
    """A supervisor killed from outside leaves its command running in its own session. That command still uses the
    box: it is running, not stopped and not dropped (a resume beside it would run two copies), and terminate
    stops it."""
    c = box(tmp_path)
    jid = c.submit(job(["sleep", "30"]))
    d = tmp_path / "box" / jid
    sup = int((d / "sup.pid").read_text())
    end = time.monotonic() + 10
    while not (d / "child.pid").exists() and time.monotonic() < end:  # sup.pid comes first, then the command
        time.sleep(0.01)
    pgid = int((d / "child.pid").read_text())
    try:
        os.kill(sup, signal.SIGKILL)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            try:
                os.kill(sup, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)
        st = c.status(jid)
        assert st.state == "running" and "still runs" in st.detail and not c.dropped(jid)
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "running")]
        c.terminate(jid)
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "stopped")]
        assert c.status(jid).state == "failed" and c.dropped(jid)
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _pause_supervisor(after: str, hook: str) -> str:
    """SUPERVISOR with ``hook`` (which writes ``probe-ready`` and sleeps) right after the statement that starts with
    ``after``, at its indent (or first in the block it opens)."""
    lines = SUPERVISOR.split("\n")
    i = next(k for k, line in enumerate(lines) if line.lstrip().startswith(after))
    indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
    j = i
    while lines[j].count("(") - lines[j].count(")") + sum(x.count("(") - x.count(")") for x in lines[i:j]) > 0:
        j += 1
    if lines[j].rstrip().endswith(":"):  # it opens a block: the hook is the block's first statement
        indent = lines[j + 1][: len(lines[j + 1]) - len(lines[j + 1].lstrip())]
    return "\n".join(lines[: j + 1] + [indent + x for x in hook.split("\n")] + lines[j + 1:])


def _killed_at(tmp_path, monkeypatch, after, hook):
    """Submit a ``sleep 30`` whose supervisor pauses at ``hook``, SIGKILL the supervisor there, return
    (adapter, job id, the pid of the command's process)."""
    import threading

    from rplat.adapters.compute import ssh

    monkeypatch.setattr(ssh, "SUPERVISOR", _pause_supervisor(after, hook))
    c = box(tmp_path)
    t = threading.Thread(target=lambda: c.submit(job(["sleep", "30"])), daemon=True)
    t.start()
    end = time.monotonic() + 20
    while not list((tmp_path / "box").glob("ssh-*/probe-ready")) and time.monotonic() < end:
        time.sleep(0.01)
    (marker,) = (tmp_path / "box").glob("ssh-*/probe-ready")
    sup, child = map(int, marker.read_text().split())
    os.kill(sup, signal.SIGKILL)
    end = time.monotonic() + 5
    while time.monotonic() < end:
        try:
            os.kill(sup, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)
    jid = marker.parent.name
    c._jobs.setdefault(jid, job(["sleep", "30"]))  # what submit returned, had the box answered in time
    t.join(20)
    return c, jid, child


def _gone(pid):
    end = time.monotonic() + 10
    while time.monotonic() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_supervisor_killed_right_after_it_started_the_command_leaves_it_findable(tmp_path, monkeypatch):
    """Codex probe ssh_startup_gap: killed between creating the command and writing the pid files, the supervisor
    left the command running, reported stopped and dropped, and terminate could not find its process group."""
    hook = ('open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getpid(), child.pid))\n'
            "time.sleep(30)")
    c, jid, child = _killed_at(tmp_path, monkeypatch, "child = subprocess.Popen(", hook)
    try:
        os.kill(child, 0)  # the command runs on
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "running")]
        st = c.status(jid)
        assert st.state == "running" and not c.dropped(jid)
        c.terminate(jid)
        assert _gone(child), "terminate found the command's process group and stopped it"
    finally:
        try:
            os.killpg(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_a_supervisor_killed_while_the_command_starts_is_never_called_lost(tmp_path, monkeypatch):
    """The narrowest gap: the command's process exists (forked) and has not yet written child.pid. It is starting,
    not lost; a stop finds it in the supervisor's process group, and a command that sees the cancel never runs."""
    hook = ('open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getppid(), os.getpid()))\n'
            "time.sleep(2)")
    c, jid, child = _killed_at(tmp_path, monkeypatch, "def named():", hook)
    try:
        st = c.status(jid)
        assert st.state == "running" and "starting" in st.detail and not c.dropped(jid)
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "running")]
        c.terminate(jid)
        assert _gone(child)
        assert "sleep" not in (tmp_path / "box" / jid / "log").read_text(), "the command never ran"
    finally:
        try:
            os.killpg(child, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_a_command_that_cannot_start_is_failed_not_dropped(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["/no/such/command"]))
    st = c.wait(jid, timeout=20)
    assert st.state == "failed" and st.detail == "exit status 127" and not c.dropped(jid)
    assert "cannot start the command" in c.logs(jid)


# ---------------------------------------------------------------- round 2 fixes (PR 77)


def test_a_command_slow_to_start_is_never_called_stopped_however_long_it_takes(tmp_path, monkeypatch):
    """Codex probe ssh_slow_start: the supervisor killed while its command's process was descheduled before
    child.pid for longer than the 10 s starting window; status said failed and dropped, then the command started
    beside the retry. Time is no proof: the command's process is found in the supervisor's process group however
    long it takes. (The old window is aged here instead of waited out.)"""
    hook = ('open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getppid(), os.getpid()))\n'
            "time.sleep(30)")
    c, jid, child = _killed_at(tmp_path, monkeypatch, "def named():", hook)
    d = tmp_path / "box" / jid
    try:
        if (d / "starting").exists():  # the old marker: as if the 10 s had passed
            old = time.time() - 3600
            os.utime(d / "starting", (old, old))
        os.kill(child, 0)  # it is still there, about to write child.pid and exec
        st = c.status(jid)
        assert st.state == "running" and not c.dropped(jid), st.detail
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "running")]
        c.terminate(jid)
        assert _gone(child), "terminate found it in the supervisor's process group"
        assert "sleep" not in (d / "log").read_text(), "the command never ran"
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "stopped")] and c.dropped(jid)
    finally:
        try:
            os.killpg(child, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            os.kill(child, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_a_job_being_launched_is_never_listed_stopped(tmp_path):
    """Between its directory appearing and its supervisor naming itself, a launching job was listed stopped. Now the
    directory appears only once the launching shell is named in it, and the supervisor names itself before exec."""
    import threading

    def slow_launch(script, stdin=b""):
        return loop(script.replace("nohup sh -c", "sleep 1.5; nohup sh -c"), stdin)

    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=slow_launch)
    other = box(tmp_path)  # another process listing the box meanwhile
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("jid", c.submit(job(["sleep", "5"]))), daemon=True)
    t.start()
    seen = []
    end = time.monotonic() + 10
    while t.is_alive() and time.monotonic() < end:
        seen += [(r.id, r.state) for r in other.resources()]
        time.sleep(0.05)
    t.join(10)
    try:
        assert seen and all(state == "running" for _, state in seen), seen
    finally:
        c.cancel(out["jid"])


def test_checkpoints_are_pulled_by_a_process_that_did_not_start_the_job(tmp_path):
    """A sweep in a new process pulls a dead runner's checkpoints before it stops the command."""
    c = box(tmp_path)
    jid = c.submit(job(["sh", "-c", 'echo w > checkpoints/c.pt; sleep 20']))
    try:
        for _ in range(100):
            if (tmp_path / "box" / jid / "checkpoints" / "c.pt").exists():
                break
            time.sleep(0.05)
        assert box(tmp_path).pull_checkpoints(jid, tmp_path / "out") == ["c.pt"]
        with pytest.raises(Exception):
            box(tmp_path).pull_checkpoints("ssh-000000000000", tmp_path / "out2")
    finally:
        c.cancel(jid)
