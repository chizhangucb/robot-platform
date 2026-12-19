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
    code = (
        "import os\nd=os.environ['RPLAT_CHECKPOINT_DIR']\nprint('seed', sorted(os.listdir(d)))\n"
        "open(os.path.join(d,'.t'),'w').write('two')\n"
        "os.replace(os.path.join(d,'.t'), os.path.join(d,'step-2.ckpt'))\n"
        "print('k', os.environ['K'])\n"
    )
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
        shim = 'kill() { echo \'{"rc": 1, "why": "exited"}\' > exit.json; return 1; }\n'
        return loop(shim + script, stdin)

    late = SSHCompute(host="box", base=str(tmp_path / "box"), run=racing)
    late._jobs[jid] = job(["true"])
    st = late.status(jid)
    assert st.state == "failed" and st.detail == "exit status 1" and not late.dropped(jid)


def _started(d: Path) -> tuple[int, int]:
    """(the supervisor's pid, the command's process group) once both are named."""
    end = time.monotonic() + 20
    while not (d / "child.pid").exists() and time.monotonic() < end:
        time.sleep(0.01)
    return int((d / "sup.pid").read_text()), int((d / "child.pid").read_text())


def test_a_box_that_lost_the_job_says_dropped(tmp_path):
    c = box(tmp_path)
    jid = c.submit(job(["sleep", "3"]))
    sup, group = _started(tmp_path / "box" / jid)
    os.kill(sup, signal.SIGKILL)  # the box lost the job (a reboot): the supervisor and the command die, no exit.json
    os.killpg(group, signal.SIGKILL)
    end = time.monotonic() + 10
    while c.status(jid).state == "running" and time.monotonic() < end:
        time.sleep(0.05)
    st = c.status(jid)
    assert st.state == "failed" and c.dropped(jid) and st.detail.startswith("dropped")


@pytest.mark.parametrize("rc", [0, 3])
def test_a_command_that_finishes_after_its_supervisor_was_killed_is_not_dropped(tmp_path, rc):
    """CHI-1026: a supervisor killed while its command ran, the command then finishing on its own, read as dropped,
    so the job was run again from the mirror. The command's own exit status stands."""
    c = box(tmp_path)
    d = tmp_path / "box"
    jid = c.submit(job(["sh", "-c", f"while [ ! -f ../go ]; do sleep 0.05; done; exit {rc}"]))
    sup, group = _started(d / jid)
    try:
        os.kill(sup, signal.SIGKILL)
        assert c.status(jid).state == "running"  # the command runs on without its supervisor
        (d / "go").write_text("")
        st = c.wait(jid, timeout=20)
        assert not c.dropped(jid) and not (d / jid / "exit.json").exists()
        assert (st.state, st.detail) == (("succeeded", "exit status 0") if rc == 0 else ("failed", "exit status 3"))
        assert [(r.id, r.state) for r in c.resources()] == [(jid, "stopped")]
    finally:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.parametrize("supervisor", ["alive", "killed"])
def test_a_command_that_makes_its_own_session_is_still_stopped_and_tracked(tmp_path, supervisor):
    """Grok J1 self-check: under the wrapper the command is no longer its group's leader, so it can setsid out of
    the group a cancel signals: the cancel said done while it ran on. Its own group (cmd.pid) is followed too."""
    c = box(tmp_path)
    d = tmp_path / "box"
    out = tmp_path / "escaped"
    code = (
        "import os, pathlib, time\nos.setsid()\npathlib.Path(os.environ['OUT']).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    jid = c.submit(job([sys.executable, "-c", code], env={"OUT": str(out)}))
    sup, _ = _started(d / jid)
    end = time.monotonic() + 20
    while not out.exists() and time.monotonic() < end:
        time.sleep(0.02)
    pid = int(out.read_text())
    try:
        if supervisor == "killed":
            os.kill(sup, signal.SIGKILL)
            assert c.status(jid).state == "running" and [r.state for r in c.resources()] == ["running"]
        st = c.cancel(jid)
        end = time.monotonic() + 10
        while time.monotonic() < end:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            raise AssertionError(f"the command ({pid}) still runs after cancel said {st}")
        assert [r.state for r in c.resources()] == ["stopped"]
    finally:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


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
    return "\n".join(lines[: j + 1] + [indent + x for x in hook.split("\n")] + lines[j + 1 :])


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
    hook = 'open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getpid(), child.pid))\ntime.sleep(30)'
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
    hook = 'open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getppid(), os.getpid()))\ntime.sleep(2)'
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
    hook = 'open(os.path.join(d, "probe-ready"), "w").write("%d %d" % (os.getppid(), os.getpid()))\ntime.sleep(30)'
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
    jid = c.submit(job(["sh", "-c", "echo w > checkpoints/c.pt; sleep 20"]))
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


# ---------------------------------------------------------------- round 3 fixes (PR 77)


def test_a_submit_whose_answer_is_lost_names_its_job_and_status_follows_it(tmp_path):
    """Round 3 ssh_slow_supervisor: submit gave up after a fixed 10 s wait and raised with no job id, the attempt
    was called failed, and the supervisor started later beside a resume. Now no window decides: the launch is not
    waited for, and a submit whose ssh answer is lost raises SubmitUnknown naming the job, which status follows."""
    from rplat.adapters.compute._paid import SubmitUnknown

    def answer_lost(script, stdin=b""):
        loop(script, stdin)  # the box ran the launch
        return 255, b"", b"Connection reset by peer"

    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=answer_lost)
    with pytest.raises(SubmitUnknown) as e:
        c.submit(job(["sh", "-c", 'echo w > "$RPLAT_CHECKPOINT_DIR/c.pt"']))
    jid = e.value.job_id
    reader = SSHCompute(host="box", base=str(tmp_path / "box"), run=loop)
    reader._jobs[jid] = job(["true"])
    assert reader.wait(jid, timeout=20).state == "succeeded"
    assert reader.pull_checkpoints(jid, tmp_path / "out") == ["c.pt"]


def test_a_launch_that_never_reached_the_box_is_never_started_and_a_late_one_cannot_start(tmp_path):
    """A submit whose ssh call failed before the box ran it: status settles it as never started (a marker), and the
    launch arriving late finds the marker and runs nothing."""
    from rplat.adapters.compute._paid import SubmitUnknown

    held = []

    def held_back(script, stdin=b""):
        held.append((script, stdin))
        return 255, b"", b"Connection timed out"

    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=held_back)
    with pytest.raises(SubmitUnknown) as e:
        c.submit(job(["sh", "-c", "echo ran > ran.txt; sleep 30"]))
    jid = e.value.job_id
    reader = SSHCompute(host="box", base=str(tmp_path / "box"), run=loop)
    reader._jobs[jid] = job(["true"])
    st = reader.status(jid)
    assert st.state == "failed" and "never started" in st.detail and not reader.dropped(jid)
    rc, _, _ = loop(*held[0])  # the launch arrives after all
    time.sleep(0.5)
    assert rc != 0 and not (tmp_path / "box" / jid).exists() and reader.status(jid).state == "failed"
    assert [r for r in reader.resources() if r.id == jid] == []


def test_a_sweep_stops_an_orphaned_ssh_job_before_its_last_pull(tmp_path):
    """Round 3 ssh_sweep_race: a dead runner's job writes on SIGTERM; the sweep pulled, then stopped it, so that save
    was never mirrored and no loss was recorded. Now the job is stopped first, then pulled: every file it wrote is
    mirrored."""
    from b14_kit import MEM, WS, dead_runner, home

    from rplat.improve import jobs

    writer = (
        "import os, signal, sys, time\nd = os.environ['RPLAT_CHECKPOINT_DIR']\n"
        "def save(n):\n    open(os.path.join(d, '.t'), 'w').write(n)\n"
        "    os.replace(os.path.join(d, '.t'), os.path.join(d, n))\n"
        "signal.signal(signal.SIGTERM, lambda *a: (save('on-term.json'), sys.exit(0)))\n"
        "i = 0\nwhile True:\n    i += 1\n    save('step-%06d.json' % i)\n    time.sleep(0.05)\n"
    )
    c = box(tmp_path)
    jid = c.submit(job([sys.executable, "-c", writer], seconds=60.0))
    ck = tmp_path / "box" / jid / "checkpoints"
    end = time.monotonic() + 20
    while len(list(ck.glob("step-*"))) < 5 and time.monotonic() < end:
        time.sleep(0.05)
    p, run_id = home(tmp_path), "job_0000000000000077"
    jobs.append(
        p.meta,
        WS,
        run_id,
        "run",
        target="box",
        adapter="ssh",
        name="x",
        command=["w"],
        command_digest="d",
        gpu=None,
        max_seconds=60.0,
        max_attempts=1,
        mirror=True,
        paid=False,
        member_id=MEM,
        env_keys=[],
    )
    jobs.append(p.meta, WS, run_id, "claim", attempt=1, runner=dead_runner())
    jobs.append(
        p.meta,
        WS,
        run_id,
        "attempt",
        attempt=1,
        job_id=jid,
        estimate_id="cost_0000000000000001",
        max_cost_usd="0.00",
        max_seconds=60.0,
        submitted_at=time.time(),
        started_at=time.time(),
        resumed_from={},
    )
    try:
        rep = jobs.sweep(p, "box", adapter=box(tmp_path), workspace_id=WS, terminate=True, teardown_s=2)
        j = jobs.journal(p.meta, WS, run_id)
        on_box = {x.name for x in ck.iterdir() if not x.name.startswith(".")}
        assert rep.terminated == [jid] and "on-term.json" in on_box, rep.problems
        assert on_box <= set(j.mirror()) and not j.of("mirror_failed"), sorted(on_box - set(j.mirror()))
    finally:
        c.terminate(jid)


def test_a_run_whose_submit_answer_is_lost_follows_the_job_and_never_runs_a_second_copy(tmp_path):
    """The runner side of ssh_slow_supervisor: the launch happened but its answer was lost. The attempt was called
    failed with no job (a resume then started a second copy beside it). Now the run follows the job it launched."""
    from b14_kit import MEM, WS, home, policy

    from rplat.improve import jobs

    def answer_lost(script, stdin=b""):
        rc, out, err = loop(script, stdin)
        return (255, b"", b"Connection reset by peer") if "nohup" in script else (rc, out, err)

    p = home(tmp_path)
    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=answer_lost)
    r = jobs.run_job(
        p,
        target="box",
        name="fit",
        command=["sh", "-c", 'echo w > "$RPLAT_CHECKPOINT_DIR/c.pt"'],
        max_seconds=30,
        workspace_id=WS,
        member_id=MEM,
        policy=policy(),
        adapter=c,
        poll_s=0.05,
        mirror_every_s=0.05,
        teardown_s=2.0,
    )
    launched = sorted(x.name for x in (tmp_path / "box").glob("ssh-*"))
    assert r.state == "succeeded" and [a.job_id for a in r.attempts] == launched, (r.reason, launched)
    assert "c.pt" in jobs.journal(p.meta, WS, r.run_id).mirror()


def test_a_status_read_while_the_launch_is_under_way_never_marks_it_never_started(tmp_path):
    """The other order of the never-started marker: the launch made its hidden directory first, so status (from
    another process) says it is being launched, never that it never started, and the launch goes on to run."""
    import re
    import threading

    def slow_launch(script, stdin=b""):
        return loop(re.sub(r"\nmv (\S+/\.ssh-\S+) ", r"\nsleep 1.5\nmv \1 ", script, count=1), stdin)

    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=slow_launch)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("jid", c.submit(job(["true"]))), daemon=True)
    t.start()
    end = time.monotonic() + 10
    while not list((tmp_path / "box").glob(".ssh-*")) and time.monotonic() < end:
        time.sleep(0.01)
    (hidden,) = (tmp_path / "box").glob(".ssh-*")
    jid = hidden.name[1:]
    reader = SSHCompute(host="box", base=str(tmp_path / "box"), run=loop)
    reader._jobs[jid] = job(["true"])
    seen = set()
    while t.is_alive() and time.monotonic() < end:
        _s = reader.status(jid)
        seen.add(_s.state if _s.state == "running" else (_s.state, _s.detail))
        time.sleep(0.05)
    t.join(10)
    assert out["jid"] == jid and seen == {"running"}, seen
    assert reader.wait(jid, timeout=20).state == "succeeded"


def test_a_cancel_that_lands_before_the_command_starts_is_a_cancel(tmp_path):
    """CI timing run on the round 3 head: submit no longer waits for the supervisor, so a cancel right after submit
    can land before the command starts. The command then never runs, and the job reads cancelled, not failed 127."""

    def cancel_first(script, stdin=b""):
        return loop(script.replace("nohup sh -c", ": > cancel\nnohup sh -c", 1), stdin)

    c = SSHCompute(host="box", base=str(tmp_path / "box"), run=cancel_first)
    jid = c.submit(job(["sh", "-c", "echo ran > ran.txt; sleep 30"]))
    st = c.wait(jid, timeout=20)
    assert st.state == "cancelled" and not (tmp_path / "box" / jid / "ran.txt").exists(), st.detail
