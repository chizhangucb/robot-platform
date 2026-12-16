"""CHI-1001: a job process that leaves its process group (``setsid``, a double fork) is still the job's. Cancel, the
time cap and the end of the job stop it, and the job is not over while it runs."""
import os
import signal
import sys
import textwrap
import time

import pytest

from rplat import slots
from rplat.adapters.compute import local
from rplat.slots import JobSpec

#: a python child that leaves the job's group and session, writes its pid, then sleeps
ESCAPE = "import os, sys, time; os.setsid(); open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)"


def spec(code: str, *args: str, seconds: float = 60.0) -> JobSpec:
    return JobSpec(name="t", command=(sys.executable, "-c", textwrap.dedent(code), *args), max_cost_usd=0.0,
                   max_seconds=seconds)


@pytest.fixture
def compute(tmp_path):
    c = slots.create("compute", "local", root=tmp_path / "jobs")
    yield c
    c.stop_all()


@pytest.fixture
def escaped():
    """Pids the tests' jobs leave behind: killed after the test whatever happened (only these pids)."""
    pids: list[int] = []
    yield pids
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _pid_from(path, escaped, within: float = 20.0) -> int:
    end = time.monotonic() + within
    while time.monotonic() < end:
        try:
            pid = int(path.read_text())
        except (OSError, ValueError):
            time.sleep(0.02)
            continue
        escaped.append(pid)
        return pid
    raise AssertionError(f"the job never wrote {path}")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill(0): it has ended, it waits for its new parent to reap it
    if sys.platform.startswith("linux"):
        try:
            with open(f"/proc/{pid}/stat", "rb") as f:
                stat = f.read()
            return stat[stat.rfind(b")") + 2:].split()[0] not in (b"Z", b"X")
        except OSError:
            return False
    import subprocess

    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and "Z" not in st


def _gone_within(pid: int, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def _starts_escapee(marker) -> str:
    return f"""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", {ESCAPE!r}, {str(marker)!r}])
        time.sleep(120)
    """


def test_cancel_stops_a_process_that_called_setsid(compute, tmp_path, escaped):
    marker = tmp_path / "escaped.pid"
    jid = compute.submit(spec(_starts_escapee(marker)))
    pid = _pid_from(marker, escaped)
    assert os.getpgid(pid) != compute._jobs[jid].proc.pid  # it really left the job's group
    st = compute.cancel(jid)
    assert st.state == "cancelled", st
    assert _gone_within(pid, 2.0), "the setsid child outlived the cancel"


def test_the_time_cap_stops_a_process_that_called_setsid(compute, tmp_path, escaped):
    marker = tmp_path / "escaped.pid"
    jid = compute.submit(spec(_starts_escapee(marker), seconds=3.0))
    pid = _pid_from(marker, escaped)
    st = compute.wait(jid, timeout=30)
    assert st.state == "failed" and "timed out" in st.detail, st
    assert _gone_within(pid, 2.0), "the setsid child outlived the time cap"


def test_a_daemon_whose_parent_exited_is_still_followed(compute, tmp_path, escaped):
    """The classic double fork: setsid, fork again, the middle process exits, so the daemon is nobody's child in
    the job. Its environment still carries the job's token. The job exits 0 and leaves it running: not a success,
    and the daemon is stopped."""
    marker = tmp_path / "escaped.pid"
    code = f"""
        import os, sys, time
        if os.fork() == 0:
            os.setsid()
            if os.fork() == 0:
                os.execv(sys.executable, [sys.executable, "-c", {ESCAPE.replace("os.setsid(); ", "")!r},
                                          {str(marker)!r}])
            os._exit(0)
        os.wait()
        while not os.path.exists({str(marker)!r}):
            time.sleep(0.02)
    """
    jid = compute.submit(spec(code))
    pid = _pid_from(marker, escaped)
    st = compute.wait(jid, timeout=30)
    assert st.state == "failed" and "were still running" in st.detail, st
    assert _gone_within(pid, 2.0), "the daemon outlived its job"


def test_the_job_is_not_over_while_its_process_list_cannot_be_read(compute, monkeypatch):
    """Fail closed: a process list that cannot be read never reads as "nothing left", and a job whose leftovers
    cannot be told never ends as a success."""
    def broken(token, pgid):
        raise OSError("ps: not found")

    monkeypatch.setattr(local, "_outside_group", broken)
    jid = compute.submit(spec("pass"))
    end = time.monotonic() + 20
    while "cannot list its processes" not in compute.status(jid).detail and time.monotonic() < end:
        time.sleep(0.05)
    st = compute.status(jid)
    assert st.state == "running" and "cannot list its processes" in st.detail, st
    time.sleep(0.5)
    assert compute.status(jid).state == "running"
    monkeypatch.undo()
    st = compute.wait(jid, timeout=30)
    assert st.state == "failed" and "could not be told" in st.detail, st


def test_a_job_that_starts_nothing_else_still_succeeds(compute):
    st = compute.wait(compute.submit(spec("print('ok')")), timeout=30)
    assert st.state == "succeeded" and st.detail == "exit status 0"


def test_the_scan_finds_only_this_jobs_processes(tmp_path, escaped):
    """Another token, or no token, is never the job's: nothing outside the job is ever signalled."""
    import subprocess

    marker = tmp_path / "other.pid"
    env = {**os.environ, local.TOKEN_ENV: "someone-else"}
    p = subprocess.Popen([sys.executable, "-c", ESCAPE, str(marker)], env=env)
    try:
        pid = _pid_from(marker, escaped)
        assert pid not in local._outside_group("this-job", os.getpgrp() + 10**7)
        assert pid in local._outside_group("someone-else", os.getpgrp() + 10**7)
    finally:
        p.kill()
        p.wait()


def test_the_supervisor_follows_a_setsid_child_when_its_owner_dies(tmp_path, escaped):
    """The owner (the process that submitted the job) is killed: the supervisor stops the job's group and every
    process of the job outside it too."""
    import subprocess

    marker = tmp_path / "escaped.pid"
    owner = textwrap.dedent(f"""
        import sys, time
        from rplat import slots
        from rplat.slots import JobSpec
        c = slots.create("compute", "local", root={str(tmp_path / "jobs")!r})
        c.submit(JobSpec(name="t", command=(sys.executable, "-c", {textwrap.dedent(_starts_escapee(marker))!r}),
                         max_cost_usd=0.0, max_seconds=120.0))
        time.sleep(120)
    """)
    o = subprocess.Popen([sys.executable, "-c", owner])
    try:
        pid = _pid_from(marker, escaped)
        o.send_signal(signal.SIGKILL)
        o.wait()
        assert _gone_within(pid, local.GRACE_S + 5.0), "the setsid child outlived its owner"
    finally:
        if o.poll() is None:
            o.kill()
            o.wait()


# ---------------------------------------------------------------- round 1: the list is read before the group goes

#: a child that leaves the group, carries no token (its environment is cleared) and ignores SIGTERM
STUBBORN = ("import os, signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(120)")


def _starts_stubborn(marker) -> str:
    return f"""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", {STUBBORN!r}, {str(marker)!r}], start_new_session=True, env={{}})
        time.sleep(120)
    """


def test_a_tokenless_child_that_ignores_sigterm_is_stopped_after_its_parent_dies(compute, tmp_path, escaped):
    """The child is found as its parent's descendant only while the parent lives. The list is read before the group
    is signalled, and a child seen once is followed by its start time after its parent is gone: SIGTERM does not
    stop it, SIGKILL does, and the job is not over until it is gone."""
    marker = tmp_path / "stubborn.pid"
    jid = compute.submit(spec(_starts_stubborn(marker)))
    pid = _pid_from(marker, escaped)
    assert os.getpgid(pid) != compute._jobs[jid].proc.pid
    st = compute.cancel(jid)
    assert not _alive(pid), f"the child outlived the cancel, which said {st}"
    assert st.state == "cancelled" and f"[{pid}] outside it" in st.detail, st


def test_a_child_that_survives_is_never_reported_stopped(compute, tmp_path, escaped, monkeypatch):
    """A process of the job that is still alive after SIGKILL keeps the job running, named; the job ends only once
    it is gone, and its status never says it was stopped before then."""
    monkeypatch.setattr(local, "GRACE_S", 0.3)
    monkeypatch.setattr(local, "KILL_WAIT_S", 0.5)
    marker = tmp_path / "stubborn.pid"
    jid = compute.submit(spec(_starts_stubborn(marker)))
    pid = _pid_from(marker, escaped)
    real_kill = local._kill
    monkeypatch.setattr(local, "_kill", lambda p, sig: None if p == pid else real_kill(p, sig))
    st = compute.cancel(jid)
    assert _alive(pid)
    assert st.state == "running" and "stopped" not in st.detail and str(pid) in st.detail, st
    monkeypatch.setattr(local, "_kill", real_kill)
    st = compute.wait(jid, timeout=30)
    assert st.state == "cancelled" and not _alive(pid), st


def test_a_pid_seen_once_and_now_another_process_is_not_the_jobs(escaped):
    """A process seen outside the group is followed by pid and start time: a new process that got the same pid is
    not the job's, so it is never counted or signalled."""
    import subprocess

    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                         env={**os.environ, local.TOKEN_ENV: "seen-token"})
    try:
        escaped.append(p.pid)
        seen: dict = {}
        end = time.monotonic() + 10
        while p.pid not in seen and time.monotonic() < end:
            seen = local._outside_group("seen-token", os.getpgrp() + 10**7)
        assert p.pid in seen and seen[p.pid]
        assert local._still_running({p.pid: seen[p.pid]}) == {p.pid}
        assert local._still_running({p.pid: b"Thu Jan  1 00:00:00 1970"}) == set()  # the same pid, another process
    finally:
        p.kill()
        p.wait()
    assert local._still_running({p.pid: seen[p.pid]}) == set()


def test_the_supervisor_follows_a_tokenless_child_that_ignores_sigterm_when_its_owner_dies(tmp_path, escaped):
    """The owner-death path does what the watcher does: the list is read before the group is signalled, and a child
    seen at SIGTERM gets SIGKILL after its parent is gone."""
    import subprocess

    marker = tmp_path / "stubborn.pid"
    owner = textwrap.dedent(f"""
        import sys, time
        from rplat import slots
        from rplat.slots import JobSpec
        c = slots.create("compute", "local", root={str(tmp_path / "jobs")!r})
        c.submit(JobSpec(name="t", command=(sys.executable, "-c", {textwrap.dedent(_starts_stubborn(marker))!r}),
                         max_cost_usd=0.0, max_seconds=120.0))
        time.sleep(120)
    """)
    o = subprocess.Popen([sys.executable, "-c", owner])
    try:
        pid = _pid_from(marker, escaped)
        o.send_signal(signal.SIGKILL)
        o.wait()
        assert _gone_within(pid, local.GRACE_S + 5.0), "the child outlived its owner"
    finally:
        if o.poll() is None:
            o.kill()
            o.wait()


def test_a_job_signalled_without_its_process_list_never_ends_as_stopped(compute, tmp_path, escaped, monkeypatch):
    """Grok self-check: the list cannot be read when the group is signalled, and reads again after. A child that
    left the group and lost its parent then cannot be found: the job ends failed and says the list was missing,
    never "cancelled: process group stopped"."""
    marker = tmp_path / "stubborn.pid"
    jid = compute.submit(spec(_starts_stubborn(marker)))
    _pid_from(marker, escaped)  # killed after the test by the fixture
    real_list, real_group = local._outside_group, local._signal_group
    state = {"signalled": False}

    def listing(token, pgid):
        if not state["signalled"]:
            raise OSError("ps: not found")
        return real_list(token, pgid)

    def group(pgid, sig):
        state["signalled"] = True
        real_group(pgid, sig)

    monkeypatch.setattr(local, "_outside_group", listing)
    monkeypatch.setattr(local, "_signal_group", group)
    st = compute.cancel(jid)
    assert st.state == "failed", st
    assert "could not be read when it was signalled (cannot list its processes (OSError: ps: not found))" in st.detail


# ---------------------------------------------------------------- round 2: a gone group's id is never used again


def _group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_a_gone_group_is_never_signalled_or_listed_by_its_id_again(compute, tmp_path, escaped, monkeypatch):
    """Round 2 (Codex): a process of the job outside its group outlives SIGKILL (here its kill is suppressed, as for
    EPERM), so the job keeps retrying after its group is gone. That group's id can be an unrelated group's by then:
    it is never signalled again, and the outside list is no longer seeded from it."""
    monkeypatch.setattr(local, "GRACE_S", 0.3)
    monkeypatch.setattr(local, "KILL_WAIT_S", 0.5)
    marker = tmp_path / "escaped.pid"
    jid = compute.submit(spec(f"""
        import subprocess, sys, time
        subprocess.Popen([sys.executable, "-c", {ESCAPE!r}, {str(marker)!r}])
        time.sleep(120)
    """))
    pid = _pid_from(marker, escaped)
    pgid = compute._jobs[jid].proc.pid
    real_kill, real_group, real_list = local._kill, local._signal_group, local._outside_group
    stale: list = []

    def group(pg, sig):
        if not _group_exists(pg):
            stale.append(("signalled", pg, sig))
        real_group(pg, sig)

    def listing(token, pg):
        if pg is not None and not _group_exists(pg):
            stale.append(("listed by", pg))
        return real_list(token, pg)

    monkeypatch.setattr(local, "_kill", lambda p, sig: None if p == pid else real_kill(p, sig))
    monkeypatch.setattr(local, "_signal_group", group)
    monkeypatch.setattr(local, "_outside_group", listing)
    st = compute.cancel(jid)
    end = time.monotonic() + 3.0  # a few retries after the group is gone
    while time.monotonic() < end and _group_exists(pgid):
        time.sleep(0.05)
    time.sleep(2.5)
    assert _alive(pid) and not _group_exists(pgid), st
    assert stale == [], f"the gone group {pgid} was used again: {stale[:3]}"
    monkeypatch.setattr(local, "_kill", real_kill)
    st = compute.wait(jid, timeout=30)
    assert st.state == "cancelled" and not _alive(pid), st


def test_a_listed_pid_that_is_another_process_by_its_signal_is_left_alone(compute, tmp_path, escaped, monkeypatch):
    """Round 2: each outside pid is checked to be the same process (its start time) right before its signal. One
    that ended after the list was read, its pid now another process's, is never signalled."""
    import subprocess

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    escaped.append(other.pid)
    jid = compute.submit(spec("import time; time.sleep(120)"))
    calls = {"n": 0}

    def listing(token, pg):  # the first read lists a job process whose pid is ``other``'s by the time of its signal
        calls["n"] += 1
        return {other.pid: b"Thu Jan  1 00:00:00 1970"} if calls["n"] == 1 else {}

    monkeypatch.setattr(local, "_outside_group", listing)
    st = compute.cancel(jid)
    try:
        assert st.state == "cancelled", st
        assert other.poll() is None, "an unrelated process with a listed pid was signalled"
    finally:
        other.kill()
        other.wait()
