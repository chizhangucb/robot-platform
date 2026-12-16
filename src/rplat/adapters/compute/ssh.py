"""ssh: jobs on an on-prem box reached over ssh. Free to run (the box is ours), tracked like any other job.

Each job gets a directory on the box, ``<base>/<job id>/``, holding ``checkpoints/`` (``CHECKPOINT_ENV``), ``log``,
``env.json`` (mode 600), ``sup.pid``, ``child.pid``, ``cmd.pid``, ``cmd_exit.json`` once the command exits and,
once it is over, ``exit.json``. A small supervisor (``SUPERVISOR``, ``python3`` on the box) runs the command in its own session with
the job's time cap, stops the command's whole process group on a cancel (a ``cancel`` file) or at the cap (SIGTERM,
``GRACE_S``, SIGKILL), and writes ``exit.json`` once, atomically, after the group is gone. The command runs under a
small wrapper (``WRAPPER``, the group's leader) that waits for it and writes its exit status to ``cmd_exit.json``,
so a command that finishes after its supervisor was killed is read as finished, not lost.

There is no moment where anything of the job runs and nothing on the box names it, and no clock decides it:

- the job directory is filled under a hidden name holding ``launch.pid`` (the launching shell) and only then renamed
  into place; the launching shell starts the process that becomes the supervisor and names it in ``sup.pid``
  before the shell exits. That process runs nothing until ``sup.pid`` exists: if the launching shell is gone first,
  it exits without running anything. The supervisor makes itself the leader of its own process group (``sup.pid``
  names it);
- the command's process is forked into that group and stays there until it has written ``child.pid`` (its own pid)
  and made its own session (process group ``child.pid``); it execs nothing if a ``cancel`` file is already there;
- the wrapper forks the command in that group; the command writes ``cmd.pid`` (its own pid) before it execs, so a
  command that makes its own group or session is in process group ``cmd.pid`` (a process it starts that makes yet
  another session is not followed: the same limit as before the wrapper).

So the job could still run, start or write while ``launch.pid`` (before ``sup.pid`` exists) or ``sup.pid`` runs, or
process group ``sup.pid``, ``child.pid`` or ``cmd.pid`` has a member; once none does, nothing of it runs. ``exit.json``, written by
the supervisor after the command's group is gone, is the job's own final record.

``submit`` does not wait for the supervisor (no time window decides anything). The job id is chosen here before the
launch, so a submit whose ssh call fails or times out raises ``SubmitUnknown`` naming it: the job may have started,
and ``status`` tells. A job whose directory never appeared is settled by a marker: ``status`` creates the hidden
launch directory itself (``mkdir`` is atomic), so a launch still on its way fails instead of starting, and the job
is failed as never started.

- ``status`` reads ``exit.json``. With no ``exit.json`` and nothing of the job running, a ``cmd_exit.json`` (and no
  ``cancel``) means the command finished on its own after its supervisor was killed: its exit status stands, and it
  is not dropped (a resume would run it again). With neither (the box rebooted, someone killed the supervisor and
  the command too), the job is failed and ``dropped``: the box lost it, the command did not fail. A command still
  running or starting without its supervisor is running, never dropped.
- ``resources`` lists every job directory on the box whose supervisor or command still runs (cost 0: the box is
  not rented).
- Files move with ``tar`` over the same ssh connection; pulled archives are unpacked with the ``data`` filter, so no
  link, device or path outside the destination comes back.

Every remote call runs through ``run`` (``(script, stdin bytes) -> (exit status, stdout, stderr)``): by default
``ssh -o BatchMode=yes <host> sh -c <script>``. Tests pass a runner that runs the script on this machine.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import secrets
import shlex
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from rplat.adapters.compute._paid import Resource, SubmitUnknown, checkpoint_names
from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

GRACE_S = 2.0
DEFAULT_BASE = "$HOME/.rplat-jobs"
_HOST = re.compile(r"^[A-Za-z0-9_.@:\[\]-]+$")
_JOB_ID = re.compile(r"^ssh-[0-9a-f]{12}$")
Runner = Callable[[str, bytes], "tuple[int, bytes, bytes]"]

#: Runs on the box as the command's process: ``python3 wrap.py <job dir> -- <command...>``. It runs the command in
#: its own process group (the one ``child.pid`` names), waits for it, writes ``cmd_exit.json`` (``{"rc"}``, the
#: command's status as ``Popen`` gives it) and exits the same way. SIGTERM, SIGHUP and SIGINT reach the command
#: through the group; the wrapper only waits on, so the status is the command's own. The command writes ``cmd.pid``
#: (its own pid) before it execs: not a group leader here, it may make its own group or session, and that group (the
#: one ``cmd.pid`` names) is checked and signalled with the other two; the wrapper passes on a signal it gets to it.
WRAPPER = r"""
import json, os, signal, subprocess, sys
d, cmd = sys.argv[1], sys.argv[3:]
p = None
def passed(n, f):
    try:
        if p is not None and p.poll() is None and os.getpgid(p.pid) != os.getpgid(0):
            os.killpg(p.pid, n)  # the command left this group: a signal to the group missed it
    except OSError:
        pass
for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(s, passed)
def named():
    tmp = os.path.join(d, ".cmd.pid")
    with open(tmp, "w") as f:
        f.write(str(os.getpid()))
    os.replace(tmp, os.path.join(d, "cmd.pid"))
def record(rc):
    tmp = os.path.join(d, ".cmd_exit.json")
    with open(tmp, "w") as f:
        json.dump({"rc": rc}, f)
    os.replace(tmp, os.path.join(d, "cmd_exit.json"))
try:
    p = subprocess.Popen(cmd, preexec_fn=named)
except (OSError, subprocess.SubprocessError) as e:  # never started: a failed command, not a lost one
    sys.stdout.write("cannot start the command: %s\n" % e)
    sys.stdout.flush()
    record(127)
    sys.exit(127)
rc = p.wait()
record(rc)
if rc < 0:
    try:
        signal.signal(-rc, signal.SIG_DFL)
    except (OSError, ValueError):
        pass
    os.kill(os.getpid(), -rc)
sys.exit(rc)
"""

#: Runs on the box: ``python3 -c SUPERVISOR <job dir> <max seconds> -- <command...>``. Detached by the launcher.
SUPERVISOR = r"""
import json, os, signal, subprocess, sys, time
d, max_s = sys.argv[1], float(sys.argv[2])
cmd = sys.argv[4:]
try:
    os.setsid()
except OSError:
    pass
if os.getpgid(0) != os.getpid():
    os.setpgid(0, 0)  # the leader of its own group: process group sup.pid holds the command until it has its own
def record(name, pid):
    with open(os.path.join(d, "." + name), "w") as f:
        f.write(str(pid))
    os.replace(os.path.join(d, "." + name), os.path.join(d, name))
record("sup.pid", os.getpid())  # the launcher wrote it before exec; again here, before the command exists
with open(os.path.join(d, "env.json")) as f:
    extra = json.load(f)
env = dict(os.environ, **extra)
env["RPLAT_CHECKPOINT_DIR"] = os.path.join(d, "checkpoints")
def named():
    # In the command's process, before it execs. Until its setsid below it is in process group sup.pid; it writes
    # child.pid first, so one of the two groups holds it at every moment, whenever the supervisor is killed.
    record("child.pid", os.getpid())
    os.setsid()
    if os.path.exists(os.path.join(d, "cancel")):
        raise RuntimeError("cancelled before the command started")
def finish(rc, why):
    tmp = os.path.join(d, ".exit.json")
    with open(tmp, "w") as f:
        json.dump({"rc": rc, "why": why}, f)
    os.replace(tmp, os.path.join(d, "exit.json"))
try:
    with open(os.path.join(d, "log"), "ab") as out:
        child = subprocess.Popen([sys.executable, os.path.join(d, "wrap.py"), d, "--"] + cmd, cwd=d, env=env,
                                 stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, preexec_fn=named)
except (OSError, subprocess.SubprocessError) as e:  # never started: a failed command, not a lost one
    with open(os.path.join(d, "log"), "ab") as out:
        out.write(("cannot start the command: %s\n" % e).encode())
    # a cancel that came before the command started (submit does not wait for the supervisor) is a cancel
    finish(127, "cancelled" if os.path.exists(os.path.join(d, "cancel")) else "exited")
    sys.exit(0)
# the command runs and child.pid names its process group
deadline, why = time.monotonic() + max_s, "exited"
while child.poll() is None:
    if os.path.exists(os.path.join(d, "cancel")):
        why = "cancelled"
    elif time.monotonic() >= deadline:
        why = "timed out"
    if why != "exited":
        break
    time.sleep(0.05)
def groups():
    # child.pid's group, and the command's own if it made one (cmd.pid: the wrapper's child, which may leave it)
    gs = [child.pid]
    try:
        with open(os.path.join(d, "cmd.pid")) as f:
            g = int(f.read())
        if g > 1 and g != child.pid:
            gs.append(g)
    except (OSError, ValueError):
        pass
    return gs
def gone():
    for g in groups():
        try:
            os.killpg(g, 0)
            return False
        except ProcessLookupError:
            continue
        except PermissionError:
            return False
    return child.poll() is not None
def signal_all(sig):
    for g in groups():
        try:
            os.killpg(g, sig)
        except OSError:
            pass
if why != "exited" or not gone():
    signal_all(signal.SIGTERM)
    end = time.monotonic() + GRACE
    while not gone() and time.monotonic() < end:
        child.poll(); time.sleep(0.02)
    while not gone():
        signal_all(signal.SIGKILL)
        child.poll(); time.sleep(0.05)
finish(child.wait(), why)
""".replace("GRACE", repr(GRACE_S))


#: ``_GROUPS <signal number> <pid files...>``: signal each process group named in those files (0: only check).
#: Exit 0 when one of them exists (a group whose members are another user's counts as existing). python3 (the box
#: has it for the supervisor) and not ``kill -- -pgid``: dash, the usual Linux ``sh``, does not take that form.
_GROUPS = ("python3 -c 'import os, sys\n"
           "sig, hit = int(sys.argv[1]), False\n"
           "for f in sys.argv[2:]:\n"
           "    try:\n"
           "        g = int(open(f).read())\n"
           "    except (OSError, ValueError):\n"
           "        continue\n"
           "    if g <= 1:\n"
           "        continue\n"
           "    try:\n"
           "        os.killpg(g, sig)\n"
           "        hit = True\n"
           "    except PermissionError:\n"
           "        hit = hit or sig == 0\n"
           "    except OSError:\n"
           "        pass\n"
           "sys.exit(0 if hit else 1)'")
#: Shell lines, run in a job dir: ``alive`` is 1 while the launching shell or the supervisor runs, 2 while both are
#: gone but process group ``sup.pid``, ``child.pid`` or ``cmd.pid`` still has a member (a command starting or running without
#: its supervisor), else 0. ``exit.json`` (the supervisor's own final record, written once the command's group is
#: gone) is 0. The launching shell is checked first: it writes ``sup.pid`` before it exits, so once it is seen gone,
#: ``sup.pid`` read next is there or never will be (checked the other way round, a launch finishing between the two
#: reads looked stopped).
_ALIVE = ('alive=0\nif [ -f exit.json ]; then alive=0\n'
          'elif [ -f launch.pid ] && kill -0 "$(cat launch.pid)" 2>/dev/null; then alive=1\n'
          'elif [ -f sup.pid ] && kill -0 "$(cat sup.pid)" 2>/dev/null; then alive=1\n'
          f'elif {_GROUPS} 0 sup.pid child.pid cmd.pid 2>/dev/null; then alive=2\n'
          'fi\n')
#: Shell lines, run in a job dir: ask the supervisor to stop (``cancel``: a command not yet exec'd never runs). With
#: the supervisor gone, its command's groups are stopped here: TERM, then KILL after the grace period.
_STOP = (': > cancel\n' + _ALIVE +
         f'if [ $alive = 2 ]; then {_GROUPS} 15 sup.pid child.pid cmd.pid 2>/dev/null || true; i=0\n'
         f'while {_GROUPS} 0 sup.pid child.pid cmd.pid 2>/dev/null && [ $i -lt GRACE_TICKS ]; do sleep 0.1; i=$((i+1)); '
         'done\n'
         f'{_GROUPS} 9 sup.pid child.pid cmd.pid 2>/dev/null || true; fi\n').replace("GRACE_TICKS", str(int(GRACE_S * 10)))


def _ssh_runner(host: str) -> Runner:
    def run(script: str, stdin: bytes = b"") -> tuple[int, bytes, bytes]:
        p = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", host,
                            "sh -c " + shlex.quote(script)], input=stdin, capture_output=True, timeout=300)
        return p.returncode, p.stdout, p.stderr
    return run


@register("compute", "ssh")
class SSHCompute(Compute):
    """An on-prem box over ssh: a time cap per job, a supervisor on the box, free to run."""

    CAPABILITIES = frozenset({"gpu"})
    REQUIRES = ("env:RPLAT_SSH_HOST",)
    BLOCKS = "training on an on-prem box over ssh"

    def __init__(self, host: str | None = None, base: str = DEFAULT_BASE, run: Runner | None = None):
        host = host if host is not None else os.environ.get("RPLAT_SSH_HOST")
        if run is None:
            if not isinstance(host, str) or not _HOST.fullmatch(host) or host.startswith("-"):
                raise ValueError(f"ssh host must be a plain host name (user@host allowed), got {host!r}")
        if base != DEFAULT_BASE and not (isinstance(base, str) and base.startswith("/") and "'" not in base):
            raise ValueError(f"base must be {DEFAULT_BASE!r} or an absolute path, got {base!r}")
        self.host = host
        self.base = base
        self._run = run or _ssh_runner(host)
        self._jobs: dict[str, JobSpec] = {}
        self._lock = threading.Lock()

    def _base(self) -> str:
        return f'"{self.base}"' if self.base == DEFAULT_BASE else shlex.quote(self.base)

    def _dir(self, job_id: str) -> str:
        if not _JOB_ID.fullmatch(job_id):
            raise KeyError(f"no job {job_id!r}")
        return f"{self._base()}/{job_id}"

    def _call(self, script: str, stdin: bytes = b"", what: str = "") -> bytes:
        rc, out, err = self._run("set -e\n" + script, stdin)
        if rc != 0:
            raise RuntimeError(f"ssh {self.host} {what} failed (exit {rc}): "
                               f"{err.decode(errors='replace').strip()[-300:]}")
        return out

    # ------------------------------------------------------------ the slot

    def estimate(self, job: JobSpec) -> CostEstimate:
        return CostEstimate(0.0, "estimate", "runs on our own box: no charge")

    def submit(self, job: JobSpec) -> str:
        return self.submit_resumable(job, None)

    def submit_resumable(self, job: JobSpec, resume_from: str | Path | None) -> str:
        if not job.command or not all(isinstance(c, str) and c for c in job.command):
            raise ValueError("a job needs a command of non-empty strings")
        ms = job.max_seconds
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not (math.isfinite(ms) and ms > 0):
            raise ValueError(f"max_seconds must be a finite number > 0, got {ms!r}")
        cap = job.max_cost_usd
        if isinstance(cap, bool) or not isinstance(cap, (int, float)) or not (math.isfinite(cap) and cap >= 0):
            raise ValueError(f"max_cost_usd must be a finite number >= 0, got {cap!r}")
        if self.estimate(job).usd > cap:
            raise OverBudget(f"job {job.name!r} is above its cap {cap}")
        if job.workdir is not None:
            raise ValueError("ssh jobs run in their own directory on the box: a local workdir does not exist there")
        if resume_from is not None and not Path(resume_from).is_dir():
            raise ValueError(f"resume_from {resume_from} is not a directory")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in dict(job.env).items()):
            raise ValueError("job env must map strings to strings")
        jid = f"ssh-{secrets.token_hex(6)}"
        d = self._dir(jid)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            def add(name: str, data: bytes, mode: int = 0o600) -> None:
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), mode
                tar.addfile(info, io.BytesIO(data))
            add("env.json", json.dumps(dict(job.env)).encode())
            add("sup.py", SUPERVISOR.encode())
            add("wrap.py", WRAPPER.encode())
            if resume_from is not None:
                for name in checkpoint_names(Path(resume_from)):
                    add(f"checkpoints/{name}", (Path(resume_from) / name).read_bytes())
        rest = " ".join(shlex.quote(a) for a in (repr(float(ms)), "--", *job.command))
        hidden = self._hidden(jid)
        # The launching shell names itself (launch.pid) before the directory is visible, starts the process that
        # becomes the supervisor and names it (sup.pid, the same pid after exec) before it exits. That process runs
        # nothing until sup.pid exists; with the launching shell gone first it exits. mkdir (not -p) of the hidden
        # directory fails when status already marked the job never started.
        sup = ('L=$1; shift; while [ ! -f sup.pid ]; do kill -0 "$L" 2>/dev/null || [ -f sup.pid ] || exit 0; '
               'sleep 0.01; done; exec python3 sup.py "$@"')
        script = (f"umask 077\nmkdir -p {self._base()}\nmkdir {hidden}\ncd {hidden}\necho $$ > .launch\nmv -f .launch launch.pid\n"
                  f"mkdir checkpoints\ntar -xf -\nmv {hidden} {d}\ncd {d}\n"
                  f"nohup sh -c {shlex.quote(sup)} rplat-sup $$ \"$PWD\" {rest} >/dev/null 2>&1 </dev/null &\n"
                  "echo $! > .launched\nmv -f .launched sup.pid\n")
        with self._lock:  # known before the call: a submit whose answer is lost is still followed by its id
            self._jobs[jid] = job
        try:
            self._call(script, buf.getvalue(), "submit")
        except Exception as e:  # noqa: BLE001 - the launch may have happened: status tells
            raise SubmitUnknown(f"ssh {self.host} submit of {jid}: the outcome is unknown ({type(e).__name__}: "
                                f"{e}); status tells whether it started", job_id=jid) from e
        return jid

    def _hidden(self, job_id: str) -> str:
        self._dir(job_id)
        return f"{self._base()}/.{job_id}"

    def _known(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"no job {job_id!r}")

    def _probe(self, job_id: str) -> dict:
        """exit.json if written, else whether the supervisor, or failing that the command, still runs. Liveness is
        checked first and exit.json after: the supervisor writes exit.json before it exits, so a supervisor found
        gone has either written it (read next) or lost the job. A command still running without its supervisor is
        running (it still uses the box), never dropped: a resume beside it would run two copies."""
        d, h = self._dir(job_id), self._hidden(job_id)
        # No job directory: the launch is under way (the hidden directory and its launching shell exist), or it never
        # got that far. Then the hidden directory is created here with a ``void`` marker, so a launch still on its
        # way fails at its own mkdir: never started, for good. A directory renamed into place meanwhile is read.
        never = (f"if [ ! -d {d} ]; then\n"
                 f"  if mkdir -p {self._base()} && mkdir {h} 2>/dev/null; then : > {h}/void; fi\n"
                 f"  if [ ! -d {d} ]; then\n"
                 f"    if [ -f {h}/void ] && [ ! -d {d} ]; then echo NEVER; exit 0; fi\n"
                 f"    lp=$(cat {h}/launch.pid 2>/dev/null || true)\n"
                 f"    if [ -n \"$lp\" ] && ! kill -0 \"$lp\" 2>/dev/null && [ ! -d {d} ]; then echo NEVER; exit 0; fi\n"
                 f"    if [ ! -d {d} ]; then echo LAUNCHING; exit 0; fi\n"
                 "  fi\nfi\n")
        out = self._call(f"{never}cd {d}\n{_ALIVE}if [ -f exit.json ]; then echo EXIT; cat exit.json; "
                         "elif [ $alive = 1 ]; then echo RUNNING; elif [ $alive = 2 ]; then echo ORPHAN; "
                         "elif [ -f cmd_exit.json ] && [ ! -f cancel ]; then echo CMDEXIT; cat cmd_exit.json; "
                         "else echo GONE; fi\n", what="status").decode(errors="replace")
        head, _, rest = out.partition("\n")
        if head == "CMDEXIT":  # the supervisor was killed, and the command then finished on its own
            try:
                d = json.loads(rest)
                if not isinstance(d.get("rc"), int) or isinstance(d.get("rc"), bool):
                    raise ValueError("unexpected fields")
            except (ValueError, AttributeError) as e:
                return {"state": "failed", "detail": f"cmd_exit.json does not read ({e})", "dropped": False}
            head, rest = "EXIT", json.dumps({"rc": d["rc"], "why": "exited"})
        if head == "EXIT":
            try:
                d = json.loads(rest)
                if not isinstance(d.get("rc"), int) or d.get("why") not in ("exited", "timed out", "cancelled"):
                    raise ValueError("unexpected fields")
            except ValueError as e:
                return {"state": "failed", "detail": f"exit.json does not read ({e})", "dropped": False}
            rc, why = d["rc"], d["why"]
            if why == "cancelled":
                return {"state": "cancelled", "detail": f"cancelled: exit status {rc}", "dropped": False}
            if why == "timed out":
                return {"state": "failed", "detail": f"timed out at its cap: exit status {rc}", "dropped": False}
            if rc == 0:
                return {"state": "succeeded", "detail": "exit status 0", "dropped": False}
            return {"state": "failed", "detail": (f"killed by signal {-rc}" if rc < 0 else f"exit status {rc}"),
                    "dropped": False}
        if head == "NEVER":
            return {"state": "failed", "detail": f"never started on {self.host}: its launch did not get as far as "
                                                  "its job directory", "dropped": False}
        if head == "LAUNCHING":
            return {"state": "running", "detail": f"being launched on {self.host}", "dropped": False}
        if head == "RUNNING":
            return {"state": "running", "detail": f"running on {self.host}", "dropped": False}
        if head == "ORPHAN":
            return {"state": "running", "detail": f"its supervisor on {self.host} is gone but the command still "
                                                  "runs (or is starting); cancel or terminate stops it",
                    "dropped": False}
        if head == "GONE":
            return {"state": "failed", "detail": f"dropped: the supervisor on {self.host} is gone and wrote no exit",
                    "dropped": True}
        return {"state": "running", "detail": f"unknown answer from {self.host}: {head!r}; still tracked",
                "dropped": False}

    def status(self, job_id: str) -> JobStatus:
        self._known(job_id)
        p = self._probe(job_id)
        return JobStatus(job_id, p["state"], 0.0, p["detail"])

    def cancel(self, job_id: str) -> JobStatus:
        self._known(job_id)
        st = self.status(job_id)
        if st.done:
            return st
        self._call(f"cd {self._dir(job_id)}\n{_STOP}", what="cancel")
        try:
            return self.wait(job_id, timeout=GRACE_S + 15.0, poll=0.1)
        except TimeoutError:
            return self.status(job_id)

    def active(self) -> tuple[str, ...]:
        with self._lock:
            ids = list(self._jobs)
        return tuple(j for j in ids if not self.status(j).done)

    def logs(self, job_id: str) -> str:
        self._known(job_id)
        return self._call(f"cd {self._dir(job_id)}\ncat log 2>/dev/null || true\n", what="logs").decode(
            errors="replace")

    # ------------------------------------------------------------ tracking (rplat.adapters.compute._paid)

    def resources(self) -> tuple[Resource, ...]:
        base = self._base()
        out = self._call(f"[ -d {base} ] || exit 0\ncd {base}\nfor j in ssh-*; do\n[ -d \"$j\" ] || continue\n"
                         f"(cd \"$j\" && {{\n{_ALIVE}"
                         "if [ $alive != 0 ]; then echo \"$j running\"; else echo \"$j stopped\"; fi\n})\ndone\n",
                         what="resources")
        res = []
        for line in out.decode(errors="replace").splitlines():
            parts = line.split()
            if len(parts) != 2 or not _JOB_ID.fullmatch(parts[0]):
                continue
            state = "stopped" if parts[1] == "stopped" else "running"  # anything else is still tracked
            res.append(Resource(id=parts[0], job_id=parts[0], state=state, usd_per_hour=0.0, cost_usd=0.0,
                                started_at=0.0, detail=f"on {self.host}"))
        return tuple(res)

    def terminate(self, resource_id: str) -> None:
        d = self._dir(resource_id)
        self._call(f"[ -d {d} ] || exit 0\ncd {d}\n{_STOP}", what="terminate")

    def halt(self, job_id: str, timeout_s: float) -> bool:
        """Stop the job's command and keep its files on the box. True once the box shows nothing of it runs (its
        supervisor's exit.json, or no process of it left); False if not within ``timeout_s``. Any process can halt
        any job directory on the box (a sweep stops a dead runner's job)."""
        d = self._dir(job_id)
        end = time.monotonic() + max(0.0, float(timeout_s))
        asked = None
        while True:
            if asked is None or time.monotonic() - asked >= 1.0:  # asked again while it runs: a stop can be missed
                self._call(f"[ -d {d} ] || exit 0\ncd {d}\n{_STOP}", what="halt")
                asked = time.monotonic()
            if self._probe(job_id)["state"] != "running":
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.1)

    def dropped(self, job_id: str) -> bool:
        self._known(job_id)
        return bool(self._probe(job_id)["dropped"])

    def pull_checkpoints(self, job_id: str, dest: str | Path) -> list[str]:
        # Any job dir on the box, not only this process's: a sweep pulls a dead runner's checkpoints before it stops
        # the command. Reading only; a job id that names no dir fails the cd.
        out = self._call(f"cd {self._dir(job_id)}/checkpoints\ntar -cf - .\n", what="pull")
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        names = []
        with tempfile.TemporaryDirectory() as tmp, tarfile.open(fileobj=io.BytesIO(out), mode="r") as tar:
            tar.extractall(tmp, filter="data")
            for name in checkpoint_names(Path(tmp)):
                part = dest / f".{name}.part"
                part.write_bytes((Path(tmp) / name).read_bytes())
                part.replace(dest / name)
                names.append(name)
        return names
