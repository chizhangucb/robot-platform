"""ssh: jobs on an on-prem box reached over ssh. Free to run (the box is ours), tracked like any other job.

Each job gets a directory on the box, ``<base>/<job id>/``, holding ``checkpoints/`` (``CHECKPOINT_ENV``), ``log``,
``env.json`` (mode 600), ``sup.pid``, ``child.pid`` and, once it is over, ``exit.json``. A small supervisor
(``SUPERVISOR``, ``python3`` on the box) runs the command in its own session with the job's time cap, stops the
command's whole process group on a cancel (a ``cancel`` file) or at the cap (SIGTERM, ``GRACE_S``, SIGKILL), and
writes ``exit.json`` once, atomically, after the group is gone.

There is no moment where the command runs and nothing on the box names it: the supervisor writes ``sup.pid`` before
the command exists, then ``starting``; the command's own process writes ``child.pid`` (its process group) after its
new session and before it execs the command, and execs nothing if a ``cancel`` file is already there. A supervisor
killed between the two leaves ``starting`` with no ``child.pid``: that reads as a command starting (running) for
``STARTING_S``, never as lost, and a stop waits that long for ``child.pid`` before it signals the group.

- ``status`` reads ``exit.json``. With no ``exit.json`` and nothing running (the box rebooted, someone killed the
  supervisor before it started the command), the job is failed and ``dropped``: the box lost it, the command did
  not fail. A command still running without its supervisor is running, never dropped.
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
from collections.abc import Callable
from pathlib import Path

from rplat.adapters.compute._paid import Resource, checkpoint_names
from rplat.slots import Compute, CostEstimate, JobSpec, JobStatus, OverBudget, register

GRACE_S = 2.0
#: How long ``starting`` with no ``child.pid`` reads as a command starting: the command's own process writes
#: ``child.pid`` a few system calls after its fork.
STARTING_S = 10.0
DEFAULT_BASE = "$HOME/.rplat-jobs"
_HOST = re.compile(r"^[A-Za-z0-9_.@:\[\]-]+$")
_JOB_ID = re.compile(r"^ssh-[0-9a-f]{12}$")
Runner = Callable[[str, bytes], "tuple[int, bytes, bytes]"]

#: Runs on the box: ``python3 -c SUPERVISOR <job dir> <max seconds> -- <command...>``. Detached by the launcher.
SUPERVISOR = r"""
import json, os, signal, subprocess, sys, time
d, max_s = sys.argv[1], float(sys.argv[2])
cmd = sys.argv[4:]
try:
    os.setsid()
except OSError:
    pass
def record(name, pid):
    with open(os.path.join(d, "." + name), "w") as f:
        f.write(str(pid))
    os.replace(os.path.join(d, "." + name), os.path.join(d, name))
record("sup.pid", os.getpid())  # before the command exists: a supervisor killed now leaves nothing running
with open(os.path.join(d, "env.json")) as f:
    extra = json.load(f)
env = dict(os.environ, **extra)
env["RPLAT_CHECKPOINT_DIR"] = os.path.join(d, "checkpoints")
def named():
    # In the command's process, after its new session and before it execs: no moment exists where the command
    # runs and child.pid does not name its process group, whenever the supervisor is killed.
    record("child.pid", os.getpid())
    if os.path.exists(os.path.join(d, "cancel")):
        raise RuntimeError("cancelled before the command started")
def finish(rc, why):
    tmp = os.path.join(d, ".exit.json")
    with open(tmp, "w") as f:
        json.dump({"rc": rc, "why": why}, f)
    os.replace(tmp, os.path.join(d, "exit.json"))
record("starting", os.getpid())
try:
    with open(os.path.join(d, "log"), "ab") as out:
        child = subprocess.Popen(cmd, cwd=d, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=named)
except (OSError, subprocess.SubprocessError) as e:  # never started: a failed command, not a lost one
    with open(os.path.join(d, "log"), "ab") as out:
        out.write(("cannot start the command: %s\n" % e).encode())
    finish(127, "exited")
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
def gone():
    try:
        os.killpg(child.pid, 0)
    except ProcessLookupError:
        return child.poll() is not None
    except PermissionError:
        return False
    return False
if why != "exited" or not gone():
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except OSError:
        pass
    end = time.monotonic() + GRACE
    while not gone() and time.monotonic() < end:
        child.poll(); time.sleep(0.02)
    while not gone():
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except OSError:
            pass
        child.poll(); time.sleep(0.05)
finish(child.wait(), why)
""".replace("GRACE", repr(GRACE_S))


#: Signals the process group named in child.pid: ``_KILLPG <signal number>``, exit 0 only if the group exists.
#: python3 (the box has it for the supervisor) and not ``kill -- -pgid``: dash, the usual Linux ``sh``, does not
#: take that form.
_KILLPG = """python3 -c 'import os,sys; os.killpg(int(open("child.pid").read()), int(sys.argv[1]))'"""
#: Exit 0 while ``starting`` is younger than ``STARTING_S`` by the box's own clock.
_YOUNG = ("""python3 -c 'import os,sys,time; sys.exit(time.time() - os.path.getmtime("starting") >= """
          f"""{STARTING_S!r})'""")
#: Shell lines, run in a job dir: ``alive`` is 1 while the supervisor runs, 2 while only the command's own process
#: group does (a supervisor killed from outside leaves its command running), 3 while a command may be starting
#: (``starting`` young, no ``child.pid`` yet, no ``exit.json``), else 0.
_ALIVE = ('alive=0\nif [ -f sup.pid ] && kill -0 "$(cat sup.pid)" 2>/dev/null; then alive=1\n'
          f'elif [ -f child.pid ] && {_KILLPG} 0 2>/dev/null; then alive=2\n'
          f'elif [ -f starting ] && [ ! -f child.pid ] && [ ! -f exit.json ] && {_YOUNG} 2>/dev/null; then alive=3\n'
          'fi\n')
#: Shell lines, run in a job dir: ask the supervisor to stop; a command whose supervisor is gone is stopped here
#: (TERM to its process group, then KILL after the grace period). A command still starting either sees ``cancel``
#: and never execs, or wrote ``child.pid`` first: the stop waits for that, then stops its group.
_STOP = (': > cancel\n' + _ALIVE +
         'if [ $alive = 3 ]; then i=0\n'
         f'while [ ! -f child.pid ] && {_YOUNG} 2>/dev/null && [ $i -lt STARTING_TICKS ]; do sleep 0.1; '
         'i=$((i+1)); done\n' + _ALIVE + 'fi\n'
         f'if [ $alive = 2 ]; then {_KILLPG} 15 2>/dev/null; i=0\n'
         f'while {_KILLPG} 0 2>/dev/null && [ $i -lt GRACE_TICKS ]; do sleep 0.1; i=$((i+1)); done\n'
         f'{_KILLPG} 9 2>/dev/null || true; fi\n').replace("GRACE_TICKS", str(int(GRACE_S * 10))).replace(
    "STARTING_TICKS", str(int(STARTING_S * 10)))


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

    def _dir(self, job_id: str) -> str:
        if not _JOB_ID.fullmatch(job_id):
            raise KeyError(f"no job {job_id!r}")
        return f'"{self.base}"/{job_id}' if self.base == DEFAULT_BASE else f"{shlex.quote(self.base)}/{job_id}"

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
            if resume_from is not None:
                for name in checkpoint_names(Path(resume_from)):
                    add(f"checkpoints/{name}", (Path(resume_from) / name).read_bytes())
        rest = (shlex.quote(a) for a in (repr(float(ms)), "--", *job.command))
        argv = " ".join(["python3", "sup.py", '"$PWD"', *rest])
        script = (f"umask 077\nmkdir -p {d}/checkpoints\ncd {d}\ntar -xf -\n"
                  f"nohup {argv} >/dev/null 2>&1 </dev/null &\n"
                  "i=0\nwhile [ ! -f sup.pid ] && [ ! -f exit.json ] && [ $i -lt 200 ]; do sleep 0.05; i=$((i+1)); "
                  "done\n[ -f sup.pid ] || [ -f exit.json ]\n")
        self._call(script, buf.getvalue(), "submit")
        with self._lock:
            self._jobs[jid] = job
        return jid

    def _known(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"no job {job_id!r}")

    def _probe(self, job_id: str) -> dict:
        """exit.json if written, else whether the supervisor, or failing that the command, still runs. Liveness is
        checked first and exit.json after: the supervisor writes exit.json before it exits, so a supervisor found
        gone has either written it (read next) or lost the job. A command still running without its supervisor is
        running (it still uses the box), never dropped: a resume beside it would run two copies."""
        d = self._dir(job_id)
        out = self._call(f"cd {d}\n{_ALIVE}if [ -f exit.json ]; then echo EXIT; cat exit.json; "
                         "elif [ $alive = 1 ]; then echo RUNNING; elif [ $alive = 2 ]; then echo ORPHAN; "
                         "elif [ $alive = 3 ]; then echo STARTING; "
                         "else echo GONE; fi\n", what="status").decode(errors="replace")
        head, _, rest = out.partition("\n")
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
        if head == "RUNNING":
            return {"state": "running", "detail": f"running on {self.host}", "dropped": False}
        if head == "ORPHAN":
            return {"state": "running", "detail": f"its supervisor on {self.host} is gone but the command still "
                                                  "runs; cancel or terminate stops it", "dropped": False}
        if head == "STARTING":
            return {"state": "running", "detail": f"its supervisor on {self.host} is gone while the command may be "
                                                  "starting; cancel or terminate stops it", "dropped": False}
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
        base = f'"{self.base}"' if self.base == DEFAULT_BASE else shlex.quote(self.base)
        out = self._call(f"[ -d {base} ] || exit 0\ncd {base}\nfor j in ssh-*; do [ -d \"$j\" ] || continue; "
                         f"(cd \"$j\" && {_ALIVE.replace(chr(10), '; ')}"
                         "if [ $alive != 0 ]; then echo \"$j running\"; else echo \"$j stopped\"; fi); done\n",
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

    def dropped(self, job_id: str) -> bool:
        self._known(job_id)
        return bool(self._probe(job_id)["dropped"])

    def pull_checkpoints(self, job_id: str, dest: str | Path) -> list[str]:
        self._known(job_id)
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
