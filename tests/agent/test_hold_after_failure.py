"""From the instant a skill fails, the arm holds exactly the last command System 0 applied (C06 round 2).

Round 1 held at ``ControlLoop.applied()`` read by the thread building the hold reply, and left the old chunk running
until that reply arrived. Under a forced stall the old chunk's rows kept landing after the failure (0.0533 rad at
60 ms), and a late row could land after the read, so the hold then stepped back to the command before it (0.0267
rad at 25 and 45 ms). Now the skill's work and the decision run under the loop's halt lock (``executor.Halt``), the
loop writes a row only under that lock, and once halted it holds its own last applied command.

Each run injects one skill failure (after 0, 1 or 3 chunks) and one forced stall (0, 25, 45, 60 or 200 ms) in one
place: ``skill`` (the failing step itself, before it raises), ``reply`` (after the decision, while the hold reply
is built: the read of the applied command, then the stall), ``executor`` (between the reply and its hand over to
the loop) or ``loop`` (inside System 0's write of a row on the control thread, while the failing call starts). A write counts
as after the failure if the skill had raised by the time the write returned. Every write after must equal the last
one before, exactly: no row of the old chunk lands and the hold never steps back.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from rplat.station.snapshot import LOCAL_WORKSPACE_ID

STALLS_MS = (0, 25, 45, 60, 200)
FAIL_AFTER = (0, 1, 3)
WHERE = ("skill", "reply", "executor", "loop")


def obs(q):
    from rplat.slots import PolicyInput

    return PolicyInput(observations={"follower/joint_states": np.asarray(q, dtype=float)})


def run_failing(platform, monkeypatch, *, sim_time: bool, fail_after: int, where: str, stall_ms: int) -> dict:
    from rplat.adapters.skills.scripted import ScriptedSkills
    from rplat.agent.cell import Cell, PlanDriver
    from rplat.safety import System0
    from rplat.station.discovery import SimWiring
    from rplat.station.executor import ChunkExecutor
    from rplat.station.loop import ControlLoop

    stall = stall_ms / 1000
    st: dict = {"requests": 0, "failed": False, "stalled": False, "writes": []}
    in_write = threading.Event()
    orig_req, orig_step, orig_cmd = ChunkExecutor.request, ScriptedSkills.step, System0.command
    orig_applied, orig_check, orig_infer = ControlLoop.applied, ChunkExecutor._check, PlanDriver.infer

    def failing() -> bool:  # the failing call has been asked for
        return st["requests"] > fail_after

    def once() -> bool:
        if st["stalled"]:
            return False
        st["stalled"] = True
        return True

    def request(self, *a, **kw):
        st["requests"] += 1
        return orig_req(self, *a, **kw)

    def step(self, inp):
        if not failing():
            return orig_step(self, inp)
        if where == "skill" and once():
            time.sleep(stall)
        st["failed"] = True
        raise RuntimeError("injected skill failure")

    def infer(self, inp):
        if where == "loop" and failing() and not sim_time:
            in_write.wait(stall + 1.0)  # the failing call starts while the control thread is inside a write
        return orig_infer(self, inp)

    def command(self, target, **kw):
        if where == "loop" and failing() and once():
            in_write.set()
            time.sleep(stall)
        out = orig_cmd(self, target, **kw)
        st["writes"].append((st["failed"], np.array(out.applied, dtype=float)))
        return out

    def applied(self):
        got = orig_applied(self)
        if where == "reply" and st["failed"] and once():
            time.sleep(stall)
        return got

    def check(self, chunk):
        orig_check(self, chunk)
        if where == "executor" and st["failed"] and once():
            time.sleep(stall)

    for cls, name, fn in (
        (ChunkExecutor, "request", request),
        (ScriptedSkills, "step", step),
        (System0, "command", command),
        (ControlLoop, "applied", applied),
        (ChunkExecutor, "_check", check),
        (PlanDriver, "infer", infer),
    ):
        monkeypatch.setattr(cls, name, fn)
    cell = Cell(
        platform,
        wiring=SimWiring(),
        workspace_id=LOCAL_WORKSPACE_ID,
        allow_fakes=True,
        episode_s=1.2,
        sim_time=sim_time,
    )
    run = cell.run([{"skill": "sweep", "args": {}}], instruction="sweep")
    before = [a for f, a in st["writes"] if not f]
    after = [a for f, a in st["writes"] if f]
    return {"run": run, "before": before, "after": after, "stalled": st["stalled"]}


def check_held(out: dict, fail_after: int) -> None:
    run, before, after = out["run"], out["before"], out["after"]
    assert run.steps[0].state == "failed" and run.steps[0].steps == fail_after, run.steps[0]
    assert before and after, "no write before or after the failure"
    last = before[-1]
    moved = max(float(np.max(np.abs(a - last))) for a in after)
    assert moved == 0.0, f"after the failure the arm was commanded {moved} rad from the last command applied before"
    back = sum(1 for a, b in zip(after, after[1:]) if not np.array_equal(a, b))
    assert back == 0, f"the hold changed {back} times after the failure"


@pytest.mark.parametrize("stall_ms", STALLS_MS)
@pytest.mark.parametrize("fail_after", FAIL_AFTER)
@pytest.mark.parametrize("where", WHERE)
def test_sim_time_a_failed_skill_holds_the_last_applied_command(platform, monkeypatch, where, fail_after, stall_ms):
    check_held(
        run_failing(platform, monkeypatch, sim_time=True, fail_after=fail_after, where=where, stall_ms=stall_ms),
        fail_after,
    )


@pytest.mark.parametrize("stall_ms", STALLS_MS)
@pytest.mark.parametrize("fail_after", FAIL_AFTER)
@pytest.mark.parametrize("where", WHERE)
def test_real_time_a_failed_skill_holds_the_last_applied_command(platform, monkeypatch, where, fail_after, stall_ms):
    """The threaded executor: the skill runs on the policy worker, the loop on its own thread."""
    check_held(
        run_failing(platform, monkeypatch, sim_time=False, fail_after=fail_after, where=where, stall_ms=stall_ms),
        fail_after,
    )


# ---- the halt itself


def test_the_driver_steps_its_skill_and_decides_under_the_halt_lock():
    """No row is written while a skill works (the loop writes rows only under the same lock), and a failure sets the
    halt before that lock is let go: there is no instant between the failure and the halt."""
    from rplat.agent.cell import PlanDriver
    from rplat.slots import create

    sk = create(
        "skills",
        "scripted",
        joints=("a", "b"),
        home=[0, 0],
        horizon=10,
        dt=0.05,
        speed=1,
        paths={"there": {"waypoints": [[0.4, 0.2]]}},
    )
    d = PlanDriver(sk, [{"skill": "there", "args": {}}], horizon=10, dt=0.05)
    seen: list = []
    orig = sk.step

    def step(inp):
        seen.append((d.halt.lock.locked(), d.halt.reason))
        if len(seen) > 1:
            raise RuntimeError("skill fault")
        return orig(inp)

    sk.step = step
    d.infer(obs([0, 0]))
    assert d.halt.reason is None and not d.halt.lock.locked()
    d.infer(obs([0, 0]))
    assert seen == [(True, None), (True, None)]
    assert d.halt.reason == "skill 'there' failed: RuntimeError: skill fault" and not d.halt.lock.locked()


def test_the_driver_halts_when_its_plan_ends_ok_or_not_ok():
    from rplat.agent.cell import PlanDriver
    from rplat.slots import create

    for max_steps, want in ((2000, "the plan finished"), (1, "skill 'there' not ok")):
        sk = create(
            "skills",
            "scripted",
            joints=("a", "b"),
            home=[0, 0],
            horizon=10,
            dt=0.05,
            speed=1,
            max_steps=max_steps,
            paths={"there": {"waypoints": [[0.4, 0.2]]}},
        )
        d = PlanDriver(sk, [{"skill": "there", "args": {}}], horizon=10, dt=0.05)
        d.infer(obs([0, 0]))
        assert d.halt.reason is None
        d.infer(obs([0.4, 0.2] if max_steps > 1 else [0, 0]))
        assert d.halt.reason == want


def test_a_halt_stops_rows_and_calls_until_the_next_episode():
    from rplat.station.executor import ChunkExecutor, Halt, Pick

    class P:
        def reset(self):
            pass

    ex = ChunkExecutor(P(), actions=None, steps_per_call=1, period_s=0.02, clock_ns=lambda: 0, threaded=False)
    assert isinstance(ex.halt, Halt) and ex.due() is True
    with ex.halt.lock:
        ex.halt.set("skill 'x' failed")
        ex.halt.set("a later reason is not kept")
    assert ex.halt.reason == "skill 'x' failed"
    assert ex.due() is False and ex.pick(0, 0, prev=np.zeros(1)) == Pick(None, None, None)
    ex.reset()
    assert ex.halt.reason is None and ex.due() is True


def test_the_loop_never_writes_a_row_picked_before_a_halt(monkeypatch):
    """The interleaving the halt lock closes: the loop picked a row, then the policy halted before the row was
    written. The loop looks at the halt again under the lock and holds; while the lock is busy past the row's
    deadline it holds too (flagged stale), never waiting longer."""
    from rplat.station.executor import Halt, Pick
    from rplat.station.loop import ControlLoop

    sent: list = []

    class Loop:
        control_source = "planner"
        _margin_ns = 0
        _send = ControlLoop._send

        def __init__(self):
            self.executor = type("Ex", (), {"halt": Halt()})()

        def _now(self):
            return time.monotonic_ns()

        def _tick(self, target, **kw):
            sent.append((None if target is None else tuple(target), kw.get("flags", ())))
            return 0

    loop = Loop()
    row = Pick(np.array([0.5]), "pc_x", 3, (), deadline_ns=time.monotonic_ns() + 2_000_000_000)
    halt = loop.executor.halt
    halt.lock.acquire()  # a skill is deciding
    t = threading.Thread(target=lambda: loop._send(row))
    t.start()
    time.sleep(0.05)
    assert sent == []  # the loop waits for the decision: nothing written meanwhile
    halt.set("skill 'x' failed")
    halt.lock.release()
    t.join(5)
    assert sent == [(None, ())]  # held at the last applied command, the row never went out

    sent.clear()
    halt.reason = None
    halt.lock.acquire()
    late = Pick(np.array([0.5]), "pc_x", 3, ("late",), deadline_ns=time.monotonic_ns() + 30_000_000)
    t0 = time.monotonic()
    loop._send(late)
    waited = time.monotonic() - t0
    halt.lock.release()
    assert sent == [(None, ("stale",))] and waited < 1.0
