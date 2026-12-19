"""A stop signal during an agent's run, which runs off the main thread (a server's worker thread).

C06 round 1 blocker: the stop thread latched System 0 at once, but the ``stop_latch`` event (a follow-up) waited for
the main thread, which a server keeps idle in its event loop. The run ended and the file was sealed as whole first,
and the event never reached it. These tests keep the main thread inside one C call (``select``) for the whole run,
so no follow-up of the main thread can help.
"""
from __future__ import annotations

import os
import select
import signal
import threading

import pytest

from rplat import stop_signals


def _run_stopped_off_main(server, issue, monkeypatch, *, tool="run_skill_v1", args=None):
    """Run ``tool`` on a worker thread under the main thread's stop scope; a SIGTERM comes after five arm writes.
    The main thread waits in ``select`` until the run is over. Returns the call's answer (or what it raised) and how
    many writes System 0 let through after the latch."""
    from rplat.safety import System0

    orig = System0.command
    seen: dict = {"after_latch": 0}

    def command(self, target, **kw):
        if self.armed and self.arm_writes >= 5 and "sent" not in seen:
            seen["sent"] = True
            os.kill(os.getpid(), signal.SIGTERM)
            for _ in range(2000):  # the stop thread latches within microseconds; never past 2 s
                if self.latched:
                    break
                threading.Event().wait(0.001)
        out = orig(self, target, **kw)
        if self.latched:
            seen["after_latch"] += 1
        return out

    monkeypatch.setattr(System0, "command", command)
    key = issue("R2")
    r, w = os.pipe()
    result: dict = {}

    def work():
        try:
            result["answer"] = server.call(key, tool, args or {"skill": "sweep"})
        except BaseException as e:  # noqa: BLE001
            result["error"] = e
        finally:
            os.write(w, b"x")

    old = signal.signal(signal.SIGTERM, lambda s, f: None)  # the signal's own effect: nothing (the server's)
    try:
        with stop_signals.watching():
            th = threading.Thread(target=work)
            th.start()
            select.select([r], [], [], 120)  # the main thread runs no Python until the run is over
            th.join(120)
    finally:
        signal.signal(signal.SIGTERM, old)
        os.close(r)
        os.close(w)
    return result, seen


def test_a_stopped_agent_run_records_its_stop_before_the_file_is_sealed(server, issue, platform, monkeypatch):
    from rplat.data.session import SessionReader
    from rplat.station.loop import FILE_INDEXED, recording_problem

    result, seen = _run_stopped_off_main(server, issue, monkeypatch)
    ans = result.get("answer")
    assert ans is not None, result
    assert ans["stopped"] and "stop latch" in ans["stopped"] and not ans["completed"]
    assert seen["after_latch"] == 0  # nothing went out after the latch
    path = platform.home / "sessions" / f"{ans['session_id']}.mcap"
    evs = sorted((e for e in SessionReader(path).events() if e["topic"] == "/session/events"),
                 key=lambda e: e["sequence"])  # written order (a sim time run stamps the latch on another clock)
    types = [e["type"] for e in evs]
    assert "stop_latch" in types, types
    assert types.index("stop_latch") < types.index("episode_end")  # recorded before the episode ended
    assert recording_problem(path) is None and ans["file_state"] == FILE_INDEXED


def test_a_stop_event_that_never_lands_keeps_the_file_from_being_whole(server, issue, platform, monkeypatch):
    """The backstop: if the stop event is lost all the same, the file never says it is whole."""
    from rplat.data.session import SessionReader
    from rplat.safety.latch import StopLatch
    from rplat.station.loop import FILE_FAILED, recording_problem

    monkeypatch.setattr(StopLatch, "_tell_now", lambda self: None)
    import rplat.safety.latch as latch_mod

    monkeypatch.setattr(latch_mod._Tell, "__call__", lambda self: None)  # no thread ever tells the listeners
    result, _ = _run_stopped_off_main(server, issue, monkeypatch)
    ans = result.get("answer")
    assert ans is not None, result
    path = platform.home / "sessions" / f"{ans['session_id']}.mcap"
    assert ans["file_state"] == FILE_FAILED and recording_problem(path) is not None
    failed = [e["data"] for e in SessionReader(path).events() if e["type"] == "record_failed"]
    assert failed and failed[0]["part"] == "stop_event" and "stop_latch event is not in the file" in failed[0]["error"]


def test_a_stopped_run_names_its_episode(server, issue, monkeypatch):
    """Round 1 item 6: a run the stop ended returned episode_id null while the session held the episode."""
    from rplat.schema import Episode

    result, _ = _run_stopped_off_main(server, issue, monkeypatch)
    ans = result["answer"]
    assert ans["episode_id"] is not None
    ep = server.meta.get(Episode, ans["episode_id"])
    assert ep.session_id == ans["session_id"] and ans["end_reason"] == "stop_latch"
    assert ans["steps"][0]["state"] == "stopped" and "stop latch" in ans["steps"][0]["error"]  # not "running"


@pytest.fixture(autouse=True)
def _no_leftover_stop_state():
    yield
    stop_signals.errors.clear()
