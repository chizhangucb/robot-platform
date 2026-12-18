"""C08: a stop during agent motion latches System 0 and seals the session as any session does (ADR 0007): the
``stop_latch`` event is in the file before the episode ends, nothing goes out after the latch, and the file is whole.
Run as a server runs it (off the main thread, the main thread idle in one C call) and as the CLI runs it (on the main
thread, under ``stop_signals.as_interrupt``)."""
from __future__ import annotations

import os
import select
import signal
import threading

import pytest
from _helpers.agent_motion_kit import EPISODE_S, sessions

from rplat import stop_signals
from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


def _sigterm_after_five_writes(monkeypatch, seen):
    from rplat.safety import System0

    orig = System0.command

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


def _stop_records(platform, session_id):
    from rplat.data.session import SessionReader
    from rplat.station.loop import recording_problem

    path = platform.home / "sessions" / f"{session_id}.mcap"
    evs = sorted((e for e in SessionReader(path).events() if e["topic"] == "/session/events"),
                 key=lambda e: e["sequence"])
    return [e["type"] for e in evs], recording_problem(path)


def test_a_stop_off_the_main_thread_latches_and_seals(platform, wiring, approved, monkeypatch):
    from rplat.station.loop import FILE_INDEXED

    seen = {"after_latch": 0}
    _sigterm_after_five_writes(monkeypatch, seen)
    r, w = os.pipe()
    result: dict = {}

    def work():
        try:
            result["out"] = M.run_motion(platform, wiring, approved, workspace_id=WS, allow_fakes=True,
                                         episode_s=EPISODE_S)
        except BaseException as e:  # noqa: BLE001
            result["error"] = e
        finally:
            os.write(w, b"x")

    old = signal.signal(signal.SIGTERM, lambda s, f: None)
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
    out = result.get("out")
    assert out is not None, result
    d = out.to_dict()
    assert not out.completed and d["stopped"] and "stop latch" in d["stopped"] and d["end_reason"] == "stop_latch"
    assert seen["sent"] and seen["after_latch"] == 0
    types, problem = _stop_records(platform, d["session_id"])
    assert "stop_latch" in types and types.index("stop_latch") < types.index("episode_end")
    assert problem is None and d["file_state"] == FILE_INDEXED


def test_a_stop_on_the_main_thread_latches_and_seals(platform, wiring, approved, monkeypatch):
    from rplat.station.loop import FILE_INDEXED

    seen = {"after_latch": 0}
    _sigterm_after_five_writes(monkeypatch, seen)
    old = signal.signal(signal.SIGTERM, lambda s, f: None)
    try:
        with stop_signals.as_interrupt(), stop_signals.watching():
            out = M.run_motion(platform, wiring, approved, workspace_id=WS, allow_fakes=True, episode_s=EPISODE_S)
    finally:
        signal.signal(signal.SIGTERM, old)
    d = out.to_dict()
    assert not out.completed and "stop latch" in d["stopped"] and d["end_reason"] == "stop_latch"
    assert d["steps"][0]["state"] == "stopped"
    assert seen["sent"] and seen["after_latch"] == 0
    types, problem = _stop_records(platform, d["session_id"])
    assert "stop_latch" in types and types.index("stop_latch") < types.index("episode_end")
    assert problem is None and d["file_state"] == FILE_INDEXED and len(sessions(platform)) == 1


def test_the_station_stays_latched_after_a_stop(platform, wiring, approved, monkeypatch, motion_watch):
    """The latch holds past the run: the next run of the same artifact is refused, recorded, until a person clears
    it."""
    from _helpers.agent_motion_kit import refusals

    seen = {"after_latch": 0}
    _sigterm_after_five_writes(monkeypatch, seen)
    old = signal.signal(signal.SIGTERM, lambda s, f: None)
    try:
        with stop_signals.as_interrupt(), stop_signals.watching():
            first = M.run_motion(platform, wiring, approved, workspace_id=WS, allow_fakes=True, episode_s=EPISODE_S)
    finally:
        signal.signal(signal.SIGTERM, old)
    assert not first.completed
    starts = motion_watch.starts
    with pytest.raises(M.MotionRefused, match="the stop latch is set .*a person clears it"):
        M.run_motion(platform, wiring, approved, workspace_id=WS, allow_fakes=True, episode_s=EPISODE_S)
    assert motion_watch.starts == starts and len(sessions(platform)) == 1
    assert refusals(platform, "run")
