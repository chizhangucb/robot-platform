"""C08 round 1: the last checks of a run sit after System 0 arms, and keep running while the motion runs.

The final check (the reviews of exactly these bytes, the binding and the station's enrolment) runs once System 0 has
armed and before its first command: a rejection, a calibration change or a new enrolment that lands after every
earlier check (here: inside ``System0.start``) is seen there, and no command goes out. While the motion runs, the
same checks run at its first policy call and every ``RECHECK_S`` of station time; one that fails stops it through the
station's stop latch (latched, sealed, ADR 0007), recorded with its reason. The run record names the approvals the
final check accepted."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from _helpers.agent_motion_kit import NO_AGENT, recalibrate, reenrol, refusals, sessions

from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS


@pytest.fixture
def s0_watch(monkeypatch):
    """Counts the commands System 0 let out (``commands``; ``after`` those since ``mark()``), runs ``on_start``
    inside ``System0.start`` (after every check before it) and ``on_command[n]`` before the ``n``-th call to
    ``System0.command``."""
    from rplat.safety import System0

    w = SimpleNamespace(calls=0, commands=0, after=None, on_start=None, on_command={})
    start, command = System0.start, System0.command

    def watched_start(self, *a, **k):
        out = start(self, *a, **k)
        if w.on_start is not None:
            w.on_start()
        return out

    def watched_command(self, *a, **k):
        w.calls += 1
        if w.calls in w.on_command:
            w.on_command.pop(w.calls)()
        out = command(self, *a, **k)  # a latched System 0 raises here: that command never went out
        w.commands += 1
        if w.after is not None:
            w.after += 1
        return out

    def mark():
        w.after = 0

    w.mark = mark
    monkeypatch.setattr(System0, "start", watched_start)
    monkeypatch.setattr(System0, "command", watched_command)
    return w


def _latched(platform):
    from rplat.safety import station_latch
    from rplat.station import snapshot as snap

    return station_latch(snap.ensure_station(platform.meta, "sim6", WS).id)


def _file_events(platform, session_id):
    from rplat.data.session import SessionReader
    from rplat.station.loop import recording_problem

    path = platform.home / "sessions" / f"{session_id}.mcap"
    evs = sorted((e for e in SessionReader(path).events() if e["topic"] == "/session/events"),
                 key=lambda e: e["sequence"])
    return [e["type"] for e in evs], recording_problem(path)


# ---------------------------------------------------------------- the final check, once System 0 armed


def test_a_rejection_that_lands_as_system0_arms_refuses_before_its_first_command(platform, approved, owner, run,
                                                                                 s0_watch):
    def reject():
        M.review(platform, approved, member_id=owner, workspace_id=WS, approve=False, env=NO_AGENT)
        s0_watch.mark()

    s0_watch.on_start = reject
    with pytest.raises(M.MotionRefused, match=r"was rejected by .*checked once System 0 armed, before its first "
                                              r"command; the station's stop latch is set"):
        run(approved)
    assert s0_watch.commands == 0 and s0_watch.after == 0  # nothing was commanded
    ev = refusals(platform, "run")[-1]
    assert ev.data["check"] == "armed" and ev.data["file_state"] == "sealed and indexed" and "rejected" in \
        ev.data["reason"]
    assert _latched(platform).is_set and "rejected" in _latched(platform).reason


@pytest.mark.parametrize("change, why", [
    (lambda p, w: recalibrate(p, w, offset=0.02, enrol=False), "device's calibration of follower is not the bound"),
    (lambda p, w: recalibrate(p, w, offset=0.02), "calibration changed since the motion was bound"),
    (lambda p, w: reenrol(p, w), "sim6 was enrolled again since the run's checks"),
])
def test_a_calibration_or_enrolment_change_as_system0_arms_refuses_before_its_first_command(
        platform, wiring, approved, run, s0_watch, change, why):
    s0_watch.on_start = lambda: change(platform, wiring)
    with pytest.raises(M.MotionRefused, match=why):
        run(approved)
    assert s0_watch.commands == 0
    assert refusals(platform, "run")[-1].data["check"] == "armed"


def test_a_check_that_cannot_run_once_armed_refuses_by_name(platform, approved, run, s0_watch, monkeypatch):
    real = M.approved_reviews
    armed = {}

    def flaky(*a, **k):
        if armed:
            raise OSError("meta store unreachable")
        return real(*a, **k)

    s0_watch.on_start = lambda: armed.setdefault("yes", True)
    monkeypatch.setattr(M, "approved_reviews", flaky)
    with pytest.raises(M.MotionRefused, match="the check could not run: OSError: meta store unreachable"):
        run(approved)
    assert s0_watch.commands == 0


def test_the_run_record_names_the_approvals_the_final_check_accepted(platform, wiring, submit, owner, run,
                                                                     monkeypatch):
    """The approver at ``ready`` loses the right before the session; another person approves: the record names the
    one the final check accepted, never the stale one."""
    from rplat.agent import cell
    from rplat.schema import Event, Member, Role

    def person(name):
        m = platform.meta.put(Member(workspace_id=WS, kind="person", display_name=name, login_subject=f"fake:{name}"))
        platform.meta.put(Role(workspace_id=WS, member_id=m.id, name="engineer", granted_by=owner))
        return m.id

    old, new = person("old"), person("new")
    sha = submit()
    M.review(platform, sha, member_id=old, workspace_id=WS, approve=True, env=NO_AGENT)
    real = cell.run_plan_session

    def switched(*a, **k):
        platform.meta.update(Member, old, login_subject=None)
        M.review(platform, sha, member_id=new, workspace_id=WS, approve=True, env=NO_AGENT)
        return real(*a, **k)

    monkeypatch.setattr(cell, "run_plan_session", switched)
    out = run(sha)
    assert out.completed and out.approved == [new]
    saved = [e for e in platform.meta.find(Event, type=M.EV_RUN)][0].data
    assert list(saved["approved_by"]) == [new] == M.show(platform, sha, workspace_id=WS)["reviews"]["approved"]
    assert saved["stopped_by_check"] is None and saved["clamped_rows"] == 0


# ---------------------------------------------------------------- while the motion runs


def _stopped_by(platform, out, stage, why):
    from rplat.schema import Event
    from rplat.station.loop import FILE_INDEXED

    d = out.to_dict()
    assert not out.completed and d["end_reason"] == "stop_latch" and "stop latch" in d["stopped"]
    assert d["stopped_by_check"]["stage"] in (stage if isinstance(stage, tuple) else (stage,))
    assert why in d["stopped_by_check"]["reason"]
    types, problem = _file_events(platform, d["session_id"])
    assert "stop_latch" in types and types.index("stop_latch") < types.index("episode_end")
    assert problem is None and d["file_state"] == FILE_INDEXED and len(sessions(platform)) == 1
    rec = [e for e in platform.meta.find(Event, type=M.EV_RUN)][-1].data
    assert dict(rec["stopped_by_check"]) == d["stopped_by_check"] and rec["session_id"] == d["session_id"]
    assert _latched(platform).is_set and why in _latched(platform).reason


@pytest.mark.parametrize("at", [5, 20, 40])
def test_a_calibration_change_while_the_motion_runs_stops_it_within_the_bound(platform, wiring, approved, run,
                                                                              s0_watch, at):
    """Codex's ``fifth_command`` window and later ones: the device drifts before command ``at``. The motion stops
    at its next check: at most ``every`` ticks (``RECHECK_S``) of commands after the change, none after the latch."""
    def drift():
        recalibrate(platform, wiring, offset=0.02, enrol=False)
        s0_watch.mark()

    s0_watch.on_command[at] = drift
    out = run(approved)
    _stopped_by(platform, out, ("first_call", "running"), "device's calibration of follower")
    every = max(1, int(M.RECHECK_S * 30.0))
    assert every == 7 and 0 <= s0_watch.after <= every


def test_a_rejection_while_the_motion_runs_stops_it_within_the_bound(platform, approved, owner, run, s0_watch):
    def reject():
        M.review(platform, approved, member_id=owner, workspace_id=WS, approve=False, env=NO_AGENT)
        s0_watch.mark()

    s0_watch.on_command[20] = reject
    out = run(approved)
    _stopped_by(platform, out, "running", "was rejected by")
    assert 0 <= s0_watch.after <= 7


def test_a_rejection_during_the_home_move_stops_it_before_the_motions_first_row(platform, approved, owner, run,
                                                                                 s0_watch, monkeypatch):
    """Landing after the final check and before the first policy call (the auto-home and settle ticks): the check at
    the motion's first call sees it, so no row of the motion goes out."""
    seen = {}
    real = M.RunChecks.step

    def step(self):
        if self.armed_ok and not self._stepped:  # the first call once armed (the warm-up call is before)
            seen["commands_at_first_call"] = s0_watch.commands
        return real(self)

    monkeypatch.setattr(M.RunChecks, "step", step)
    s0_watch.on_command[1] = lambda: M.review(platform, approved, member_id=owner, workspace_id=WS, approve=False,
                                              env=NO_AGENT)
    out = run(approved)
    _stopped_by(platform, out, "first_call", "was rejected by")
    assert s0_watch.commands == seen["commands_at_first_call"]  # nothing after the first call's check


def test_the_checks_run_once_armed_at_the_first_call_and_every_recheck_interval(platform, approved, run,
                                                                                 monkeypatch):
    """The final check once armed, one at the motion's first call, then one every 7 ticks of the open episode
    (``RECHECK_S`` at 30 Hz: 0.233 s), counted on the loop's own ticks."""
    stages = []
    real = M.RunChecks._stop_unless_ok

    def seen(self, stage):
        stages.append((stage, self._ticks))
        return real(self, stage)

    monkeypatch.setattr(M.RunChecks, "_stop_unless_ok", seen)
    out = run(approved)
    assert out.completed and out.to_dict()["stopped_by_check"] is None
    assert stages[0] == ("armed", 0) and stages[1][0] == "first_call"
    running = [t for s, t in stages if s == "running"]
    assert running and running == [7 * (i + 1) for i in range(len(running))]


# ---------------------------------------------------------------- the station config's robot


def test_a_robot_the_station_is_not_enrolled_with_is_refused_before_anything_starts(platform, wiring, approved, run,
                                                                                    motion_watch):
    """``so101_fakebus`` passes as a fake, but it is not sim6's arm: refused, recorded, no traceback."""
    from dataclasses import replace

    with pytest.raises(M.MotionRefused, match="robot 'so101_fakebus' is not the arm station sim6 is enrolled with "
                                              r"\('sim6'"):
        run(approved, w=replace(wiring, robot="so101_fakebus"))
    assert motion_watch.starts == 0 and sessions(platform) == []
    assert "so101_fakebus" in refusals(platform, "run")[-1].data["reason"]
