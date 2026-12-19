"""C08 round 1: the dry run fails closed and holds a motion to System 0's own arithmetic.

- Tripwires that are not in place fail it: Python drops a new audit hook without a word when a hook already there
  refuses it, so every dry run proves its hook with a private probe and fails, running nothing, if it is not seen.
- A tripwire check that raises is a trip (``watcher``), never a pass.
- Rows are checked with ``System0.command``'s own steps on the loop's tick, exactly: a motion at the station's
  max speed fails (the round 1 live finding passed one that the real run clamped), the first offending row named;
  one near the limit passes with a warning that submit and review show.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from rplat.agent import dryrun as D
from rplat.agent import motion as M
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

from test_motion_dry_run import Driver, _arm  # noqa: E402  (the stand-in driver and arm of the dry run's tests)


def test_a_dry_run_whose_audit_hook_was_refused_fails_and_runs_nothing(tmp_path):
    """In a fresh process whose audit hooks refuse new ones (an audit hook cannot be removed, so never in this one):
    the driver would write outside the dry run; the dry run fails by name and the driver is never built."""
    target = tmp_path / "outside.txt"
    script = textwrap.dedent(f"""
        import sys
        sys.path[:0] = {[os.path.dirname(__file__)]!r}

        def refuse(event, args):
            if event == "sys.addaudithook":
                raise RuntimeError("audit hooks are locked here")

        sys.addaudithook(refuse)
        from test_motion_dry_run import Driver, _arm
        from rplat.agent import dryrun as D

        built = []

        def make():
            built.append(1)
            return Driver(lambda: open({str(target)!r}, "w").write("x"))

        for _ in range(2):  # every dry run proves its own hook, not only the first
            r = D.dry_run(make, _arm())
            print(r.ok, r.reason)
        print("built", len(built))
    """)
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert out.returncode == 0, out.stderr
    lines = out.stdout.strip().splitlines()
    assert (
        lines[:2]
        == [
            "False the tripwires are not in place: the dry run's audit hook did not see its own probe "
            "(a hook already in this process may refuse new ones); nothing ran"
        ]
        * 2
    )
    assert lines[2] == "built 0" and not target.exists()


def test_the_probe_passes_where_the_hook_is_in_place():
    r = D.dry_run(Driver, _arm())
    assert r.ok and r.trips == ()


def test_an_error_inside_the_watcher_is_a_trip(tmp_path, monkeypatch):
    real = D._classify

    def broken(event, args, root):
        if event == "open":
            raise ValueError("injected watcher failure")
        return real(event, args, root)

    monkeypatch.setattr(D, "_classify", broken)

    def act():
        try:
            open(tmp_path / "blocked.txt", "w")
        except Exception:  # noqa: BLE001  (the motion swallows whatever the open raised)
            pass

    r = D.dry_run(lambda: Driver(act), _arm())
    assert not r.ok and r.trips[0][0] == "watcher"
    assert r.trips[0][1] == "the tripwire check of 'open' failed: ValueError: injected watcher failure"
    assert r.reason.startswith("tripped: watcher: the tripwire check of 'open' failed")
    assert not (tmp_path / "blocked.txt").exists()


# ---------------------------------------------------------------- System 0's arithmetic


def test_the_row_check_is_system_0s_own_arithmetic():
    """The same rows through a real ``System0`` over the fake arm on a hand clock, one tick apart, and through the
    dry run's mirror: the same applied rows and the same clamps, to the bit. Rows at, just over and just under each
    limit, joint limits included."""
    from _helpers.system0_rig import Clock, limits_for

    from rplat import slots
    from rplat.safety import System0

    clock = Clock()
    robot = slots.create("robot", "fake", clock=clock.seconds)
    robot.connect()
    lim = limits_for(robot, max_step=(0.05, 0.05, 0.05, 0.2, 0.2, 0.2), max_speed=(3.0, 3.0, 3.0, 3.0, 2.0, 1.0))
    tick = round(1e9 / 30)
    s0 = System0(robot, lim, clock_ns=clock)
    s0.start()
    try:
        arm = D.VirtualArm(
            names=lim.joint_order,
            lo=tuple(map(float, lim.lo)),
            hi=tuple(map(float, lim.hi)),
            max_step=tuple(map(float, lim.max_step)),
            max_speed=tuple(map(float, lim.max_speed)),
            start=tuple(float(x) for x in robot.observe().joints),
            dt=1 / 30,
            steps_per_call=5,
            max_rows=100,
            tick_ns=tick,
        )
        rng = np.random.default_rng(7)
        prev = np.asarray(arm.start)
        budget = np.minimum(np.asarray(arm.max_step), np.asarray(arm.max_speed) * tick * 1e-9)
        moves = [
            budget,
            budget * (1 + 1e-12),
            budget * (1 - 1e-12),
            np.asarray(arm.max_step),
            *(budget * rng.uniform(-1.3, 1.3, size=len(budget)) for _ in range(40)),
        ]
        seen = set()
        for mv in moves:
            row = prev + mv
            clock.ns += tick
            want, words = D.system0_applies(arm, row, prev)
            got = s0.command(row)
            assert np.array_equal(got.applied, want) and tuple(got.clamped) == words
            seen.update(words)
            assert (D._check_row(arm, tuple(row), tuple(prev), 0) is None) == (not words)
            prev = np.asarray(got.applied)
        far = np.asarray(arm.hi) + 0.5  # past every joint limit
        clock.ns += tick
        want, words = D.system0_applies(arm, far, prev)
        got = s0.command(far)
        assert np.array_equal(got.applied, want) and tuple(got.clamped) == words and "joint" in words
        assert seen >= {"step", "speed"}
    finally:
        s0.stop()


def _source(start, speed, out=0.6):
    from _helpers.agent_motion_kit import source

    return source(start, waypoints=[[start[0] + out, *start[1:]], list(start)], speed=speed)


def test_a_motion_at_the_stations_max_speed_fails_the_dry_run_with_its_first_row_named(platform, submit, enrolled):
    """The round 1 live finding: speed 3.0 on sim6 (max_speed 3.0, max_step 0.1 at 30 Hz) passed the old check and
    the real run clamped it. System 0 counts a tick of 33333333 ns, so 0.1 rad in one tick is over its speed."""
    prof = enrolled.snap.safety_profile
    vmax = prof["max_speed"][prof["joint_order"].index("follower/shoulder_pan")]
    with pytest.raises(
        M.MotionRefused,
        match=r"the dry run failed: row 0 \(call 1\): follower/shoulder_pan moves "
        r"0\.1\d* in one tick of 33333333 ns, more than the station's "
        r"max_speed 3 allows \(0\.09999999\d*\): System 0 would clamp it "
        r"\(speed\)",
    ):
        submit(_source(enrolled.start, vmax))
    assert not platform.blob.list(M.BLOB_PREFIX)


def test_a_motion_near_the_limit_passes_with_a_warning_in_submit_and_review(
    platform, wiring, agent_key, enrolled, owner
):
    from _helpers.agent_motion_kit import EPISODE_S, NO_AGENT

    r = M.submit(
        platform,
        wiring,
        _source(enrolled.start, 2.7),
        key=agent_key,
        workspace_id=WS,
        allow_fakes=True,
        episode_s=EPISODE_S,
    )
    assert r["dry_run"]["ok"] and r["dry_run"]["near_limit"] and 0.89 < r["dry_run"]["peak_limit_use"] < 0.91
    assert D.warning(r["dry_run"]).startswith("warning: its fastest row uses 90% of what System 0 lets through")
    text = M.render_artifact(M.show(platform, r["sha256"], workspace_id=WS))
    assert "warning: its fastest row uses 90%" in text
    slow = M.submit(
        platform,
        wiring,
        _source(enrolled.start, 0.5),
        key=agent_key,
        workspace_id=WS,
        allow_fakes=True,
        episode_s=EPISODE_S,
    )
    assert not slow["dry_run"]["near_limit"] and D.warning(slow["dry_run"]) is None
    assert "warning" not in M.render_artifact(M.show(platform, slow["sha256"], workspace_id=WS))
    M.review(platform, r["sha256"], member_id=owner, workspace_id=WS, approve=True, env=NO_AGENT)


def test_a_run_reports_the_rows_system_0_clamped(platform, wiring, agent_key, enrolled, owner, run):
    """Near the limit, a lagging sim arm makes the follower re-plan a row System 0 clamps: the run says how many."""
    from _helpers.agent_motion_kit import EPISODE_S, NO_AGENT, source

    st = enrolled.start
    zig = source(
        st, waypoints=[[st[0] + 0.3, *st[1:]], [st[0] - 0.3, *st[1:]], [st[0] + 0.3, *st[1:]], list(st)], speed=2.4
    )
    sha = M.submit(platform, wiring, zig, key=agent_key, workspace_id=WS, allow_fakes=True, episode_s=EPISODE_S)[
        "sha256"
    ]
    M.review(platform, sha, member_id=owner, workspace_id=WS, approve=True, env=NO_AGENT)
    out = run(sha)
    d = out.to_dict()
    assert d["clamped_rows"] == out.run.episode.flags.get("clamped", 0) and d["clamped_rows"] >= 1
