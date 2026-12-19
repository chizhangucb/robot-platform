"""CHI-1178: a round or a regression check never resets another station's safety state.

On main, ``collect_step``, ``compare_step``, ``beside_step`` and ``run_suite`` called the tests-only
``reset_stations()``: every station in the process was forgotten, so a station a person had stopped got a fresh,
clear latch (its stop button now wired to nothing) and its spent start tokens could start motion again. Here station
A is stopped by a person and its start token spent; a round step or a regression check then runs on station B in the
same process, and A must still be stopped (the same latch, set), refuse a start until a person clears it, and keep
its token spent. A run on a station whose own latch is set is refused by name and clears nothing."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from _helpers.system0_rig import limits_for
from rplat import slots
from rplat.adapters.meta.fake import FakeMetaStore
from rplat.safety import SPENT, GateRefused, System0, station_latch, token_problems
from rplat.schema import Checkpoint, Station, StartToken, Task, Trial, TrialPlan, new_id
from rplat.schema.examples import example_execution_settings
from rplat.slots import Identity

PERSON = Identity(subject="person-at-a", kind="person")


class Ran(Exception):
    """The stub at the runner was reached: the step got as far as running."""


def stopped_station():
    """Station A as a person left it: a start given with a token (spent), then the stop pressed. Returns its id, the
    latch its stop button holds and the token."""
    a, ws = new_id("sta"), new_id("ws")
    button = station_latch(a)
    now = time.time_ns()
    tok = StartToken(
        workspace_id=ws,
        station_id=a,
        member_id=new_id("mem"),
        method="station_button",
        issued_at_ns=now,
        expires_at_ns=now + 60_000_000_000,
    )
    assert SPENT.consume(tok.id, tok.expires_at_ns, now)
    button.set("a person pressed stop at station A", "button")
    return SimpleNamespace(id=a, ws=ws, button=button, token=tok)


def system0_on(station_id: str, ws: str) -> System0:
    robot = slots.create("robot", "fake")
    robot.connect()
    return System0(robot, limits_for(robot), station_id=station_id, workspace_id=ws)


def assert_still_stopped(a) -> None:
    """A's stop survived: the registry still hands out the button's own latch, still set; a new System 0 at A refuses
    to start; the spent token is still spent. Once a person clears the latch, A starts."""
    assert station_latch(a.id) is a.button, "station A's latch was replaced: its stop button is wired to nothing"
    assert a.button.is_set and a.button.reason == "a person pressed stop at station A"
    assert "start token was already used" in token_problems(
        a.token, station_id=a.id, now_ns=time.time_ns(), ledger=SPENT
    )
    assert not SPENT.consume(a.token.id, a.token.expires_at_ns, time.time_ns()), "a spent start token was spent again"
    s0 = system0_on(a.id, a.ws)
    try:
        with pytest.raises(GateRefused, match="stop latch is set"):
            s0.start()
        a.button.clear(PERSON)
        s0.start()  # a person cleared it: A starts again
    finally:
        s0.stop()


def world(monkeypatch):
    """Station B (sim6) with a task, two checkpoints and a snapshot, in a fake meta store."""
    meta = FakeMetaStore()
    ws = new_id("ws")
    task = meta.put(
        Task(
            workspace_id=ws,
            key="ball_into_tray",
            name="ball into tray",
            instruction="put the ball in the tray",
            success_criteria="ball rests in the tray",
        )
    )
    cks = [
        meta.put(
            Checkpoint(
                workspace_id=ws, task_id=task.id, policy_adapter="bc_mlp", execution=example_execution_settings()
            )
        )
        for _ in range(2)
    ]
    st = meta.put(Station(workspace_id=ws, name="sim6"))
    monkeypatch.setattr("rplat.station.snapshot.current_snapshot", lambda m, s: SimpleNamespace(id=new_id("snap")))
    monkeypatch.setattr("rplat.improve.round._start_pose", lambda shot, role: [0.0] * 6)
    monkeypatch.setattr("rplat.eval.regression._start_pose", lambda shot, role: [0.0] * 6)
    wiring = SimpleNamespace(station="sim6", role="follower")
    return SimpleNamespace(platform=SimpleNamespace(meta=meta), meta=meta, ws=ws, st=st, cks=cks, wiring=wiring)


def passing_runner(platform, plan, **kw):
    return [
        platform.meta.put(
            Trial(
                workspace_id=plan.workspace_id,
                plan_id=plan.id,
                index=s.index,
                checkpoint_id=s.checkpoint_id,
                station_id=s.station_id,
                initial_condition=s.initial_condition,
                success=True,
            )
        )
        for s in plan.trials
    ]


def regression(w):
    from rplat.eval import regression as rg

    return rg.run_suite(
        w.platform,
        rg.RegressionSuite(cases=4, min_success=0.2),
        station=w.st,
        checkpoint_id=w.cks[0].id,
        wiring=w.wiring,
        workspace_id=w.ws,
        allow_fakes=True,
    )


def compare(w):
    from rplat.improve.round import compare_step

    return compare_step(
        w.platform,
        w.wiring,
        station=w.st,
        baseline_id=w.cks[0].id,
        candidate_id=w.cks[1].id,
        pairs=2,
        seed=9000,
        episode_s=1.0,
        min_effect=0.1,
        workspace_id=w.ws,
        allow_fakes=True,
    )


def beside(w):
    from rplat.improve.round import beside_step

    return beside_step(
        w.platform,
        w.wiring,
        station=w.st,
        candidate_id=w.cks[1].id,
        simpler_id=w.cks[0].id,
        pairs=2,
        seed=9000,
        episode_s=1.0,
        min_effect=0.1,
        workspace_id=w.ws,
        allow_fakes=True,
        round_id=new_id("rnd"),
    )


def collect(w):
    from rplat.improve.round import collect_step

    return collect_step(
        w.platform,
        w.wiring,
        teleop="sim_leader",
        episodes=1,
        workspace_id=w.ws,
        seed=0,
        episode_s=1.0,
        allow_fakes=True,
    )


def stub_runners(monkeypatch, fn):
    monkeypatch.setattr("rplat.improve.promote.run_plan", fn)
    monkeypatch.setattr("rplat.station.loop.run_sim_session", fn)
    monkeypatch.setattr("rplat.station.collect.collect_sim_session", fn)


# ---------------------------------------------------------------- another station's stop survives


def test_a_regression_check_on_b_keeps_station_a_stopped_and_its_token_spent(monkeypatch):
    a = stopped_station()
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.improve.promote.run_plan", passing_runner)
    assert regression(w).verdict.verdict == "pass"
    assert_still_stopped(a)


@pytest.mark.parametrize("step", [compare, beside])
def test_a_round_step_on_b_keeps_station_a_stopped_and_its_token_spent(monkeypatch, step):
    a = stopped_station()
    w = world(monkeypatch)
    seen = []

    def runner(*args, **kw):  # what the registry holds for A as B's trials start
        seen.append((station_latch(a.id) is a.button, a.button.is_set, SPENT.is_used(a.token.id)))
        raise Ran

    stub_runners(monkeypatch, runner)
    with pytest.raises(Ran):
        step(w)
    assert seen == [(True, True, True)]
    assert_still_stopped(a)


def test_a_real_round_collect_on_sim6_keeps_station_a_stopped_and_its_token_spent(tmp_path):
    """The round's first step for real: a hands-free sim collect on sim6 in its own home, in this process."""
    from rplat.cli.demo import _setup, demo_wiring
    from rplat.improve.round import collect_step

    a = stopped_station()
    platform, _member, ws = _setup(tmp_path / "home")
    wiring, _ = demo_wiring("sim6", None)
    r = collect_step(
        platform, wiring, teleop="sim_leader", episodes=1, workspace_id=ws, seed=0, episode_s=1.0, allow_fakes=True
    )
    assert r.committed == 1
    assert_still_stopped(a)


# ---------------------------------------------------------------- the run's own station: a stop stays, by name


def test_a_hold_during_a_regression_check_stays_set_after_it(monkeypatch):
    w = world(monkeypatch)

    def holds(platform, plan, **kw):
        station_latch(w.st.id).set("System 0 held: the arm left its limits", "system0")
        raise RuntimeError("trial 0 stopped: stop latch")

    monkeypatch.setattr("rplat.improve.promote.run_plan", holds)
    res = regression(w)
    assert res.verdict.verdict == "incomplete"
    assert station_latch(w.st.id).is_set, "the check cleared the hold its own trial set"
    assert station_latch(w.st.id).reason == "System 0 held: the arm left its limits"


@pytest.mark.parametrize(
    "step,what",
    [
        (regression, "stop latch is set"),
        (compare, "the comparison refused"),
        (beside, "the beside step refused"),
        (collect, "collection refused"),
    ],
)
def test_a_run_on_a_latched_station_is_refused_by_name_and_clears_nothing(monkeypatch, step, what):
    from rplat.eval.regression import RegressionRefused
    from rplat.improve.round import StationLatched, ends_the_round

    w = world(monkeypatch)
    own = station_latch(w.st.id)
    own.set("a person pressed stop at sim6", "button")
    stub_runners(monkeypatch, lambda *a, **k: pytest.fail("a run started on a latched station"))
    with pytest.raises((RegressionRefused, StationLatched), match=what) as got:
        step(w)
    assert "a person pressed stop at sim6" in str(got.value) and "a person clears it" in str(got.value)
    assert step is regression or ends_the_round(got.value)  # a round ends on it, the beside step included
    assert station_latch(w.st.id) is own and own.is_set
    assert w.meta.find(TrialPlan) == [], "a plan was frozen for a run that was refused"


def test_a_round_and_a_starting_point_on_a_latched_station_are_refused_before_anything_is_recorded(monkeypatch):
    from rplat.improve import promote
    from rplat.improve.round import RoundRefused, RoundSettings, run_round, start_station
    from rplat.schema import Round

    w = world(monkeypatch)
    station_latch(w.st.id).set("a person pressed stop at sim6", "button")
    monkeypatch.setattr(promote, "start_selection", lambda meta, ws, name: (w.cks[0].id, new_id("pro")))
    monkeypatch.setattr(promote, "verify_for_station", lambda *a, **k: None)
    monkeypatch.setattr(promote, "history", lambda meta, ws, sid: SimpleNamespace(rows=[]))
    member = new_id("mem")
    with pytest.raises(RoundRefused, match="stop latch is set"):
        run_round(
            w.platform,
            member_id=member,
            workspace_id=w.ws,
            settings=RoundSettings(station="sim6"),
            wiring=w.wiring,
            allow_fakes=True,
        )
    assert w.meta.find(Round) == []
    stub_runners(monkeypatch, lambda *a, **k: pytest.fail("a starting point collected on a latched station"))
    with pytest.raises(RoundRefused, match="stop latch is set"):
        start_station(w.platform, member_id=member, workspace_id=w.ws, recipe=None, wiring=w.wiring, allow_fakes=True)
    assert station_latch(w.st.id).is_set


@pytest.mark.parametrize(
    "ids,why",
    [
        ("sta_x", "must be a list of ids"),
        (None, "must be a list of ids"),
        ({"sta_x"}, "must be a list of ids"),
        ([""], "is not an id"),
        ([" "], "is not an id"),
        ([None], "is not an id"),
        ([7], "is not an id"),
    ],
)
def test_stop_problems_refuses_what_is_not_a_list_of_ids(ids, why):
    from rplat.station.loop import stop_problems

    got = stop_problems(ids)
    assert len(got) == 1 and why in got[0]


def test_stop_problems_reads_only_the_named_stations():
    from rplat.station.loop import stop_problems

    a = stopped_station()
    b = new_id("sta")
    assert stop_problems([b]) == []
    assert stop_problems([]) == []  # no station yet: a new one gets its own, clear latch
    assert stop_problems([b, a.id]) == [
        f"station {a.id}: the stop latch is set (a person pressed stop at station "
        "A); a person clears it before anything runs there"
    ]
    assert_still_stopped(a)


# ---------------------------------------------------------------- a stop between the check and the run


def test_a_stop_after_the_collect_check_is_still_refused_by_system_0_and_stays_set(tmp_path, monkeypatch):
    """The check before a step only names a stop early; System 0's motion gate is what refuses it. A stop that lands
    after the check and before the run (forced here) stops the real sim collect at the gate, and stays set."""
    from rplat.cli.demo import _setup, demo_wiring
    from rplat.improve import round as rd

    platform, _member, ws = _setup(tmp_path / "home")
    wiring, _ = demo_wiring("sim6", None)
    rd.collect_step(
        platform, wiring, teleop="sim_leader", episodes=1, workspace_id=ws, seed=0, episode_s=1.0, allow_fakes=True
    )  # enrols sim6: its station id is known from here
    (sid,) = rd.station_ids(platform.meta, ws, "sim6")
    checked = rd.refuse_if_latched

    def check_then_stop(ids, what):
        checked(ids, what)  # passes: the latch is clear here
        station_latch(sid).set("a person pressed stop right after the check", "button")

    monkeypatch.setattr(rd, "refuse_if_latched", check_then_stop)
    with pytest.raises(RuntimeError, match="stop|latch|refused"):
        rd.collect_step(
            platform, wiring, teleop="sim_leader", episodes=1, workspace_id=ws, seed=1, episode_s=1.0, allow_fakes=True
        )
    assert station_latch(sid).is_set and station_latch(sid).reason == "a person pressed stop right after the check"


def test_a_stop_after_the_regression_check_is_refused_by_system_0_and_recorded_incomplete(monkeypatch):
    w = world(monkeypatch)
    monkeypatch.setattr("rplat.station.loop.stop_problems", lambda ids: [])  # the check passed; then the stop

    def gate(platform, plan, **kw):
        station_latch(w.st.id).set("a person pressed stop right after the check", "button")
        s0 = system0_on(w.st.id, w.ws)
        try:
            s0.start()  # what run_sim_session does before any write
        finally:
            s0.stop()
        pytest.fail("System 0 started on a latched station")

    monkeypatch.setattr("rplat.improve.promote.run_plan", gate)
    res = regression(w)
    assert res.verdict.verdict == "incomplete" and "GateRefused" in " ".join(res.verdict.reasons)
    assert station_latch(w.st.id).is_set
