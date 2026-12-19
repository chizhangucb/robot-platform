"""The six-step escalation ladder: repeated failures climb it one rung at a time, unavailable rungs are skipped with
their reason, the top rung holds and says so, a success or a resolved rescue resets it, and an availability map that
does not state every rung plainly is refused."""

import threading

import pytest

from rplat.rescue.escalation import (
    PERSON_RUNGS,
    RUNGS,
    Ladder,
    LadderError,
    NoRungLeft,
    sim_availability,
)

ALL = {r: True for r in RUNGS}
STA = "sta_0000000000000001"


def test_repeated_failures_climb_the_ladder_one_rung_each():
    lad = Ladder(ALL)
    steps = [lad.climb(STA, f"failure {i}") for i in range(8)]
    assert [s.rung for s in steps] == [*RUNGS, "line_stop", "line_stop"]
    assert [s.level for s in steps[:6]] == [1, 2, 3, 4, 5, 6]
    assert [s.exhausted for s in steps] == [False] * 6 + [True, True]
    assert [s.needs_person for s in steps[:6]] == [False, False, False, True, True, True]
    assert {s.rung for s in steps if s.needs_person} == PERSON_RUNGS


def test_unavailable_rungs_are_skipped_with_their_reason():
    lad = Ladder(sim_availability(in_episode=False))
    s1 = lad.climb(STA, "episode failed")
    s2 = lad.climb(STA, "episode failed again")
    s3 = lad.climb(STA, "and again")
    assert (s1.rung, s2.rung, s3.rung) == ("retry", "safe_stop", "operator_rescue")
    assert [r for r, _ in s2.skipped] == ["switch_skill", "replan"]
    assert "planner" in dict(s2.skipped)["replan"]
    top = lad.climb(STA, "once more")
    assert top.rung == "operator_rescue" and top.exhausted and dict(top.skipped)["line_stop"]


def test_mid_episode_a_stuck_arm_goes_straight_to_a_person():
    lad = Ladder(sim_availability(in_episode=False))
    s = lad.climb(STA, "stuck", sim_availability(in_episode=True))
    assert s.rung == "operator_rescue" and s.level == 5
    assert [r for r, _ in s.skipped] == ["retry", "switch_skill", "replan", "safe_stop"]


def test_a_success_or_a_resolved_rescue_resets_the_station_and_stations_are_separate():
    lad = Ladder(ALL)
    lad.climb(STA, "f")
    lad.climb(STA, "f")
    lad.climb("sta_0000000000000002", "f")
    assert lad.level(STA) == 2 and lad.level("sta_0000000000000002") == 1
    lad.reset(STA, "episode succeeded")
    assert lad.level(STA) == 0 and lad.climb(STA, "f").rung == "retry"
    assert (
        lad.log[-1]["climb"]["rung"] == "retry"
        and {"reset": {"station_id": STA, "why": "episode succeeded"}} in lad.log
    )


@pytest.mark.parametrize(
    "bad",
    [
        {r: True for r in RUNGS[:-1]},  # line_stop not stated
        {**ALL, "line_stop": False},  # False is not a reason
        {**ALL, "replan": ""},  # a blank reason
        {**ALL, "replan": 1},  # truthy is not True
        {**ALL, "teleport": True},  # not a rung
        [("retry", True)],
    ],
)
def test_an_availability_that_does_not_state_every_rung_plainly_is_refused(bad):
    with pytest.raises(LadderError):
        Ladder(bad)
    with pytest.raises(LadderError):
        Ladder(ALL).climb(STA, "f", bad)


def test_nothing_available_at_all_is_refused_by_name():
    none = {r: "not here" for r in RUNGS}
    with pytest.raises(NoRungLeft, match="no rung is available"):
        Ladder(ALL).climb(STA, "f", none)
    with pytest.raises(LadderError):
        Ladder(ALL).climb(STA, " ")


def test_climbs_from_many_threads_lose_none():
    lad = Ladder(ALL)
    got = []
    ts = [threading.Thread(target=lambda: got.append(lad.climb(STA, "f").level)) for _ in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == [1, 2, 3, 4, 5, 6]


# ---------------------------------------------------------------- the desk that carries a rung out


def desk_with(queue, holds, **kw):
    from rplat.rescue.escalation import ScriptedRescuer, _Desk

    d = _Desk(
        queue=queue,
        ladder=Ladder(sim_availability(in_episode=False)),
        station_id=STA,
        station="a",
        session_id="ses_0000000000000001",
        rescuer=ScriptedRescuer(),
        hold=holds.append,
        inline=True,
        **kw,
    )
    d.start(lambda type_, data, ep: True)
    return d


def stuck_alert():
    from rplat.rescue.monitors import Alert

    return Alert("stuck", "error", 1, "no joint moved", episode_id="ep_0000000000000001", arm="follower")


def test_a_queue_that_refuses_the_request_holds_the_station():
    class Down:
        workspace_id = "ws_000000000000000a"

        def request(self, *a, **kw):
            raise ConnectionError("meta store unreachable")

    holds = []
    d = desk_with(Down(), holds)
    d.post("alert", stuck_alert())
    d.pump()
    assert len(holds) == 1 and "meta store unreachable" in holds[0]
    assert d.problems and d.handled == 1


def test_a_request_closed_elsewhere_lets_the_next_alert_ask_again():
    from rplat import slots
    from rplat.rescue.queue import RescueQueue

    q = RescueQueue(slots.create("meta", "fake"), "ws_000000000000000a")
    d = desk_with(q, [])
    d.post("alert", stuck_alert())
    d.pump()
    assert d.open is not None and len(q.waiting()) == 1
    d.post("alert", stuck_alert())  # still waiting: one request
    d.pump()
    assert len([e for e in d.events if e["type"] == "rescue_queued"]) == 1
    q.resolve(STA, "pat", "fixed it at the console", request_id=d.open.request_id, claim=True)
    d.post("alert", stuck_alert())  # closed by a person elsewhere: a new alert asks again
    d.pump()
    assert len([e for e in d.events if e["type"] == "rescue_queued"]) == 2 and len(q.waiting()) == 1


def test_a_warning_is_recorded_and_climbs_nothing():
    from rplat.rescue.monitors import Alert

    d = desk_with(None, [])
    d.post("alert", Alert("drift", "warn", 1, "tracks worse"))
    d.pump()
    assert [e["type"] for e in d.events] == ["monitor_alert"] and d.steps == [] and d.ladder.level(STA) == 0


# ---------------------------------------------------------------- round 1: a handback resolves only its own request


def two_requests():
    """Request A (episode 1) claimed by the sim person and taken over; a console closes A as the same person, a new
    failure opens B (episode 2) and that person claims B too."""
    from rplat import slots
    from rplat.rescue.queue import RescueQueue

    q = RescueQueue(slots.create("meta", "fake"), "ws_000000000000000a")

    def ask(ep):
        return q.request(STA, station="a", rung="operator_rescue", cause=ep, monitor="stuck", episode_id=ep)[0]

    old = ask("ep_0000000000000001")
    old = q.claim(STA, "sim-person", request_id=old.request_id)
    return q, old, ask


def test_a_late_handback_resolves_only_its_own_request_and_still_records_the_rescue():
    q, old, ask = two_requests()
    holds = []
    d = desk_with(q, holds)
    d.open = d.claimed = old
    q.resolve(STA, "sim-person", "console cleared the first fault", request_id=old.request_id)
    new = ask("ep_0000000000000002")
    q.claim(STA, "sim-person", request_id=new.request_id)
    d.post("back", old)  # the first takeover's handback arrives late
    d.pump()
    assert [(e.request_id, e.state, e.claimed_by) for e in q.open()] == [(new.request_id, "claimed", "sim-person")]
    assert [h["how"] for h in q.history()] == ["console cleared the first fault"]  # no second close, no rescue of B
    assert d.rescued == {"ep_0000000000000001"}  # the takeover happened, in the episode it was taken for
    skip = d.events[-1]
    assert skip["type"] == "rescue_resolve_skipped" and skip["request_id"] == old.request_id
    assert skip["resolved_by"] == "sim-person" and holds == [] and d.problems == []
    assert d.claimed is None and d.open is None


def test_a_handback_whose_request_waits_again_holds_the_station():
    q, old, _ = two_requests()
    holds = []
    d = desk_with(q, holds)
    d.open = d.claimed = old
    q.release(STA, "sim-person", "a person elsewhere gave it back", request_id=old.request_id)
    d.post("back", old)
    d.pump()
    assert len(holds) == 1 and "not claimed" in holds[0]  # the queue and the desk disagree: a person must look
    assert [(e.request_id, e.state) for e in q.open()] == [(old.request_id, "waiting")]
    assert d.rescued == {"ep_0000000000000001"}


def test_a_person_who_arrives_claims_only_the_request_they_walked_to():
    q, old, ask = two_requests()
    q.resolve(STA, "sim-person", "console cleared it", request_id=old.request_id)
    new = ask("ep_0000000000000002")
    d = desk_with(q, [])
    d.post("arrived", old)
    d.pump()
    assert [(e.request_id, e.state) for e in q.open()] == [(new.request_id, "waiting")]
    (ev,) = d.events
    assert ev["type"] == "rescue_claim_refused" and ev["request_id"] == old.request_id and d.claimed is None
