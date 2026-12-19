"""B06: a person at the rescue console reaches a running station through its queue row. The claimant's asks (take
the arm, hand it back) are written in the same compare-and-set as the claim, so an ask never lands for a claim that
moved (interleaved by hand); the station's desk reads claim and asks in one read and acts only on asks under the claim
that holds now, each once; a claim given back, moved or closed gives the arm back; the person resolves, never the
station. A row part nobody can read is refused by name."""

import itertools

import pytest

from rplat import slots
from rplat.rescue.escalation import (
    ConsoleRescuer,
    Ladder,
    RescueResult,
    Step,
    _Desk,
    _label_session,
    _RescueOperator,
    sim_availability,
)
from rplat.rescue.queue import QueueRefused, RescueQueue
from rplat.rescue.takeover import (
    AUTONOMOUS,
    BLEND_IN,
    BLEND_OUT,
    CORRECTING,
    CUED,
    HANDBACK,
    SYNC,
    TAKEOVER_START,
    WAIT_POLICY,
)
from rplat.schema import Event
from rplat.schema.ids import derived_id

WS = "ws_000000000000000a"
STA = "sta_0000000000000001"
SES = "ses_0000000000000001"
EP = "ep_0000000000000001"


def clock(start=10**18, step=10**9):
    c = itertools.count(start, step)
    return lambda: next(c)


@pytest.fixture
def q():
    return RescueQueue(slots.create("meta", "fake"), WS, clock_ns=clock())


def opened(q, ep=EP):
    return q.request(
        STA,
        station="sim6-b",
        rung="operator_rescue",
        cause="stuck: no joint moved",
        monitor="stuck",
        session_id=SES,
        episode_id=ep,
    )[0]


def interleave(q, other, fn):
    """``fn`` on ``q`` with ``other`` landing right after ``q`` first read the row."""
    real, done = q._read, []

    def read(station_id):
        got = real(station_id)
        if not done:
            done.append(True)
            other()
        return got

    q._read = read
    try:
        return fn()
    finally:
        q._read = real


# ---------------------------------------------------------------- asks in the queue row


def test_only_the_claimant_asks_and_each_ask_carries_its_claim(q):
    e = opened(q)
    with pytest.raises(QueueRefused, match="not claimed: claim it before asking for takeover"):
        q.ask(STA, "pat", "takeover", request_id=e.request_id)
    got = q.claim(STA, "pat", request_id=e.request_id)
    with pytest.raises(QueueRefused, match="claimed by pat"):
        q.ask(STA, "sam", "takeover", request_id=e.request_id)
    with pytest.raises(ValueError, match="an ask is one of"):
        q.ask(STA, "pat", "drive", request_id=e.request_id)
    a = q.ask(STA, "pat", "takeover", request_id=e.request_id)
    assert (a["what"], a["by"], a["request_id"], a["claimed_ns"], a["seq"]) == (
        "takeover",
        "pat",
        e.request_id,
        got.claimed_ns,
        1,
    )
    b = q.ask(STA, "pat", "handback", request_id=e.request_id)
    assert b["seq"] == 2 and [x["what"] for x in q.look(STA).asks] == ["takeover", "handback"]


def test_asks_under_an_earlier_claim_are_not_listed_once_the_claim_moved(q):
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    q.release(STA, "pat", "walked away", request_id=e.request_id)
    assert q.look(STA).asks == ()
    q.claim(STA, "pat", request_id=e.request_id)  # the same person again: a new claim, the old ask is not theirs now
    assert q.look(STA).asks == ()
    a = q.ask(STA, "pat", "takeover", request_id=e.request_id)
    assert [x["seq"] for x in q.look(STA).asks] == [a["seq"]] and a["seq"] == 2  # numbers only grow on the row


def test_an_ask_racing_a_claim_that_moves_is_refused_and_leaves_nothing(q):
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    other = RescueQueue(q.meta, WS, clock_ns=clock(2 * 10**18))

    def moved():
        other.release(STA, "pat", "gave it back", request_id=e.request_id)
        other.claim(STA, "sam", request_id=e.request_id)

    with pytest.raises(QueueRefused, match="claimed by sam"):
        interleave(q, moved, lambda: q.ask(STA, "pat", "takeover", request_id=e.request_id))
    look = q.look(STA)
    assert look.open.claimed_by == "sam" and look.asks == ()
    raw = q.meta.get(Event, derived_id("ev", "rescue_queue", WS, STA)).data
    assert not raw.get("asks")


def test_an_ask_racing_a_resolve_is_refused_by_name(q):
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    other = RescueQueue(q.meta, WS, clock_ns=clock(2 * 10**18))
    with pytest.raises(QueueRefused, match=f"request {e.request_id} of station {STA} is closed"):
        interleave(
            q,
            lambda: other.resolve(STA, "pat", "stuck", request_id=e.request_id),
            lambda: q.ask(STA, "pat", "takeover", request_id=e.request_id),
        )


def test_an_ask_for_a_request_that_was_replaced_is_refused(q):
    e = opened(q)
    q.resolve(STA, "pat", "stuck", request_id=e.request_id, claim=True)
    new = opened(q, "ep_0000000000000002")
    q.claim(STA, "pat", request_id=new.request_id)
    with pytest.raises(QueueRefused, match=f"its open request is now {new.request_id}"):
        q.ask(STA, "pat", "takeover", request_id=e.request_id)


@pytest.mark.parametrize(
    "part,bad",
    [
        ("asks", [{"seq": "1", "what": "takeover", "by": "pat", "request_id": "r"}]),
        ("asks", ["takeover"]),
        ("report", {"state": 3, "ns": 1}),
        ("report", {"state": "sync"}),
        ("history", [{"request_id": "r"}]),
        ("ask_seq", -1),
    ],
)
def test_a_row_part_nobody_can_read_is_refused_by_name(q, part, bad):
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    rec, v = q.meta.get_versioned(Event, derived_id("ev", "rescue_queue", WS, STA))
    q.meta.put_expecting(Event.model_validate({**rec.model_dump(), "data": {**rec.data, part: bad}}), v)
    if part == "ask_seq":
        with pytest.raises(QueueRefused, match="unreadable ask number"):
            q.ask(STA, "pat", "takeover", request_id=e.request_id)
        return
    with pytest.raises(QueueRefused, match=f"station {STA} holds an unreadable"):
        q.look(STA)


@pytest.mark.parametrize(
    "part,bad",
    [("asks", [{"seq": "1", "what": "takeover", "by": "pat", "request_id": "r"}]), ("report", {"state": "sync"})],
)
def test_an_ask_never_writes_over_a_row_part_nobody_can_read(q, part, bad):
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    rec, v = q.meta.get_versioned(Event, derived_id("ev", "rescue_queue", WS, STA))
    q.meta.put_expecting(Event.model_validate({**rec.model_dump(), "data": {**rec.data, part: bad}}), v)
    for what in ("takeover", "handback"):
        with pytest.raises(QueueRefused, match="unreadable"):
            q.ask(STA, "pat", what, request_id=e.request_id)
    after = q.meta.get(Event, derived_id("ev", "rescue_queue", WS, STA)).data
    assert len(after[part]) == len(bad) and "ask_seq" not in after  # nothing added


def test_what_an_ask_requires_is_checked_on_the_read_it_is_written_on(q):
    """The check runs again on the retry after a report landed between the first read and the write."""
    e = opened(q)
    q.claim(STA, "pat", request_id=e.request_id)
    q.report(STA, {"state": "autonomous", "session_id": SES, "console": True})
    other = RescueQueue(q.meta, WS, clock_ns=clock(2 * 10**18))
    seen = []

    def listening(cur, report):
        seen.append(report["state"])
        if report["state"] == "ended":
            raise QueueRefused("its session has ended")

    with pytest.raises(QueueRefused, match="has ended"):
        interleave(
            q,
            lambda: other.report(STA, {"state": "ended", "session_id": SES, "console": True}),
            lambda: q.ask(STA, "pat", "takeover", request_id=e.request_id, require=listening),
        )
    assert seen == ["autonomous", "ended"] and q.look(STA).asks == ()


def test_the_report_is_the_stations_and_carries_when_it_was_written(q):
    q.report(STA, {"state": "sync", "session_id": SES, "console": True})
    r = q.look(STA).report
    assert r["state"] == "sync" and r["console"] is True and isinstance(r["ns"], int)
    with pytest.raises(ValueError, match="names its state"):
        q.report(STA, {"session_id": SES})


# ---------------------------------------------------------------- the station's desk reads the row


class Rec:
    def __init__(self):
        self.events = []

    def __call__(self, type_, data, ep):
        self.events.append(type_)
        return True


def desk(q, holds=None, poll_s=0.1):
    d = _Desk(
        queue=q,
        ladder=Ladder(sim_availability(in_episode=False)),
        station_id=STA,
        station="sim6-b",
        session_id=SES,
        rescuer=ConsoleRescuer(poll_s=poll_s),
        hold=(holds if holds is not None else []).append,
    )
    d.operator = _RescueOperator(d.rescuer, d)
    d._record = Rec()  # recorded as in a session file; the thread is not started, polls are called by hand
    return d


def asked(d):
    """The desk asks the queue for a person mid-episode, as a stuck alert would make it."""
    step = Step(STA, "operator_rescue", 5, "stuck: no joint moved")
    return d.ask(step, "stuck", EP, mid_episode=True)


def types(d):
    return [e["type"] for e in d.events]


def test_with_no_request_open_a_poll_reads_nothing():
    class NoReads:
        workspace_id = WS

        def look(self, station_id):
            raise AssertionError("read the row with nothing open")

    d = desk(NoReads())
    d.poll()
    assert d.events == [] and d.problems == []


def test_claim_then_takeover_ask_takes_the_arm_once(q):
    d = desk(q)
    e = asked(d)
    assert q.look(STA).report["request_id"] == e.request_id and q.look(STA).report["state"] == "starting"
    q.claim(STA, "pat", request_id=e.request_id)
    d.poll()
    assert types(d)[-1] == "rescue_claimed" and q.look(STA).report["claimed_by"] == "pat"
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)  # tapped twice
    d.poll()
    assert types(d)[-2:] == ["rescue_takeover_asked", "rescue_takeover_asked"]
    op = d.operator
    assert op.poll(AUTONOMOUS, 3.0, 3.0) == "takeover"
    assert op.poll(SYNC, 3.1, 0.0) is None and op.poll(CORRECTING, 4.0, 0.5) is None  # taken once, kept, no timer
    d.poll()  # nothing new on the row: nothing done again
    assert types(d)[-1] == "rescue_takeover_asked" and d.problems == []


def test_handback_ask_gives_the_arm_back_and_leaves_the_resolve_to_the_person(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(AUTONOMOUS, 3.0, 3.0) == "takeover" and op.poll(CORRECTING, 5.0, 1.0) is None
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    d.poll()
    assert op.poll(CORRECTING, 5.1, 1.1) == "handback"
    assert op.poll(WAIT_POLICY, 5.2, 0.0) is None
    assert op.poll(AUTONOMOUS, 6.0, 0.0) is None
    kind, item = d._inbox.get_nowait()  # what the operator posted, handled as the desk's thread does
    while kind != "back":
        kind, item = d._inbox.get_nowait()
    d._handle(kind, item)
    assert types(d)[-1] == "rescue_handed_back" and d.rescued == {EP}
    look = q.look(STA)
    assert look.open.request_id == e.request_id and look.open.state == "claimed"  # the label is the person's
    q.resolve(STA, "pat", "stuck: freed the arm", request_id=e.request_id)
    d.poll()
    assert types(d)[-1] == "rescue_resolved" and d.events[-1]["how"] == "stuck: freed the arm"
    assert d.open is None and d.ladder.level(STA) == 0 and d.problems == []


@pytest.mark.parametrize("how", ["release", "resolve", "moved"])
def test_a_claim_that_ends_or_moves_while_the_arm_is_taken_gives_it_back(q, how):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(AUTONOMOUS, 3.0, 3.0) == "takeover"
    if how == "release":
        q.release(STA, "pat", "walked off", request_id=e.request_id)
    elif how == "resolve":
        q.resolve(STA, "pat", "stuck", request_id=e.request_id)
    else:
        q.release(STA, "pat", "walked off", request_id=e.request_id)
        q.claim(STA, "sam", request_id=e.request_id)
    d.poll()
    assert op.poll(CORRECTING, 4.0, 0.5) == "handback"
    want = {
        "release": ["rescue_released"],
        "resolve": ["rescue_resolved"],
        "moved": ["rescue_released", "rescue_claimed"],
    }[how]
    assert types(d)[-len(want) :] == want


def test_the_old_claimants_ask_is_never_acted_on_for_the_new_claim(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    d.poll()
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    q.release(STA, "pat", "walked off", request_id=e.request_id)  # before the station read pat's ask
    q.claim(STA, "sam", request_id=e.request_id)
    d.poll()
    assert "rescue_takeover_asked" not in types(d)
    assert d.operator.poll(AUTONOMOUS, 3.0, 3.0) is None  # nobody's arm
    q.ask(STA, "sam", "takeover", request_id=e.request_id)
    d.poll()
    assert d.events[-1]["by"] == "sam" and d.operator.poll(AUTONOMOUS, 3.1, 3.1) == "takeover"


def test_asks_made_before_this_run_opened_its_request_are_not_acted_on(q):
    e = opened(q)  # an earlier run asked; this request is still open
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d = desk(q)
    again = asked(d)
    assert again.request_id == e.request_id
    d.poll()
    assert "rescue_takeover_asked" not in types(d) and d.operator.poll(AUTONOMOUS, 1.0, 1.0) is None
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 1.1, 1.1) == "takeover"


def test_a_handback_asked_before_the_take_started_drops_it(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 3.0, 3.0) is None


def take(d, q, e, who="pat"):
    q.ask(STA, who, "takeover", request_id=e.request_id)
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 3.0, 3.0) == "takeover"
    assert d.operator.poll(CORRECTING, 4.0, 0.5) is None


def test_the_arm_can_be_taken_again_after_it_was_handed_back(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    take(d, q, e)
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(CORRECTING, 5.0, 1.0) == "handback" and op.poll(AUTONOMOUS, 6.0, 0.0) is None
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    assert op.poll(AUTONOMOUS, 7.0, 1.0) == "takeover"
    assert op.poll(SYNC, 7.1, 0.0) is None and op.poll(CORRECTING, 8.0, 0.5) is None  # kept, never handed back


def test_a_handback_and_a_takeover_read_together_hand_back_then_take_again(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    take(d, q, e)
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(CORRECTING, 5.0, 1.0) == "handback" and op.poll(AUTONOMOUS, 6.0, 0.0) is None
    assert op.poll(AUTONOMOUS, 6.1, 0.1) == "takeover"


def test_a_new_claimants_takeover_read_with_the_old_claims_end_takes_the_arm_after_the_handback(q):
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    take(d, q, e)
    q.release(STA, "pat", "my shift ended", request_id=e.request_id)
    q.claim(STA, "sam", request_id=e.request_id)
    q.ask(STA, "sam", "takeover", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(CORRECTING, 5.0, 1.0) == "handback" and op.poll(AUTONOMOUS, 6.0, 0.0) is None
    assert op.poll(AUTONOMOUS, 6.1, 0.1) == "takeover" and d.events[-1]["by"] == "sam"


def test_a_request_another_run_opened_is_never_served_by_this_one(q):
    d = desk(q)
    e = asked(d)
    q.resolve(STA, "pat", "stuck", request_id=e.request_id, claim=True)
    other = q.request(
        STA, station="sim6-b", rung="operator_rescue", cause="stuck", monitor="stuck", session_id="ses_0000000000000002"
    )[0]
    q.claim(STA, "sam", request_id=other.request_id)
    q.ask(STA, "sam", "takeover", request_id=other.request_id)
    d.poll()  # its own request is closed: noted, and the other run's is not adopted
    assert types(d)[-1] == "rescue_resolved" and d.open is None
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 3.0, 3.0) is None and "rescue_takeover_asked" not in types(d)
    assert q.look(STA).report["request_id"] is None


def test_a_run_whose_alert_joins_another_runs_request_never_takes_the_arm_for_it(q):
    other = q.request(
        STA, station="sim6-b", rung="operator_rescue", cause="stuck", monitor="stuck", session_id="ses_0000000000000002"
    )[0]
    d = desk(q)
    joined = asked(d)  # this run's alert finds the other run's request open and joins it
    assert joined.request_id == other.request_id
    assert q.look(STA).report["request_id"] is None  # this run says it serves no request
    q.claim(STA, "sam", request_id=other.request_id)
    q.ask(STA, "sam", "takeover", request_id=other.request_id)
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 1.0, 1.0) is None
    assert not {"rescue_claimed", "rescue_takeover_asked"} & set(types(d))


def test_a_refresh_that_finds_another_runs_request_never_takes_the_arm_for_it(q):
    d = desk(q)
    e = asked(d)
    q.resolve(STA, "pat", "stuck", request_id=e.request_id, claim=True)
    other = q.request(
        STA, station="sim6-b", rung="operator_rescue", cause="stuck", monitor="stuck", session_id="ses_0000000000000002"
    )[0]
    assert d.still_open() and d.open.request_id == other.request_id
    q.claim(STA, "sam", request_id=other.request_id)
    q.ask(STA, "sam", "takeover", request_id=other.request_id)
    d.poll()
    assert d.operator.poll(AUTONOMOUS, 1.0, 1.0) is None and "rescue_takeover_asked" not in types(d)


def test_a_poll_that_fails_holds_the_station_once_and_stops_reading(q):
    holds = []
    d = desk(q, holds)
    asked(d)
    calls = []

    def broken(station_id):
        calls.append(station_id)
        raise ConnectionError("meta store unreachable")

    q.look = broken
    d._handle("poll", None)
    d._handle("poll", None)
    assert len(holds) == 1 and "meta store unreachable" in holds[0] and len(calls) == 1


def test_a_report_that_cannot_be_written_is_named_and_holds_nothing(q):
    holds = []
    d = desk(q, holds)
    asked(d)

    def down(*a, **kw):
        raise ConnectionError("meta store unreachable")

    q.report = down
    d._handle("state", SYNC)
    assert holds == [] and "reporting sync to the console failed" in d.problems[-1]


def test_states_are_reported_once_per_change(q):
    d = desk(q)
    op = d.operator
    for s in (AUTONOMOUS, AUTONOMOUS, SYNC, SYNC, CORRECTING):
        op.poll(s, 1.0, 1.0)
    got = []
    while not d._inbox.empty():
        got.append(d._inbox.get_nowait())
    assert got == [("state", AUTONOMOUS), ("state", SYNC), ("state", CORRECTING)]


@pytest.mark.parametrize("bad", [0, -1, 1.5, float("nan"), True, "0.1"])
def test_a_poll_period_that_is_not_a_short_positive_time_is_refused(bad):
    with pytest.raises(ValueError, match="poll_s"):
        ConsoleRescuer(poll_s=bad)


def test_a_console_run_in_sim_time_is_refused_before_anything_runs(tmp_path):
    from rplat.platform import Platform
    from rplat.rescue.escalation import run_rescue_session
    from rplat.rescue.takeover import TakeoverSettings
    from rplat.station.discovery import SimWiring

    p = Platform.ephemeral(tmp_path / "home")
    with pytest.raises(ValueError, match="real time"):
        run_rescue_session(
            p,
            SimWiring(station="sim6-b"),
            workspace_id=WS,
            queue=RescueQueue(p.meta, WS),
            ladder=Ladder(sim_availability(in_episode=False)),
            rescuer=ConsoleRescuer(),
            settings=TakeoverSettings(leader_drive=True),
            sim_time=True,
            threaded=False,
            allow_fakes=True,
        )
    assert not (tmp_path / "home" / "sessions").exists() or not any((tmp_path / "home" / "sessions").iterdir())


# ---------------------------------------------------------------- round 1: a cancel is a cancel; B05 between episodes


def drain(d):
    """Handle what the operator posted, as the desk's thread does."""
    while not d._inbox.empty():
        d._handle(*d._inbox.get_nowait())


@pytest.mark.parametrize("at", [SYNC, CUED, BLEND_IN, TAKEOVER_START])
def test_a_takeover_handed_back_before_the_person_had_the_arm_is_a_cancel_not_a_rescue(q, at):
    """The takeover machine cancels a handback asked in sync, cued or blend_in (and one in takeover_start never
    reaches correcting): the desk records a cancel, never a hand-back, and the episode is not rescued."""
    d = desk(q)
    e = asked(d)
    q.claim(STA, "pat", request_id=e.request_id)
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    op = d.operator
    assert op.poll(AUTONOMOUS, 1.0, 1.0) == "takeover"
    assert op.poll(SYNC, 1.1, 0.0) is None
    if at != SYNC:
        assert op.poll(at, 1.5, 0.0) is None
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    d.poll()
    assert op.poll(at, 2.0, 0.5) == "handback"
    for st in (HANDBACK, WAIT_POLICY, BLEND_OUT, AUTONOMOUS) if at == TAKEOVER_START else (WAIT_POLICY, AUTONOMOUS):
        assert op.poll(st, 2.1, 0.0) is None
    drain(d)
    assert "rescue_handed_back" not in types(d) and types(d)[-1] == "rescue_takeover_cancelled"
    assert d.events[-1]["request_id"] == e.request_id and d.events[-1]["by"] == "pat"
    assert d.rescued == set() and d.problems == []
    look = q.look(STA)  # the request is untouched: still the person's to resolve or give back
    assert look.open.request_id == e.request_id and look.open.state == "claimed"
    # taken again and driven this time: that one is a rescue
    q.ask(STA, "pat", "takeover", request_id=e.request_id)
    d.poll()
    assert op.poll(AUTONOMOUS, 3.0, 1.0) == "takeover" and op.poll(CORRECTING, 4.0, 0.5) is None
    q.ask(STA, "pat", "handback", request_id=e.request_id)
    d.poll()
    assert op.poll(CORRECTING, 4.5, 1.0) == "handback" and op.poll(AUTONOMOUS, 5.0, 0.0) is None
    drain(d)
    assert types(d)[-1] == "rescue_handed_back" and d.rescued == {EP}


class RecEp(Rec):
    def __call__(self, type_, data, ep):
        self.events.append((type_, ep))
        return True


def test_a_joined_request_closing_moves_neither_the_ladder_nor_another_sessions_episode_into_this_one(q):
    other = q.request(
        STA,
        station="sim6-b",
        rung="operator_rescue",
        cause="stuck",
        monitor="stuck",
        session_id="ses_0000000000000002",
        episode_id="ep_0000000000000009",
    )[0]
    d = desk(q)
    d._record = RecEp()
    d.ladder.climb(STA, "stuck: no joint moved", sim_availability(in_episode=True))
    joined = asked(d)
    assert joined.request_id == other.request_id and d.ladder.level(STA) == 5
    q.resolve(STA, "sam", "stuck: freed it", request_id=other.request_id, claim=True)
    d.poll()
    assert d.ladder.level(STA) == 5  # not this run's rescue: no climb down, as with no console
    assert "rescue_resolved" not in types(d) and types(d)[-1] == "rescue_request_closed"
    assert d.events[-1]["session_id"] == "ses_0000000000000002" and d.events[-1]["by"] == "sam"
    assert all(ep != "ep_0000000000000009" for _, ep in d._record.events)  # nothing under the other run's episode
    assert d.open is None and d.problems == []


def test_the_ladder_never_climbs_down_while_another_request_is_open(q):
    d = desk(q)
    d.ladder.climb(STA, "stuck: no joint moved", sim_availability(in_episode=True))
    e = asked(d)
    q.resolve(STA, "pat", "stuck", request_id=e.request_id, claim=True)
    q.request(
        STA, station="sim6-b", rung="operator_rescue", cause="stuck", monitor="stuck", session_id="ses_0000000000000002"
    )
    d.poll()
    assert types(d)[-1] == "rescue_resolved" and d.ladder.level(STA) == 5


class Row:
    def __init__(self, id_):
        self.id, self.end_reason, self.start_time_ns, self.end_time_ns = id_, "finished", 1, 2


class FakeIndex:
    def __init__(self, rows):
        self.rows, self.labels = rows, []

    def episodes(self, session_id):
        return self.rows

    def locked(self):
        import contextlib

        return contextlib.nullcontext()

    def set_outcome(self, ep, outcome):
        pass

    def label_committed(self, ep, key, value):
        self.labels.append((ep, key, value))


def label_with(monkeypatch, facts):
    import rplat.rescue.escalation as esc
    from rplat.rescue.failure import FailureJudge

    monkeypatch.setattr(esc, "_file_facts", facts)
    idx = FakeIndex([Row(EP)])
    res = RescueResult(session=None)
    assert (
        _label_session(idx, "unused.mcap", SES, "task", FailureJudge(), res, returned={}, alerts=[], rescued={EP})
        is None
    )
    return idx, res


def test_the_files_facts_decide_rescued_and_the_desk_never_overrides_them(monkeypatch):
    """The desk saw a take (``rescued``) but the file holds no ``correcting`` in the episode: not rescued."""
    idx, res = label_with(monkeypatch, lambda path, rows: {r.id: {"alerts": set(), "rescued": False} for r in rows})
    assert (EP, "label", "rescued") not in idx.labels and res.rescued == []
    idx, res = label_with(monkeypatch, lambda path, rows: {r.id: {"alerts": set(), "rescued": True} for r in rows})
    assert (EP, "label", "rescued") in idx.labels and res.rescued == [EP]


def test_a_file_that_cannot_be_read_falls_back_to_what_the_desk_saw(monkeypatch):
    def unreadable(path, rows):
        raise OSError("gone")

    idx, res = label_with(monkeypatch, unreadable)
    assert (EP, "label", "rescued") in idx.labels and res.rescued == [EP]
    assert "reading the session file for labels failed" in res.problems[0]
