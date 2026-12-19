"""The rescue queue in the meta store: order across five stations, one request per station, one claimant per
request, every change a compare-and-set (two writers interleaved by hand), and a store without compare-and-set or a
row nobody can read refused by name. On the in-memory store and on SQLite (two store instances, as two processes)."""

import itertools

import pytest

from rplat import slots
from rplat.platform import Platform
from rplat.rescue.queue import QueueRefused, RescueQueue, order
from rplat.schema import Event
from rplat.schema.ids import derived_id

WS = "ws_000000000000000a"
STATIONS = [f"sta_00000000000000{i:02d}" for i in range(1, 6)]


@pytest.fixture(params=["fake", "sqlite"])
def meta(request, tmp_path):
    if request.param == "fake":
        return slots.create("meta", "fake")
    return Platform.ephemeral(tmp_path / "home").meta


def clock(start=10**18, step=10**9):
    c = itertools.count(start, step)
    return lambda: next(c)


def test_queue_order_across_five_stations(meta):
    q = RescueQueue(meta, WS, clock_ns=clock())
    asks = [
        (STATIONS[0], "safe_stop"),
        (STATIONS[1], "operator_rescue"),
        (STATIONS[2], "safe_stop"),
        (STATIONS[3], "line_stop"),
        (STATIONS[4], "operator_rescue"),
    ]
    ids = {}
    for sid, rung in asks:  # each one second after the one before
        ids[sid] = q.request(sid, station=sid[-2:], rung=rung, cause="stuck", monitor="stuck")[0].request_id
    want = [STATIONS[3], STATIONS[1], STATIONS[4], STATIONS[0], STATIONS[2]]  # rung first, then longest wait
    assert [e.station_id for e in q.waiting()] == want
    q.claim(STATIONS[1], "pat", request_id=ids[STATIONS[1]])
    assert [e.station_id for e in q.waiting()] == [s for s in want if s != STATIONS[1]]
    assert [e.station_id for e in q.open()] == want  # claimed ones stay listed, in place


def test_ties_are_broken_by_station_id_whatever_order_the_store_returns(meta):
    q = RescueQueue(meta, WS, clock_ns=lambda: 10**18)  # every request at the same instant
    for sid in reversed(STATIONS):
        q.request(sid, station="s", rung="operator_rescue", cause="c", monitor="stuck")
    got = q.waiting()
    assert [e.station_id for e in got] == STATIONS
    assert order(list(reversed(got))) == got


def test_one_request_per_station_a_higher_rung_raises_it_and_keeps_its_place(meta):
    q = RescueQueue(meta, WS, clock_ns=clock())
    e1, made1 = q.request(STATIONS[0], station="a", rung="safe_stop", cause="first", monitor="stuck")
    e2, made2 = q.request(STATIONS[0], station="a", rung="safe_stop", cause="again", monitor="failing")
    assert made1 and not made2 and e2 == e1
    e3, made3 = q.request(STATIONS[0], station="a", rung="line_stop", cause="worse", monitor="failing")
    assert not made3 and e3.rung == "line_stop" and e3.request_id == e1.request_id
    assert e3.requested_ns == e1.requested_ns and len(q.waiting()) == 1


def test_claim_resolve_release_and_who_may_do_what(meta):
    q = RescueQueue(meta, WS, clock_ns=clock())
    with pytest.raises(QueueRefused, match="is not open at station"):
        q.claim(STATIONS[0], "pat", request_id="ev_0000000000000001")
    rid = q.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")[0].request_id
    assert q.current(STATIONS[0]).request_id == rid and q.current(STATIONS[1]) is None
    with pytest.raises(QueueRefused, match="claim it before"):
        q.resolve(STATIONS[0], "pat", "done", request_id=rid)
    q.claim(STATIONS[0], "pat", request_id=rid)
    assert q.claim(STATIONS[0], "pat", request_id=rid).claimed_by == "pat"  # asking again is no change
    with pytest.raises(QueueRefused, match="already claimed by pat"):
        q.claim(STATIONS[0], "sam", request_id=rid)
    with pytest.raises(QueueRefused, match="claimed by pat"):
        q.resolve(STATIONS[0], "sam", "done", request_id=rid)
    with pytest.raises(QueueRefused):
        q.release(STATIONS[0], "sam", "not mine", request_id=rid)
    back = q.release(STATIONS[0], "pat", "called away", request_id=rid)
    assert back.state == "waiting" and "called away" in back.cause
    q.claim(STATIONS[0], "sam", request_id=rid)
    done = q.resolve(STATIONS[0], "sam", "cleared the jam", request_id=rid)
    assert done["resolved_by"] == "sam" and done["how"] == "cleared the jam"
    assert q.open() == [] and q.history()[0]["request_id"] == done["request_id"] == rid
    assert q.closed(STATIONS[0], rid)["resolved_by"] == "sam"
    with pytest.raises(QueueRefused, match=f"request {rid} of station {STATIONS[0]} is closed"):
        q.resolve(STATIONS[0], "sam", "again", request_id=rid)


@pytest.mark.parametrize("bad", [{"rung": "retry"}, {"cause": " "}, {"station": ""}, {"monitor": None}])
def test_a_request_with_a_missing_or_wrong_field_is_refused(meta, bad):
    kw = {"station": "a", "rung": "operator_rescue", "cause": "stuck", "monitor": "stuck", **bad}
    with pytest.raises(ValueError):
        RescueQueue(meta, WS).request(STATIONS[0], **kw)


def test_requests_are_per_workspace(meta):
    a = RescueQueue(meta, WS, clock_ns=clock())
    b = RescueQueue(meta, "ws_000000000000000b", clock_ns=clock())
    a.request(STATIONS[0], station="a", rung="operator_rescue", cause="c", monitor="stuck")
    assert b.waiting() == [] and len(a.waiting()) == 1


def interleave(q, other, fn):
    """Run ``fn`` on ``q`` with ``other``'s change landing right after ``q`` read the row: the compare-and-set must
    see it and go round again."""
    real, done = q._read, []

    def read(station_id):
        got = real(station_id)
        if not done:
            done.append(True)
            other()
        return got

    q._read = read
    return fn()


def test_two_monitors_asking_at_once_leave_one_request(meta):
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    first = []
    second = interleave(
        q1,
        lambda: first.append(
            q2.request(STATIONS[0], station="a", rung="operator_rescue", cause="one", monitor="stuck")
        ),
        lambda: q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="two", monitor="failing"),
    )
    (e1, made1), (e2, made2) = first[0], second
    assert made1 and not made2 and e2.request_id == e1.request_id and len(q1.waiting()) == 1


def test_two_people_claiming_at_once_leave_one_claimant(meta):
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    rid = q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")[0].request_id
    with pytest.raises(QueueRefused, match="already claimed by sam"):
        interleave(
            q1,
            lambda: q2.claim(STATIONS[0], "sam", request_id=rid),
            lambda: q1.claim(STATIONS[0], "pat", request_id=rid),
        )
    assert q1.open()[0].claimed_by == "sam"


def test_a_resolve_racing_a_new_request_loses_neither(meta):
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    rid = q1.request(STATIONS[0], station="a", rung="safe_stop", cause="stuck", monitor="stuck")[0].request_id
    q1.claim(STATIONS[0], "pat", request_id=rid)
    interleave(
        q1,
        lambda: q2.request(STATIONS[0], station="a", rung="line_stop", cause="worse", monitor="failing"),
        lambda: q1.resolve(STATIONS[0], "pat", "done", request_id=rid),
    )
    # the raise landed first, then the resolve closed that same request: nothing is left half done
    assert q1.open() == [] and q1.history()[0]["rung"] == "line_stop"


def test_the_queue_works_across_store_instances(tmp_path):
    meta = Platform.ephemeral(tmp_path / "home").meta
    q1, q2 = RescueQueue(meta, WS), RescueQueue(meta.reopen(), WS)
    rid = q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")[0].request_id
    assert [e.station_id for e in q2.waiting()] == [STATIONS[0]]
    q2.claim(STATIONS[0], "pat", request_id=rid)
    with pytest.raises(QueueRefused, match="already claimed"):
        q1.claim(STATIONS[0], "sam", request_id=rid)


def test_a_store_without_compare_and_set_is_refused():
    class Plain:
        def put(self, r):
            return r

        def find(self, cls, **kw):
            return []

    with pytest.raises(QueueRefused, match="compare-and-set"):
        RescueQueue(Plain(), WS)


def test_an_unreadable_row_is_refused_not_skipped(meta):
    q = RescueQueue(meta, WS, clock_ns=clock())
    q.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")
    meta.put(
        Event(
            id=derived_id("ev", "rescue_queue", WS, STATIONS[1]),
            workspace_id=WS,
            station_id=STATIONS[1],
            type="rescue_queue",
            data={"open": {"station_id": STATIONS[1], "rung": "nap"}, "history": []},
        )
    )
    with pytest.raises(QueueRefused, match="unreadable"):
        q.waiting()


@pytest.mark.parametrize("bad", ["not a map", {"station_id": STATIONS[0], "rung": "operator_rescue"}, None])
def test_an_unreadable_open_request_is_refused_on_every_change(meta, bad):
    q = RescueQueue(meta, WS, clock_ns=clock())
    meta.put(
        Event(
            id=derived_id("ev", "rescue_queue", WS, STATIONS[0]),
            workspace_id=WS,
            station_id=STATIONS[0],
            type="rescue_queue",
            data={"open": bad, "history": []},
        )
    )
    if bad is None:  # nothing open: a fresh request is fine
        assert q.request(STATIONS[0], station="a", rung="safe_stop", cause="c", monitor="stuck")[1]
        return
    for change in (
        lambda: q.request(STATIONS[0], station="a", rung="safe_stop", cause="c", monitor="stuck"),
        lambda: q.claim(STATIONS[0], "pat", request_id="ev_0000000000000001"),
        lambda: q.waiting(),
    ):
        with pytest.raises(QueueRefused, match="unreadable"):
            change()


# ---------------------------------------------------------------- found in the self-check (Grok pass)


@pytest.mark.parametrize("claimed_by", [1, " ", ["pat"]])
def test_a_claim_by_no_readable_person_is_refused_not_listed(meta, claimed_by):
    e, _ = RescueQueue(slots.create("meta", "fake"), WS, clock_ns=clock()).request(
        STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck"
    )
    q = RescueQueue(meta, WS, clock_ns=clock())
    meta.put(
        Event(
            id=derived_id("ev", "rescue_queue", WS, STATIONS[0]),
            workspace_id=WS,
            station_id=STATIONS[0],
            type="rescue_queue",
            data={"open": {**e.to_dict(), "state": "claimed", "claimed_by": claimed_by}, "history": []},
        )
    )
    with pytest.raises(QueueRefused, match="unreadable"):
        q.open()


def test_resolve_with_claim_closes_a_waiting_request_in_one_write(meta):
    q = RescueQueue(meta, WS, clock_ns=clock())
    rid = q.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")[0].request_id
    writes = []
    real = q._write
    q._write = lambda *a, **kw: (writes.append(1), real(*a, **kw))[1]
    done = q.resolve(STATIONS[0], "pat", "freed it", request_id=rid, claim=True)
    assert len(writes) == 1 and done["resolved_by"] == "pat" and q.open() == []
    rid = q.request(STATIONS[1], station="b", rung="operator_rescue", cause="stuck", monitor="stuck")[0].request_id
    q.claim(STATIONS[1], "sam", request_id=rid)
    with pytest.raises(QueueRefused, match="claimed by sam"):
        q.resolve(STATIONS[1], "pat", "freed it", request_id=rid, claim=True)  # someone else's claim needs them


def test_the_cli_resolve_that_fails_leaves_the_station_waiting(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.station import snapshot as snap

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    q = RescueQueue(Platform.ephemeral(home).meta, snap.LOCAL_WORKSPACE_ID)
    q.request(STATIONS[0], station="a", rung="operator_rescue", cause="stuck", monitor="stuck")
    real = RescueQueue._write
    calls = []

    def failing(self, station_id, rec, version, data):
        calls.append(data.get("open"))
        if data.get("open") is None:  # the write that closes the request fails
            raise QueueRefused("meta store write failed")
        return real(self, station_id, rec, version, data)

    monkeypatch.setattr(RescueQueue, "_write", failing)
    out = CliRunner().invoke(build_app(), ["rescue", "resolve", STATIONS[0], "--by", "pat", "--how", "freed it"])
    monkeypatch.setattr(RescueQueue, "_write", real)
    assert out.exit_code == 1 and calls == [None]  # one write, and it failed: nothing half done
    assert [(e.station_id, e.state) for e in q.waiting()] == [(STATIONS[0], "waiting")]


# ---------------------------------------------------------------- round 1: a change acts only on the request it names


def close_then_ask_again(q, by="pat"):
    """Another writer closes the station's open request and a new failure opens the next one, all between this
    writer's read and its write (``interleave``). Returns the new request."""
    got = []

    def other():
        cur = q.current(STATIONS[0])
        if cur.state == "waiting":
            q.claim(STATIONS[0], by, request_id=cur.request_id)
        q.resolve(STATIONS[0], by, "freed the first jam", request_id=cur.request_id)
        got.append(q.request(STATIONS[0], station="a", rung="operator_rescue", cause="second jam", monitor="stuck")[0])

    return got, other


def test_a_resolve_acts_only_on_the_request_it_started_on(meta):
    # two resolves race on request A: one closes it, a new failure opens B, the other's retry must not close B
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    a = q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="first jam", monitor="stuck")[0]
    got, other = close_then_ask_again(q2)
    with pytest.raises(
        QueueRefused,
        match=f"request {a.request_id} of station {STATIONS[0]} is closed "
        r"\(resolved by pat\); its open request is now",
    ):
        interleave(
            q1,
            other,
            lambda: q1.resolve(STATIONS[0], "pat", "freed the first jam", request_id=a.request_id, claim=True),
        )
    (b,) = got
    assert [(e.request_id, e.state, e.cause) for e in q1.open()] == [(b.request_id, "waiting", "second jam")]
    assert [h["request_id"] for h in q1.history()] == [a.request_id]  # A closed once, B untouched


def test_a_claim_acts_only_on_the_request_it_started_on(meta):
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    a = q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="first jam", monitor="stuck")[0]
    got, other = close_then_ask_again(q2, by="sam")
    with pytest.raises(QueueRefused, match=f"request {a.request_id} .* is closed"):
        interleave(q1, other, lambda: q1.claim(STATIONS[0], "pat", request_id=a.request_id))
    assert [(e.request_id, e.state) for e in q1.open()] == [(got[0].request_id, "waiting")]


def test_a_release_acts_only_on_the_request_it_started_on(meta):
    # pat holds A; elsewhere pat (the same name) closes A and claims the next request B; the late release of A
    # must not put B back to waiting
    q1, q2 = RescueQueue(meta, WS, clock_ns=clock()), RescueQueue(meta, WS, clock_ns=clock())
    a = q1.request(STATIONS[0], station="a", rung="operator_rescue", cause="first jam", monitor="stuck")[0]
    q1.claim(STATIONS[0], "pat", request_id=a.request_id)
    got, other = close_then_ask_again(q2)

    def and_claim():
        other()
        q2.claim(STATIONS[0], "pat", request_id=got[0].request_id)

    with pytest.raises(QueueRefused, match=f"request {a.request_id} .* is closed"):
        interleave(q1, and_claim, lambda: q1.release(STATIONS[0], "pat", "called away", request_id=a.request_id))
    assert [(e.request_id, e.state, e.claimed_by) for e in q1.open()] == [(got[0].request_id, "claimed", "pat")]


def test_the_cli_resolve_closes_only_the_request_it_names(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.station import snapshot as snap

    home = tmp_path / "home"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    q = RescueQueue(Platform.ephemeral(home).meta, snap.LOCAL_WORKSPACE_ID)
    a = q.request(STATIONS[0], station="a", rung="operator_rescue", cause="first", monitor="stuck")[0]
    q.resolve(STATIONS[0], "sam", "freed it", request_id=a.request_id, claim=True)
    b = q.request(STATIONS[0], station="a", rung="operator_rescue", cause="second", monitor="stuck")[0]
    cli = CliRunner()
    out = cli.invoke(
        build_app(), ["rescue", "resolve", STATIONS[0], "--by", "pat", "--how", "x", "--request", a.request_id]
    )
    assert out.exit_code == 1 and f"request {a.request_id}" in out.output and "is closed" in out.output, out.output
    assert [e.request_id for e in q.waiting()] == [b.request_id]
    out = cli.invoke(build_app(), ["rescue", "resolve", STATIONS[0], "--by", "pat", "--how", "x"])  # the open one
    assert out.exit_code == 0, out.output
    assert q.open() == [] and q.history()[0]["request_id"] == b.request_id
    out = cli.invoke(build_app(), ["rescue", "resolve", STATIONS[0], "--by", "pat", "--how", "x"])
    assert out.exit_code == 1 and "has no open request" in out.output
