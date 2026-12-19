"""C03 changeover: a checklist for moving a station to a new task; a skipped step blocks."""

import threading

import pytest

from rplat.adapters.meta.sqlite import SQLiteStore
from rplat.fleet import changeover as c
from rplat.schema import CheckException, Event, Station, Task
from rplat.schema.ids import new_id

WS = "ws_000000000000000a"
BY = new_id("mem")
OTHER = new_id("mem")
STEPS = [s.name for s in c.CHECKLIST]


@pytest.fixture
def world(tmp_path):
    meta = SQLiteStore(str(tmp_path / "meta.sqlite"))
    st = meta.put(Station(workspace_id=WS, name="sim6"))
    a = meta.put(Task(workspace_id=WS, key="task_a", name="a", success_criteria="a done"))
    b = meta.put(Task(workspace_id=WS, key="task_b", name="b", success_criteria="b done"))
    return meta, st.id, a.id, b.id


def walk(meta, sid, upto=None):
    for name in STEPS[:upto]:
        c.mark_done(meta, WS, sid, name, BY)


def test_a_changeover_walks_its_steps_in_order_and_finishes(world):
    meta, sid, a, b = world
    co = c.start(meta, WS, sid, b, BY)
    assert co.state == "open" and co.to_task_id == b and co.from_task_id is None
    assert [s.name for s in co.steps] == STEPS and co.pending() == STEPS
    walk(meta, sid)
    done = c.finish(meta, WS, sid, OTHER)
    assert done.state == "finished" and done.ended_by == OTHER and done.blockers() == []
    assert [h["step"] for h in done.history] == STEPS and all(h["by"] == BY for h in done.history)
    # the next changeover knows where the station came from
    nxt = c.start(meta, WS, sid, a, BY)
    assert nxt.from_task_id == b


def test_a_skipped_step_blocks_the_finish_and_is_a_record_with_who_and_why(world):
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    c.mark_done(meta, WS, sid, STEPS[0], BY)
    co = c.skip(meta, WS, sid, STEPS[1], OTHER, "fixture stuck")
    walk_rest = STEPS[2:]
    for name in walk_rest:  # later steps may go on: the skipped one counts as passed for the order
        co = c.mark_done(meta, WS, sid, name, BY)
    assert co.skipped() == [STEPS[1]] and co.pending() == []
    with pytest.raises(c.ChangeoverRefused, match=f"skipped steps block it: {STEPS[1]}"):
        c.finish(meta, WS, sid, BY)
    assert c.current(meta, WS, sid).state == "open"  # the refusal wrote nothing
    exc = meta.get(CheckException, co.exception_ids[0])
    assert (exc.check, exc.skipped_by, exc.reason, exc.station_id) == (
        f"changeover:{STEPS[1]}",
        OTHER,
        "fixture stuck",
        sid,
    )
    assert exc.excludes_from_clean_comparisons
    # the line may not run either
    assert "skipped steps block it" in c.gate_problems(meta, WS, sid, b)[0]
    # doing the skipped step lifts the block; the skip stays on record
    c.mark_done(meta, WS, sid, STEPS[1], BY)
    done = c.finish(meta, WS, sid, BY)
    assert done.state == "finished" and done.exception_ids == [exc.id]
    assert [h["state"] for h in done.history if h["step"] == STEPS[1]] == ["skipped", "done"]
    assert c.gate_problems(meta, WS, sid, b) == []


def test_pending_steps_block_the_finish(world):
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    walk(meta, sid, 2)
    with pytest.raises(c.ChangeoverRefused, match="steps not done: " + ", ".join(STEPS[2:])):
        c.finish(meta, WS, sid, BY)


def test_steps_go_in_order(world):
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    with pytest.raises(c.ChangeoverRefused, match=f"comes after {STEPS[0]}"):
        c.mark_done(meta, WS, sid, STEPS[1], BY)
    with pytest.raises(c.ChangeoverRefused, match=f"comes after {STEPS[0]}"):
        c.skip(meta, WS, sid, STEPS[2], BY, "later")
    c.mark_done(meta, WS, sid, STEPS[0], BY)
    with pytest.raises(c.ChangeoverRefused, match="already done"):
        c.mark_done(meta, WS, sid, STEPS[0], BY)
    with pytest.raises(c.ChangeoverRefused, match="already done"):
        c.skip(meta, WS, sid, STEPS[0], BY, "oops")
    with pytest.raises(c.ChangeoverRefused, match="has no step 'nope'"):
        c.mark_done(meta, WS, sid, "nope", BY)


@pytest.mark.parametrize("by", [None, "", "alice", "sta_0000000000000000", "mem_0000000000000000x"])
def test_who_must_be_a_member_id(world, by):
    meta, sid, a, b = world
    with pytest.raises(c.ChangeoverRefused, match="member id"):
        c.start(meta, WS, sid, b, by)
    assert c.current(meta, WS, sid) is None


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_a_skip_or_cancel_needs_a_reason(world, reason):
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    with pytest.raises(c.ChangeoverRefused, match="reason"):
        c.skip(meta, WS, sid, STEPS[0], BY, reason)
    with pytest.raises(c.ChangeoverRefused, match="reason"):
        c.cancel(meta, WS, sid, BY, reason)
    assert meta.all(CheckException) == []


def test_unknown_or_foreign_task_is_refused(world):
    meta, sid, a, b = world
    foreign = meta.put(Task(workspace_id="ws_000000000000000b", key="x", name="x", success_criteria="x"))
    for t in (new_id("task"), foreign.id, "task_a"):
        with pytest.raises(c.ChangeoverRefused, match="not a task in workspace"):
            c.start(meta, WS, sid, t, BY)
    assert c.resolve_task(meta, WS, "task_b") == b and c.resolve_task(meta, WS, a) == a
    with pytest.raises(c.ChangeoverRefused, match="no task"):
        c.resolve_task(meta, WS, "nope")
    with pytest.raises(c.ChangeoverRefused):
        c.resolve_task(meta, WS, foreign.id)


def test_one_open_changeover_per_station(world):
    meta, sid, a, b = world
    first = c.start(meta, WS, sid, b, BY)
    with pytest.raises(c.ChangeoverRefused, match=f"{first.id} is still open"):
        c.start(meta, WS, sid, a, BY)


def test_nothing_to_do_without_an_open_changeover(world):
    meta, sid, a, b = world
    for call in (
        lambda: c.mark_done(meta, WS, sid, STEPS[0], BY),
        lambda: c.finish(meta, WS, sid, BY),
        lambda: c.skip(meta, WS, sid, STEPS[0], BY, "x"),
        lambda: c.cancel(meta, WS, sid, BY, "x"),
    ):
        with pytest.raises(c.ChangeoverRefused, match="no open changeover"):
            call()


def test_the_gate(world):
    meta, sid, a, b = world
    assert c.gate_problems(meta, WS, sid, a) == []  # never changed over: no gate
    c.start(meta, WS, sid, b, BY)
    assert "is open" in c.gate_problems(meta, WS, sid, b)[0]
    c.cancel(meta, WS, sid, BY, "wrong fixture")
    assert "was cancelled" in c.gate_problems(meta, WS, sid, b)[0]  # half changed: blocked
    c.start(meta, WS, sid, b, BY)
    walk(meta, sid)
    c.finish(meta, WS, sid, BY)
    assert c.gate_problems(meta, WS, sid, b) == []
    assert f"changed over to task {b}" in c.gate_problems(meta, WS, sid, a)[0]
    assert c.gate_problems(meta, WS, sid, None) != []  # no task known: refused


def test_a_broken_record_blocks_and_is_never_skipped(world):
    meta, sid, a, b = world
    co = c.start(meta, WS, sid, b, BY)
    walk(meta, sid)
    c.finish(meta, WS, sid, BY)
    # an event out of sequence (a lost or duplicated write)
    meta.put(
        Event(
            workspace_id=WS,
            station_id=sid,
            type=c.STEP,
            data={"changeover_id": co.id, "seq": 99, "step": STEPS[0], "state": "done", "by": BY},
        )
    )
    assert "record is broken" in c.gate_problems(meta, WS, sid, b)[0]
    with pytest.raises(c.ChangeoverRefused, match="record is broken"):
        c.current(meta, WS, sid)


def test_an_event_for_an_unknown_changeover_blocks(world):
    meta, sid, a, b = world
    meta.put(
        Event(
            workspace_id=WS,
            station_id=sid,
            type=c.FINISHED,
            data={"changeover_id": new_id("ev"), "seq": 1, "by": BY, "station_seq": 0},
        )
    )
    assert "has no start" in c.gate_problems(meta, WS, sid, b)[0]


@pytest.mark.parametrize("nums", [[0, 0], [0, 2], [1, 2], [0, None], [0, "1"], [0, True]])
def test_station_event_numbers_with_a_gap_or_a_repeat_block(world, nums):
    meta, sid, a, b = world
    co = c.start(meta, WS, sid, b, BY)
    first = c.history(meta, WS, sid)
    assert first and first[0].id == co.id
    ev = meta.get(Event, co.id)
    meta.put(ev.model_copy(update={"data": {**dict(ev.data), "station_seq": nums[0]}}))
    meta.put(
        Event(
            workspace_id=WS,
            station_id=sid,
            type=c.STEP,
            data={
                "changeover_id": co.id,
                "seq": 1,
                "step": STEPS[0],
                "state": "done",
                "by": BY,
                "station_seq": nums[1],
            },
        )
    )
    assert "record is broken" in c.gate_problems(meta, WS, sid, b)[0]


def test_events_are_read_in_the_order_written_not_store_time(world, monkeypatch):
    """Store time can tie or step back (a clock set back, two writes in one tick): the fold must not care."""
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    walk(meta, sid)
    c.finish(meta, WS, sid, BY)
    c.start(meta, WS, sid, a, BY)
    find = meta.find
    monkeypatch.setattr(meta, "find", lambda cls, **w: list(reversed(find(cls, **w))))
    h = c.history(meta, WS, sid)
    assert [co.state for co in h] == ["finished", "open"] and h[-1].to_task_id == a and h[-1].from_task_id == b
    assert c.mark_done(meta, WS, sid, STEPS[0], BY).step_state[STEPS[0]] == "done"


def test_another_workspace_is_not_seen(world):
    meta, sid, a, b = world
    c.start(meta, WS, sid, b, BY)
    assert c.current(meta, "ws_000000000000000b", sid) is None


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"name": "a"}],
        [{"name": "A b", "asks": "x"}],
        [{"name": "a", "asks": " "}],
        [{"name": "a", "asks": "x"}, {"name": "a", "asks": "y"}],
        "a",
    ],
)
def test_a_bad_checklist_is_refused(world, bad):
    meta, sid, a, b = world
    with pytest.raises(c.ChangeoverRefused):
        c.start(meta, WS, sid, b, BY, bad)
    assert c.current(meta, WS, sid) is None


def test_a_custom_checklist_is_kept_with_the_changeover(world, tmp_path):
    meta, sid, a, b = world
    f = tmp_path / "steps.yaml"
    f.write_text("- {name: purge, asks: Purge the old part.}\n- {name: load, asks: Load the new program.}\n")
    co = c.start(meta, WS, sid, b, BY, c.load_checklist(f))
    assert [s.name for s in co.steps] == ["purge", "load"]
    c.mark_done(meta, WS, sid, "purge", BY)
    c.mark_done(meta, WS, sid, "load", BY)
    assert c.finish(meta, WS, sid, BY).state == "finished"


# ---------------------------------------------------------------- check then act, under one lock


class _Held:
    """A lock that knows whether it is held, around a real one."""

    def __init__(self):
        self._lock = threading.Lock()
        self.held = False

    def __enter__(self):
        self._lock.acquire()
        self.held = True
        return self

    def __exit__(self, *exc):
        self.held = False
        self._lock.release()


class _Guarded:
    """The meta store, asserting every changeover write happens with the lock held, and pausing one thread's first
    read under it so another thread can try to act in between."""

    def __init__(self, meta, lock):
        self._meta, self._lock = meta, lock
        self.pause_thread: str | None = None
        self.pause_unlocked: str | None = None
        self.paused, self.go = threading.Event(), threading.Event()
        self.puts_unlocked = 0

    def __getattr__(self, name):
        return getattr(self._meta, name)

    def find(self, cls, **where):
        me = threading.current_thread().name
        if me == self.pause_unlocked and not self._lock.held:  # a read after the lock was let go: B acts first
            self.pause_unlocked = None
            self.paused.set()
            assert self.go.wait(10)
        out = self._meta.find(cls, **where)
        if me == self.pause_thread and self._lock.held:
            self.pause_thread = None
            self.paused.set()
            assert self.go.wait(10)
        return out

    def put(self, record):
        if not self._lock.held:
            self.puts_unlocked += 1
        return self._meta.put(record)


@pytest.mark.parametrize("second", ["skip", "finish", "start"])
def test_two_people_at_once_cannot_both_act_on_one_state(world, second):
    """Deterministic interleaving: person A's finish has read the state under the lock and is paused there; person B
    acts meanwhile. B waits for the lock, then reads A's result, so B's check never acts on a stale state."""
    meta, sid, a, b = world
    lock = _Held()
    g = _Guarded(meta, lock)
    c.start(g, WS, sid, b, BY, lock=lock)
    walk(g, sid)
    g.puts_unlocked = 0  # the walk above passes no lock; from here every write must be under it
    g.pause_thread = "A"
    results: dict[str, object] = {}

    def run(name, fn):
        try:
            results[name] = fn()
        except c.ChangeoverRefused as e:
            results[name] = e

    calls = {
        "skip": lambda: c.skip(g, WS, sid, STEPS[0], OTHER, "late", lock=lock),
        "finish": lambda: c.finish(g, WS, sid, OTHER, lock=lock),
        "start": lambda: c.start(g, WS, sid, a, OTHER, lock=lock),
    }
    ta = threading.Thread(target=run, name="A", args=("A", lambda: c.finish(g, WS, sid, BY, lock=lock)))
    tb = threading.Thread(target=run, name="B", args=("B", calls[second]))
    ta.start()
    assert g.paused.wait(10)
    tb.start()
    tb.join(0.2)
    assert tb.is_alive()  # B waits for the lock A holds across its check and its write
    g.go.set()
    ta.join(10)
    tb.join(10)
    assert getattr(results["A"], "state", None) == "finished"
    if second == "start":
        assert getattr(results["B"], "state", None) == "open"  # after A's finish, a new one may start
    else:
        assert isinstance(results["B"], c.ChangeoverRefused) and "no open changeover" in str(results["B"])
    assert g.puts_unlocked == 0
    assert meta.all(CheckException) == []


@pytest.mark.parametrize(
    "first,second", [("finish", "start"), ("cancel", "start"), ("done", "cancel"), ("skip", "cancel")]
)
def test_the_result_is_the_changeover_this_call_changed(world, first, second):
    """Deterministic interleaving: B acts right after A lets the lock go. A's result is still the changeover A changed
    (read back under the lock), never B's new one, and A never reports a refusal for a write that landed."""
    meta, sid, a, b = world
    lock = _Held()
    g = _Guarded(meta, lock)
    co = c.start(g, WS, sid, b, BY, lock=lock)
    if first == "finish":
        walk(g, sid)
    ops = {
        "finish": lambda: c.finish(g, WS, sid, BY, lock=lock),
        "cancel": lambda: c.cancel(g, WS, sid, BY, "wrong part", lock=lock),
        "done": lambda: c.mark_done(g, WS, sid, STEPS[0], BY, lock=lock),
        "skip": lambda: c.skip(g, WS, sid, STEPS[0], BY, "jammed", lock=lock),
        "start": lambda: c.start(g, WS, sid, a, OTHER, lock=lock),
    }
    results: dict[str, object] = {}

    def run():
        try:
            results["A"] = ops[first]()
        except c.ChangeoverRefused as e:
            results["A"] = e

    g.pause_unlocked = "A"
    ta = threading.Thread(target=run, name="A")
    ta.start()
    while not g.paused.is_set() and ta.is_alive():
        ta.join(0.01)
    results["B"] = ops[second]()  # in the window, if A has one
    g.go.set()
    ta.join(10)
    got = results["A"]
    assert isinstance(got, c.Changeover), got
    assert got.id == co.id and got.to_task_id == b
    want = {"finish": "finished", "cancel": "cancelled", "done": "cancelled", "skip": "cancelled"}[first]
    assert c.history(meta, WS, sid)[0].state == want
    assert got.state == {"finish": "finished", "cancel": "cancelled"}.get(first, "open")
    if first in ("done", "skip"):
        assert got.step_state[STEPS[0]] == ("done" if first == "done" else "skipped")
