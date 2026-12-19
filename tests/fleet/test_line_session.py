"""C03 a station that waits for the line: cycle start in, one episode, done out, on a simulated station."""

import threading

import pytest

from rplat import slots
from rplat.adapters.line_io._modbus_server import LocalModbusServer, ModbusStore
from rplat.adapters.line_io.modbus import TEST_SIGNALS, ModbusLine
from rplat.fleet import changeover as c
from rplat.fleet.line import COUNT_MAX, SIGNAL_EVENT, LineCycle, SimulatedLine, run_line_session
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import Event, Task
from rplat.schema.ids import new_id
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station import loop as loop_mod
from rplat.station.loop import SessionInterrupted, run_sim_session

WS = snap.LOCAL_WORKSPACE_ID
BY = new_id("mem")


@pytest.fixture(autouse=True)
def _stations():
    reset_stations()
    yield
    reset_stations()


def go(p, line, cycles=2, **kw):
    kw = {"wait_s": 20.0, "allow_fakes": True, "simulate": True, "episode_s": 0.4, **kw}
    return run_line_session(p, SimWiring(control_hz=50.0), line, cycles=cycles, workspace_id=WS, **kw)


def kinds(log, cycle):
    out = []
    for e in log:
        if e["cycle"] == cycle:
            out.append(e["kind"] if e["kind"] != "signal" else f"{e['signal']}={e['value']}")
    return out


def test_fake_plc_raises_cycle_start_the_station_runs_and_raises_done(tmp_path):
    """The live proof as a test: both signals logged with times, every cycle one finished episode."""
    p = Platform.ephemeral(tmp_path / "home")
    plc = slots.create("line_io", "fake")
    r = go(p, plc)
    assert r.cycles == 2 and r.ended is None and r.line_error is None and r.session.stopped is None
    assert [e.end_reason for e in r.session.episodes] == ["finished", "finished"]
    for n in (1, 2):
        assert kinds(r.log, n) == ["cycle_start=True", "motion_started", "done=False", "count=" + str(n), "done=True"]
    starts = [e for e in r.log if e.get("signal") == "cycle_start"]
    dones = [e for e in r.log if e.get("signal") == "done" and e["value"] is True]
    assert len(starts) == len(dones) == 2
    for s, d in zip(starts, dones):
        assert 0 < s["t_ns"] < d["t_ns"] and 0 < s["wall_ns"] < d["wall_ns"]
        assert s["session_id"] == d["session_id"] == r.session.session_id
    # stored as meta events on the station, with the session
    stored = p.meta.find(Event, type=SIGNAL_EVENT)
    assert [dict(e.data)["t_ns"] for e in stored] == [e["t_ns"] for e in r.log]
    assert {e.session_id for e in stored} == {r.session.session_id} and {e.station_id for e in stored} == {
        r.session.station_id
    }
    assert len(r.signal_to_motion_ms()) == 2 and all(x > 0 for x in r.signal_to_motion_ms())
    assert r.session.file_state == "sealed and indexed"


def test_an_open_changeover_blocks_before_anything_moves(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    sid = snap.ensure_station(p.meta, "sim6", WS).id
    t = p.meta.put(Task(workspace_id=WS, key="other", name="other", success_criteria="x"))
    c.start(p.meta, WS, sid, t.id, BY)
    plc = slots.create("line_io", "fake")
    with pytest.raises(c.ChangeoverRefused, match="is open"):
        go(p, plc)
    assert not plc.connected and not (tmp_path / "home" / "sessions").exists()


def test_a_changeover_to_another_task_stops_the_station_at_the_first_start(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    sid = snap.ensure_station(p.meta, "sim6", WS).id
    t = p.meta.put(Task(workspace_id=WS, key="other", name="other", success_criteria="x"))
    c.start(p.meta, WS, sid, t.id, BY)
    for s in c.CHECKLIST:
        c.mark_done(p.meta, WS, sid, s.name, BY)
    c.finish(p.meta, WS, sid, BY)
    r = go(p, slots.create("line_io", "fake"), cycles=1)
    assert r.cycles == 0 and r.session.episodes == []
    assert r.ended.startswith("changeover gate: the station was changed over to task " + t.id)


def test_after_the_right_changeover_the_station_runs(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    from rplat.station.loop import ensure_task

    task = ensure_task(p.meta, WS)
    sid = snap.ensure_station(p.meta, "sim6", WS).id
    c.start(p.meta, WS, sid, task.id, BY)
    for s in c.CHECKLIST:
        c.mark_done(p.meta, WS, sid, s.name, BY)
    c.finish(p.meta, WS, sid, BY)
    r = go(p, slots.create("line_io", "fake"), cycles=1)
    assert r.cycles == 1 and r.ended is None and r.session.episodes[0].end_reason == "finished"


class _DoneFails(LineCycle):
    """The line drops off the bus right after the last tick: the count read and done write fail."""

    def finished(self):
        self.line.disconnect()
        super().finished()


def test_a_failed_line_step_holds_the_station_and_raises_no_done(tmp_path):
    p = Platform.ephemeral(tmp_path / "home")
    plc = slots.create("line_io", "fake")
    plc.connect()
    lc = _DoneFails(plc, 20.0)
    sim = SimulatedLine(plc, 1, ready=lc.ready, timeout_s=20).start()
    try:
        r = run_sim_session(
            p,
            SimWiring(control_hz=50.0),
            episodes=1,
            workspace_id=WS,
            policy_name="scripted",
            episode_s=0.4,
            allow_fakes=True,
            line_cycle=lc,
        )
    finally:
        sim.stop()
    assert r.stopped.startswith("LineFault: reading count failed: RuntimeError: line I/O is not connected")
    assert r.episodes == [] or r.episodes[0].end_reason != "finished"
    assert lc.s0.latched  # held: latch set, nothing more sent
    assert not any(e.get("signal") == "done" and e["value"] is True for e in lc.log)
    assert r.file_state == "sealed and indexed"  # the session is still sealed and indexed


@pytest.mark.parametrize("name", ["modbus_testserver", "opcua_testserver"])
@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_same_cycle_over_a_local_test_server(tmp_path, name):
    cls = slots.adapters("line_io")[name]
    ok, why = cls.available()
    if not ok:
        pytest.skip(f"line_io:{name} skipped: {why}")
    p = Platform.ephemeral(tmp_path / "home")
    line = slots.create("line_io", name)
    r = go(p, line, cycles=1)
    assert r.cycles == 1 and r.ended is None and r.session.episodes[0].end_reason == "finished"
    assert kinds(r.log, 1) == ["cycle_start=True", "motion_started", "done=False", "count=1", "done=True"]


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_a_real_line_needs_a_persons_start_even_on_a_simulated_station(tmp_path):
    """A real PLC's outputs move conveyors: System 0 asks a start token before any write (ADR 0005)."""
    store = ModbusStore({"di": {0, 1}, "co": {0, 1}, "hr": {0}})
    srv = LocalModbusServer(store).start()
    line = ModbusLine("127.0.0.1", port=srv.port, signals=TEST_SIGNALS)
    assert not slots.is_fake(line)
    store.set("di", 0, 1)  # part present
    line.connect()
    lc = LineCycle(line, 20.0)

    def the_line():  # raises cycle start once the station waits for it
        if lc.ready.wait(20):
            store.set("di", 1, 1)

    t = threading.Thread(target=the_line, daemon=True)
    t.start()
    try:
        r = run_sim_session(
            Platform.ephemeral(tmp_path / "home"),
            SimWiring(control_hz=50.0),
            episodes=1,
            workspace_id=WS,
            policy_name="scripted",
            episode_s=0.4,
            allow_fakes=True,
            line_cycle=lc,
        )
    finally:
        line.disconnect()
        srv.stop()
        t.join(5)
    assert lc.cycles == 0 and r.stopped and "start token" in r.stopped  # refused: never armed, never answered
    assert all(e.end_reason != "finished" for e in r.episodes)
    assert store.get("co", 0) == 0 and store.get("hr", 0) == 0  # done and count never written


# ------------------------------------------------------------ round 1 (PR 123)


def _other_task(p):
    return p.meta.put(Task(workspace_id=WS, key="other", name="other", success_criteria="x"))


def test_a_changeover_opened_during_the_warm_up_holds_the_episode(tmp_path, monkeypatch):
    """Codex: the gate was read only at the cycle start edge. A changeover opened after it, during the policy
    warm-up, armed and ran the episode with every step pending. The gate is read again under the index lock right
    before System 0 starts: refused with its reason, nothing armed, nothing written to the line."""
    p = Platform.ephemeral(tmp_path / "home")
    sid = snap.ensure_station(p.meta, "sim6", WS).id
    t = _other_task(p)
    warm_up = loop_mod.ControlLoop._warm_up

    def opened_meanwhile(self, index):
        warm_up(self, index)
        c.start(p.meta, WS, sid, t.id, BY)

    monkeypatch.setattr(loop_mod.ControlLoop, "_warm_up", opened_meanwhile)
    plc = slots.create("line_io", "fake")
    seen = {}
    start = loop_mod.ControlLoop.run_episode

    def run_episode(self, *a, **kw):
        seen["s0"] = self.s0
        return start(self, *a, **kw)

    monkeypatch.setattr(loop_mod.ControlLoop, "run_episode", run_episode)
    r = go(p, plc, cycles=1)
    assert r.cycles == 0 and r.session.episodes == []
    assert r.ended.startswith("changeover gate: changeover ") and " is open: steps not done" in r.ended
    assert r.session.stopped.startswith("GateRefused: motion gate refused: changeover gate: changeover ")
    assert not any(e["type"] == "motion_started" for e in seen["s0"].events) and not seen["s0"].latched
    assert not any(e.get("signal") == "done" for e in r.log) and "motion_started" not in [e["kind"] for e in r.log]
    plc.connect()
    assert plc.read("done") is False and plc.read("count") == 0  # nothing written
    stored = [dict(e.data) for e in p.meta.find(Event, type=SIGNAL_EVENT)]
    assert stored[-1]["kind"] == "ended" and stored[-1]["cycle"] == 1
    assert r.session.file_state == loop_mod.FILE_DROPPED  # nothing moved: no file is kept (S3)


def test_a_changeover_opened_mid_episode_runs_that_episode_to_done(tmp_path, monkeypatch):
    """Documented design, kept: once System 0 armed, the episode runs to its done; the next cycle start is held."""
    p = Platform.ephemeral(tmp_path / "home")
    sid = snap.ensure_station(p.meta, "sim6", WS).id
    t = _other_task(p)
    armed = LineCycle.armed

    def opened_meanwhile(self):
        armed(self)
        if self.cycles == 1:
            c.start(p.meta, WS, sid, t.id, BY)

    monkeypatch.setattr(LineCycle, "armed", opened_meanwhile)
    r = go(p, slots.create("line_io", "fake"), cycles=2)
    assert r.cycles == 1 and [e.end_reason for e in r.session.episodes] == ["finished"]
    # the episode ran to its done; the wait for the next start ended at the gate
    assert kinds(r.log, 1) == ["cycle_start=True", "motion_started", "done=False", "count=1", "done=True", "ended"]
    assert r.ended.startswith("changeover gate: changeover ") and r.session.stopped is None
    assert [e for e in r.log if e["kind"] == "motion_started"][0]["gate_to_motion_ms"] >= 0


def test_a_stop_latch_set_while_the_station_waits_is_no_answered_cycle(tmp_path, monkeypatch):
    """Live lane: System 0 refused the start, nothing moved, and the cycle counted as answered."""
    p = Platform.ephemeral(tmp_path / "home")
    wait = LineCycle.wait

    def latched_meanwhile(self, index):
        self.s0.hold("stop button pressed while the station waited")
        return wait(self, index)

    monkeypatch.setattr(LineCycle, "wait", latched_meanwhile)
    r = go(p, slots.create("line_io", "fake"), cycles=1)
    assert r.cycles == 0 and r.session.episodes == [] and "stop latch is set" in r.session.stopped
    refused = [e for e in r.log if e["kind"] == "refused"]
    assert len(refused) == 1 and refused[0]["cycle"] == 1 and "stop latch is set" in refused[0]["why"]
    assert not any(e.get("signal") == "done" for e in r.log)


@pytest.mark.parametrize("how", ["ctrl_c", "index_fails"])
def test_the_line_log_is_stored_whatever_ends_the_run(tmp_path, monkeypatch, how):
    """Codex and the live lane: the log was stored only when the run returned, so a Ctrl-C (or a failed index) lost
    the cycle's cycle_start, motion start and the done=False written to the PLC, though the session was sealed and
    indexed. It is stored on every path out."""
    p = Platform.ephemeral(tmp_path / "home")
    if how == "ctrl_c":
        armed = LineCycle.armed

        def pressed(self):
            armed(self)
            raise KeyboardInterrupt

        monkeypatch.setattr(LineCycle, "armed", pressed)
        with pytest.raises(SessionInterrupted) as got:
            go(p, slots.create("line_io", "fake"), cycles=1)
        assert got.value.result.file_state.startswith("sealed")
    else:

        def broken(platform, path, **kw):
            raise OSError("index disk gone")

        monkeypatch.setattr(loop_mod, "index_session", broken)
        with pytest.raises(OSError, match="index disk gone"):
            go(p, slots.create("line_io", "fake"), cycles=1)
    stored = [dict(e.data) for e in p.meta.find(Event, type=SIGNAL_EVENT)]
    got_kinds = [e["kind"] if e["kind"] != "signal" else f"{e['signal']}={e['value']}" for e in stored]
    assert got_kinds[:3] == ["cycle_start=True", "motion_started", "done=False"]
    if how == "ctrl_c":
        assert got_kinds[-1] == "ended" and stored[-1]["why"] == "interrupted: KeyboardInterrupt"
    else:
        assert got_kinds[3:] == ["count=1", "done=True", "ended"] and "index disk gone" in stored[-1]["why"]
    assert len({e["session_id"] for e in stored}) == 1


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_the_count_wraps_at_the_register_top_over_modbus(tmp_path):
    """Live lane: at 65535 the next cycle wrote 65536 to a 16-bit register, the write failed and a finished episode
    was recorded as a fault. It wraps to 0."""
    cls = slots.adapters("line_io")["modbus_testserver"]
    ok, why = cls.available()
    if not ok:
        pytest.skip(f"line_io:modbus_testserver skipped: {why}")
    line = slots.create("line_io", "modbus_testserver")
    line._store.set("hr", 0, COUNT_MAX)  # the PLC's count register at its top
    r = go(Platform.ephemeral(tmp_path / "home"), line, cycles=2)
    assert r.cycles == 2 and r.ended is None and r.session.stopped is None
    assert [e.end_reason for e in r.session.episodes] == ["finished", "finished"]
    assert [e["value"] for e in r.log if e.get("signal") == "count"] == [0, 1]
    assert line._store.get("hr", 0) == 1


# ------------------------------------------------------------ round 2 (PR 123)


def _sigint():
    import os
    import signal

    os.kill(os.getpid(), signal.SIGINT)


def _stored(p):
    return [dict(e.data) for e in p.meta.find(Event, type=SIGNAL_EVENT)]


def test_a_stop_right_after_system0_armed_counts_the_cycle_the_file_holds(tmp_path, monkeypatch):
    """Codex (blocker): a real SIGINT between System0.start returning and the loop's ``armed`` step gave a sealed
    session with motion_started, a line log with the cycle refused, and 0 cycles. The count follows System 0."""
    import contextlib

    from rplat import stop_signals
    from rplat.data.session import SessionReader

    p = Platform.ephemeral(tmp_path / "home")
    real, seen = LineCycle.arming, {}

    @contextlib.contextmanager
    def arming(self):
        seen["cycle"] = self
        with real(self):
            yield
        seen["armed"] = self.s0.armed
        _sigint()  # right after the lock is let go, before the loop's next step
        threading.Event().wait(0.02)  # the signal lands here, before the loop's ``armed`` step

    monkeypatch.setattr(LineCycle, "arming", arming)
    with stop_signals.as_interrupt(), stop_signals.watching():
        with pytest.raises(SessionInterrupted) as got:
            go(p, slots.create("line_io", "fake"), cycles=1)
    lc, r = seen["cycle"], got.value.result
    assert seen["armed"] is True and r.file_state == "sealed and indexed"
    assert "motion_started" in [e["type"] for e in SessionReader(r.path).events()]
    assert lc.cycles == 1
    stored = _stored(p)
    assert [(e["kind"], e["cycle"]) for e in stored] == [("signal", 1), ("motion_started", 1), ("ended", 1)]
    assert "interrupted: KeyboardInterrupt" in stored[1]["note"] and isinstance(stored[1]["t_motion_ns"], int)


def test_a_line_that_withdrew_its_start_during_the_warm_up_is_not_answered(tmp_path, monkeypatch):
    """Live lane: the line dropped cycle_start while the station got ready; the station armed and ran a whole
    episode for it anyway. It reads the line again under the lock: refused by name, nothing armed or written."""
    p = Platform.ephemeral(tmp_path / "home")
    plc = slots.create("line_io", "fake")
    warm_up, seen = loop_mod.ControlLoop._warm_up, {}

    def withdrawn(self, index):
        warm_up(self, index)
        seen["s0"] = self.s0
        plc.inject("cycle_start", False)  # the line gave up on this cycle

    monkeypatch.setattr(loop_mod.ControlLoop, "_warm_up", withdrawn)
    r = go(p, plc, cycles=1)
    assert r.cycles == 0 and r.session.episodes == []
    assert r.ended == (
        "line: cycle_start reads False right before arming (True at the cycle start): the line "
        "withdrew its start, nothing answered"
    )
    assert r.session.stopped == f"GateRefused: motion gate refused: {r.ended}"
    assert not any(e["type"] == "motion_started" for e in seen["s0"].events) and not seen["s0"].latched
    assert not any(e.get("signal") == "done" for e in r.log)
    plc.connect()
    assert plc.read("done") is False and plc.read("count") == 0


def test_a_stop_while_waiting_for_the_index_lock_ends_the_run_with_the_lock_still_held(tmp_path, monkeypatch):
    """Live lane: the lock wait was one blocking flock and the stop signals are blocked on the main thread, so a
    stopped station could not exit while another process held the index lock. The wait polls: the stop ends it at
    once and nothing arms. Here cycle 1 ran, so the file is kept: it is left sealed for the next run to index, since
    a stopped run waits at most 1 s for the lock to index it."""
    import contextlib
    import threading

    from rplat import stop_signals
    from rplat.data.index import Index
    from rplat.station.loop import FILE_NOT_INDEXED

    p = Platform.ephemeral(tmp_path / "home")
    take, holding, release = threading.Event(), threading.Event(), threading.Event()

    def holder():  # another holder of the index lock (its own open file, as another process would have)
        take.wait(120)
        with Index(tmp_path / "home" / "index").locked():
            holding.set()
            release.wait(60)

    th = threading.Thread(target=holder, daemon=True)
    th.start()
    real, seen = LineCycle.arming, {"n": 0}

    @contextlib.contextmanager
    def arming(self):
        seen["cycle"], seen["n"] = self, seen["n"] + 1
        if seen["n"] == 2:  # cycle 2: another holds the lock, and the stop comes while the station waits for it
            take.set()
            assert holding.wait(30)
            threading.Timer(0.2, _sigint).start()
        with real(self):
            yield

    monkeypatch.setattr(LineCycle, "arming", arming)
    try:
        with stop_signals.as_interrupt(), stop_signals.watching():
            with pytest.raises(SessionInterrupted) as got:
                go(p, slots.create("line_io", "fake"), cycles=2)
        held_at_exit = holding.is_set() and not release.is_set() and th.is_alive()
    finally:
        release.set()
        th.join(10)
    assert held_at_exit  # the run ended while the other holder still had the lock
    r = got.value.result
    assert r.file_state == FILE_NOT_INDEXED and [e.end_reason for e in r.episodes] == ["finished"]
    assert "the index lock was not free within 1 s" in r.stopped
    lc = seen["cycle"]
    assert lc.cycles == 1 and not lc.s0.armed
    assert [e["type"] for e in lc.s0.events].count("motion_started") == 1  # cycle 1's only
    assert [(e["kind"], e["cycle"], e.get("why")) for e in _stored(p) if e["cycle"] == 2] == [
        ("signal", 2, None),
        ("refused", 2, "interrupted: KeyboardInterrupt"),
    ]
    assert _stored(p)[-1]["kind"] == "ended"
    # the next run's catch-up indexes it
    from rplat.data.index import Index as I2

    assert r.session_id not in {x["session_id"] for x in I2(tmp_path / "home" / "index").rows("session")}
    assert r.session_id in loop_mod.index_pending(p)
