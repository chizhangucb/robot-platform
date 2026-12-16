"""C03 a station that waits for the line: cycle start in, one episode, done out, on a simulated station."""
import threading

import pytest

from rplat import slots
from rplat.adapters.line_io._modbus_server import LocalModbusServer, ModbusStore
from rplat.adapters.line_io.modbus import TEST_SIGNALS, ModbusLine
from rplat.fleet import changeover as c
from rplat.fleet.line import SIGNAL_EVENT, LineCycle, SimulatedLine, run_line_session
from rplat.platform import Platform
from rplat.safety import reset_stations
from rplat.schema import Event, Task
from rplat.schema.ids import new_id
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import run_sim_session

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
        r.session.station_id}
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
        r = run_sim_session(p, SimWiring(control_hz=50.0), episodes=1, workspace_id=WS, policy_name="scripted",
                            episode_s=0.4, allow_fakes=True, line_cycle=lc)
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
        r = run_sim_session(Platform.ephemeral(tmp_path / "home"), SimWiring(control_hz=50.0), episodes=1,
                            workspace_id=WS, policy_name="scripted", episode_s=0.4, allow_fakes=True, line_cycle=lc)
    finally:
        line.disconnect()
        srv.stop()
        t.join(5)
    assert lc.cycles == 1 and r.stopped and "start token" in r.stopped
    assert all(e.end_reason != "finished" for e in r.episodes)
    assert store.get("co", 0) == 0 and store.get("hr", 0) == 0  # done and count never written
