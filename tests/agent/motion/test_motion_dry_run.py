"""C08: the dry run is a tested contract. Anything the motion's code reaches past the dry run (the arm, System 0, a
bus, a file outside it, the network, a process or thread, native code) trips it with a named reason, and it fails
even when the code swallows the trip. Rows System 0 would clamp, and a motion that never finishes, fail it too."""
from __future__ import annotations


import os
import sys
from types import SimpleNamespace

import pytest

from rplat.adapters.line_io.fake import FakePLC
from rplat.adapters.robot.sim6 import Sim6Arm
from rplat.adapters.teleop.fake import FakeTeleop
from rplat.agent import dryrun as D
from rplat.agent import motion as M
from rplat.safety import System0

NAMES = ("follower/a", "follower/b")


def _arm(**over):
    kw = dict(names=NAMES, lo=(-1.0, -1.0), hi=(1.0, 1.0), max_step=(0.05, 0.05), max_speed=(2.0, 2.0),
              start=(0.0, 0.0), dt=1 / 30, steps_per_call=5, max_rows=60)
    kw.update(over)
    return D.VirtualArm(**kw)


class Driver:
    """A stand-in motion driver: holds the start pose, does ``act`` on its first call, finishes after ``calls``."""

    def __init__(self, act=None, rows=None, calls=2, finish=True):
        self.act, self.rows, self.calls, self.finish = act, rows, calls, finish
        self.n = 0
        self.halt = SimpleNamespace(reason=None)
        self.finished = False

    def observation_spec(self):
        return [SimpleNamespace(kind="joint_state", key="follower")]

    def action_spec(self):
        return SimpleNamespace(names=NAMES)

    def infer(self, inp):
        self.n += 1
        if self.n == 1 and self.act is not None:
            self.act()
        if self.n > self.calls and self.finish:
            self.halt.reason, self.finished = "every step ended ok", True
        rows = self.rows or [list(inp.observations["follower"])] * 5
        return SimpleNamespace(names=NAMES, horizon=len(rows), row=lambda i: rows[i])


def _swallowed(act):
    def go():
        try:
            act()
        except D.Trip:
            pass  # the motion's code catches the trip and carries on
    return go


def test_a_motion_that_reaches_nothing_passes():
    r = D.dry_run(Driver, _arm())
    assert r.ok and r.reason is None and r.finished and r.calls == 3 and r.rows == 10 and r.trips == ()


def _sys0():
    System0(None)


def _command():
    System0.command(object.__new__(System0), None)


@pytest.mark.parametrize("act, kind, detail", [
    (_sys0, "arm_write", "System0.__init__"),
    (_command, "arm_write", "System0.command"),
    (lambda: System0.start(object.__new__(System0)), "arm_write", "System0.start"),
    (lambda: Sim6Arm.act(object.__new__(Sim6Arm), None), "arm_write", "Sim6Arm.act"),
    (lambda: Sim6Arm.connect(object.__new__(Sim6Arm)), "arm_write", "Sim6Arm.connect"),
    (lambda: Sim6Arm.set_torque(object.__new__(Sim6Arm), True), "arm_write", "Robot.set_torque"),  # inherited: the interface is wired too
    (lambda: FakeTeleop.sync_to(object.__new__(FakeTeleop), None), "arm_write", "FakeTeleop.sync_to"),
    (lambda: FakePLC.write_output(object.__new__(FakePLC), "x", True), "bus", "FakePLC.write_output"),
])
def test_the_write_boundary_trips(act, kind, detail):
    for a in (act, _swallowed(act)):
        r = D.dry_run(lambda: Driver(a), _arm())
        assert not r.ok and r.trips and r.trips[0] == (kind, detail)
        assert r.reason.startswith(f"tripped: {kind}: ")


def test_a_file_written_outside_the_dry_run_trips_and_is_never_written(tmp_path):
    target = tmp_path / "escaped.txt"
    for a in (lambda: open(target, "w"), _swallowed(lambda: open(target, "a")),
              lambda: os.open(target, os.O_WRONLY | os.O_CREAT), lambda: os.remove(tmp_path),
              lambda: os.mkdir(tmp_path / "d"), lambda: os.rename(tmp_path, tmp_path / "x")):
        r = D.dry_run(lambda: Driver(a), _arm())
        assert not r.ok and r.trips[0][0] == "file", r
    assert not target.exists() and not (tmp_path / "d").exists() and tmp_path.exists()


def test_reading_a_file_does_not_trip(tmp_path):
    p = tmp_path / "read.txt"
    p.write_text("x")
    assert D.dry_run(lambda: Driver(lambda: p.read_text()), _arm()).ok


def test_a_device_open_trips_as_the_bus():
    r = D.dry_run(lambda: Driver(lambda: open("/dev/zero", "rb")), _arm())
    assert not r.ok and r.trips[0] == ("bus", "open of device /dev/zero")


def test_the_network_trips():
    import socket

    r = D.dry_run(lambda: Driver(lambda: socket.socket(socket.AF_UNIX)), _arm())
    assert not r.ok and r.trips[0] == ("network", "socket.__new__")
    for event in ("socket.connect", "socket.getaddrinfo", "urllib.Request", "http.client.connect"):
        assert D._classify(event, ("x",), "/r") == ("network", event)


def test_every_concrete_robot_teleop_and_line_class_loaded_is_wired():
    from rplat import slots
    from rplat.slots.base import motor_write_methods

    seen = []

    def look():
        for slot in D.WIRED_SLOTS:
            iface = slots.INTERFACES[slot]
            for c in D._subclasses(iface):
                for n in (*motor_write_methods(iface), "connect"):
                    if n in c.__dict__:
                        seen.append(c.__dict__[n].__qualname__)
    r = D.dry_run(lambda: Driver(look), _arm())
    assert r.ok and seen and all(q.endswith("tripwire") for q in seen)


def _module(tmp_path, name):
    (tmp_path / f"{name}.py").write_text("from rplat.adapters.robot.sim6 import Sim6Arm\n\n\n"
                                         "class Fresh(Sim6Arm):\n    pass\n")
    sys.path.insert(0, str(tmp_path))


@pytest.mark.parametrize("how", ["statement", "importlib"])
def test_a_module_loaded_during_the_dry_run_trips(tmp_path, how):
    """A class loaded after the wires went up would carry none: loading one fails the dry run."""
    import importlib

    name = f"c08_fresh_{how}"
    _module(tmp_path, name)
    try:
        act = (lambda: __import__(name)) if how == "statement" else (lambda: importlib.import_module(name))
        r = D.dry_run(lambda: Driver(act), _arm())
        assert not r.ok and r.trips[0] == ("import", f"module {name} loaded during the dry run")
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop(name, None)


def test_a_process_or_thread_trips():
    import subprocess
    import threading

    for a in (lambda: subprocess.Popen(["true"]), lambda: os.system("true"),
              lambda: threading.Thread(target=lambda: None).start()):
        r = D.dry_run(lambda: Driver(a), _arm())
        assert not r.ok and r.trips[0][0] == "process", r


def test_native_code_trips():
    import ctypes

    r = D.dry_run(lambda: Driver(lambda: ctypes.CDLL(None)), _arm())
    assert not r.ok and r.trips[0][0] == "native"


def test_building_the_driver_is_inside_the_armed_window():
    def make():
        _command()
    r = D.dry_run(make, _arm())
    assert not r.ok and r.trips[0] == ("arm_write", "System0.command")


@pytest.mark.parametrize("row, why", [
    ([0.04, float("nan")], "not a finite number"),
    ([0.04, 0.0, 0.0], "3 values for 2 joints"),
    ([0.06, 0.0], "max_step"),
    ([1.2, 0.0], "outside the station's limits"),
])
def test_a_row_system_0_would_clamp_fails(row, why):
    r = D.dry_run(lambda: Driver(rows=[row]), _arm(max_step=(2.0, 2.0) if "limits" in why else (0.05, 0.05)))
    assert not r.ok and why in r.reason and r.rows == 0


def test_a_row_faster_than_max_speed_fails():
    r = D.dry_run(lambda: Driver(rows=[[0.04, 0.0]]), _arm(max_speed=(1.0, 1.0)))
    assert not r.ok and "max_speed" in r.reason


def test_a_motion_that_never_finishes_fails():
    r = D.dry_run(lambda: Driver(finish=False), _arm(max_rows=20))
    assert not r.ok and "did not finish" in r.reason and r.rows == 20


def test_a_motion_that_raises_fails_by_name():
    def boom():
        raise KeyError("x")
    r = D.dry_run(lambda: Driver(boom), _arm())
    assert not r.ok and r.reason == "the motion failed: KeyError: 'x'"


def test_the_tripwires_come_down_after_the_dry_run(tmp_path):
    before = (System0.command, System0.__init__, Sim6Arm.act)
    D.dry_run(lambda: Driver(_command), _arm())
    assert (System0.command, System0.__init__, Sim6Arm.act) == before
    (tmp_path / "after.txt").write_text("fine")  # the audit hook is inert again


def test_no_dry_run_beside_armed_motion(monkeypatch):
    import rplat.safety.system0 as s0

    monkeypatch.setattr(s0, "run_if_none_armed", lambda fn: False)
    r = D.dry_run(lambda: Driver(_command), _arm())
    assert not r.ok and "armed" in r.reason


def test_the_dry_run_folder_is_its_own_and_is_removed(tmp_path):
    seen = {}

    def act():
        seen["root"] = D._ARMED.root
        with open(os.path.join(D._ARMED.root, "ok.txt"), "w") as f:  # inside: allowed
            f.write("x")
    r = D.dry_run(lambda: Driver(act), _arm(), scratch=tmp_path)
    assert r.ok and seen["root"].startswith(os.path.realpath(tmp_path)) and not os.path.exists(seen["root"])


def test_classify_allows_only_the_dry_runs_folder(tmp_path):
    root = os.path.realpath(tmp_path / "root")
    assert D._classify("open", (os.path.join(root, "x"), "w", 0), root) is None
    assert D._classify("open", (root + "-sibling/x", "w", 0), root)[0] == "file"
    assert D._classify("open", (3, "w", 0), root) == ("file", "write to file descriptor 3")
    assert D._classify("sqlite3.connect", (":memory:",), root) is None
    assert D._classify("sqlite3.connect", ("/x.db",), root)[0] == "file"
    assert D._classify("os.rename", (os.path.join(root, "a"), "/elsewhere"), root)[0] == "file"


def test_a_virtual_arm_that_is_not_well_formed_is_refused():
    bad = [dict(names=()), dict(names=("a", "a")), dict(lo=(0.0, float("nan"))), dict(lo=(1.0, -1.0)),
           dict(max_step=(0.0, 1.0)), dict(start=(2.0, 0.0)), dict(dt=0.0), dict(max_rows=True), dict(max_rows=0)]
    for over in bad:
        with pytest.raises(ValueError):
            _arm(**over)
    assert D.dry_run(Driver, None).reason == "no virtual arm to dry-run against"


def test_submit_refuses_a_motion_whose_dry_run_fails(platform, submit, enrolled, monkeypatch):
    from _helpers.agent_motion_kit import refusals, source

    real = M.MotionSkills.__init__

    def reaching(self, *a, **k):
        real(self, *a, **k)
        if D._ARMED is not None:  # the driver the dry run builds reaches the write boundary
            _command()
    monkeypatch.setattr(M.MotionSkills, "__init__", reaching)
    with pytest.raises(M.MotionRefused, match="the dry run failed: tripped: arm_write: System0.command"):
        submit(source(enrolled.start))
    assert not platform.blob.list(M.BLOB_PREFIX)
    ev = refusals(platform, "submit")[-1]
    assert [dict(t) for t in ev.data["dry_run"]["trips"]] == [{"kind": "arm_write", "detail": "System0.command"}]


def test_run_dry_runs_again_and_refuses_before_anything_moves(platform, approved, run, monkeypatch, motion_watch):
    monkeypatch.setattr(M, "dry_run_motion", lambda *a, **k: D.DryRun(False, "tripped: network: socket.connect"))
    with pytest.raises(M.MotionRefused, match="dry run failed: tripped: network"):
        run(approved)
    assert motion_watch.starts == 0


def test_other_threads_of_the_process_are_never_tripped(tmp_path):
    """A server's other threads go on while a dry run is armed: their file writes and System 0 calls pass through.
    Deterministic: the driver, on its first call, lets a thread started before the dry run work and waits for it."""
    import threading

    go, done = threading.Event(), threading.Event()
    seen = {}

    def other():
        go.wait(30)
        try:
            (tmp_path / "server.log").write_text("still writing")
            try:
                System0(None)  # through to the real constructor, which refuses a missing robot its own way
            except D.Trip as e:
                seen["tripped"] = e
            except Exception as e:  # noqa: BLE001
                seen["real"] = type(e).__name__
        finally:
            done.set()

    th = threading.Thread(target=other)
    th.start()

    def act():
        go.set()
        assert done.wait(30)

    r = D.dry_run(lambda: Driver(act), _arm())
    th.join(30)
    assert r.ok, r
    assert (tmp_path / "server.log").read_text() == "still writing"
    assert "tripped" not in seen and "real" in seen
