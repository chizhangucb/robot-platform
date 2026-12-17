"""Isaac Lab as a second real simulator: the sim6 cell on an NVIDIA RTX GPU, driven from a station on this Mac.

Isaac Lab needs an NVIDIA RTX GPU (RT cores, 16 GiB; A100 and H100 do not qualify), so it runs on a rented GPU or an
on-prem box, inside a small server next to it (``isaac_server``). The station talks to that server over the Isaac
wire (``isaac_server/wire.py``), through an ssh tunnel to a loopback port.

Two adapters here:

- robot ``sim6_isaac`` (``IsaacCellArm``): the sim6 arm whose cell lives on an Isaac server. A station runs the sim6
  task on Isaac Lab with config only: ``robot: sim6_isaac`` in its station config
  (``rplat/assets/stations/sim6-isaac.yaml``) and the server's address in ``RPLAT_ISAAC_SERVER``. Missing, the
  arm refuses to start and names the variable.
- simulator ``isaac_lab`` (``IsaacLabSimulator``): the simulator slot's way to build the same arm, for the twin and
  conformance. It names its hardware (``hardware:nvidia_rtx_gpu``), so on a machine without one its conformance skips
  and says why. CI runs the same arm against the fake server (simulator ``fake_isaac``, MuJoCo behind the wire).

What the station sees. ``IsaacCellArm`` is a ``Sim6Arm``: the same joints, limits, home pose, scripted path and
cameras, read from the same pinned MJCF, so everything a sim6 station does works unchanged. Its local MuJoCo model is a
mirror only: it never steps. Each state the server sends is copied into it (arm, ball, tray) and posed with forward
kinematics, so the cameras draw the cell as Isaac has it. The task judge is the server's, with sim6's rule.

Sim time. One ``act`` is one ``step``: the server advances exactly one control tick and answers with the state. Nothing
moves between steps, so a slow link slows a run and never changes it (run the station in sim time:
``rplat run --sim-time``).

System 0. ``act`` and ``reset_scene`` are the arm's motor writes, as on every robot: only System 0 calls them, and
they are the only methods that send ``step`` or ``reset``. Everything else only reads.

A dropped link. Any failure on the link (closed, timed out, a reply that breaks the wire) marks it lost for good:
the write that met it raises ``IsaacLinkLost`` naming why, so System 0 holds (latch set, nothing more sent) and the
episode ends with that reason; ``observe`` refuses from then on. The server, seeing the station gone, stops stepping
and holds the arm at its last targets (``isaac_server/server.py``). A new connection starts from ``hello``.

What is recorded. The arm's device entry in the station snapshot carries the engine that served it, its version, the
GPU and the scene digest beside the MJCF's pin, so a fake run and an Isaac run never share a snapshot, and a station
enrolled on one is blocked on the other until it is enrolled again.
"""
from __future__ import annotations

import contextlib
import functools
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from rplat.adapters.robot.sim6 import Sim6Arm, Sim6Fault
from rplat.slots import Observation, Robot, Simulator, register

ENV = "RPLAT_ISAAC_SERVER"
STEP_TIMEOUT_S = 10.0  # one step, reset or state; a server that says nothing for this long is a lost link
HELLO_TIMEOUT_S = 300.0  # the server (re)builds the cell at hello: Isaac Lab's first build is slow
LIMIT_TOL = 1e-6  # radians: the server's joint limits must be the station's
SCENE_KEYS = frozenset({"robot", "arm", "control_hz"})


ERRORS = ("IsaacServerError", "IsaacCellFault", "IsaacLinkLost", "IsaacUnavailable")


@functools.lru_cache(maxsize=None)
def _errors() -> Any:
    """The four errors, made on first use: ``IsaacCellFault`` is a ``SafetyError``, and ``rplat.safety`` is too slow to
    import during adapter discovery (its budget is 200 ms). Import them by name from this module as usual.

    - ``IsaacServerError``: the Isaac server refused, or said something the wire does not allow.
    - ``IsaacCellFault`` (a ``SafetyError``): while the arm was in use, the server refused a step or reset, or sent a
      state the station cannot account for (off by a tick, held, breaking the wire). Raised from a motor write, it is
      what System 0 held on, so a run stops on it as on any safety stop, the reason named.
    - ``IsaacLinkLost`` (an ``IsaacCellFault``): the link failed (closed, timed out, broken). Lost for good.
    - ``IsaacUnavailable`` (a ``ValueError``): no usable Isaac server at connect. Nothing moved.
    """
    import types

    from rplat.safety.system0 import SafetyError

    class IsaacServerError(RuntimeError):
        """The Isaac server refused, or said something the wire does not allow. The message names why."""

    class IsaacCellFault(IsaacServerError, SafetyError):
        """While the arm was in use the server refused, or sent a state the station cannot account for."""

    class IsaacLinkLost(IsaacCellFault):
        """The link to the Isaac server failed (closed, timed out, broken). Lost for good: connect again to go on."""

    class IsaacUnavailable(IsaacServerError, ValueError):
        """No usable Isaac server at connect: unreachable, refused, or its cell is not this station's."""

    made = {c.__name__: c for c in (IsaacServerError, IsaacCellFault, IsaacLinkLost, IsaacUnavailable)}
    for c in made.values():
        c.__module__, c.__qualname__ = __name__, c.__name__
    return types.SimpleNamespace(**made)


def __getattr__(name: str) -> Any:
    if name in ERRORS:
        return getattr(_errors(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@functools.lru_cache(maxsize=4)
def _scene_digest(asset_sha256: str) -> str:
    """The twin scene the cell is built from (``rplat.twin.scene.scene_from_sim6``), for this pinned MJCF."""
    from rplat.twin.scene import scene_from_sim6

    return scene_from_sim6().digest()


class _Link:
    """One connection to an Isaac server. Requests are serialised; any failure marks it lost for good."""

    def __init__(self, address: str, timeout_s: float):
        from rplat.adapters.simulator.isaac_server import wire

        self.wire = wire
        self.address = address
        self.timeout_s = timeout_s
        self.lost: str | None = None
        self._seq = 0
        self._lock = threading.Lock()
        try:
            self._sock = wire.connect(address, timeout_s)
        except wire.WireError as e:
            raise _errors().IsaacLinkLost(str(e)) from None

    def request(self, op: str, timeout_s: float | None = None, **fields: Any) -> dict[str, Any]:
        w = self.wire
        with self._lock:
            if self.lost:
                raise _errors().IsaacLinkLost(f"the link to the Isaac server at {self.address} is lost: {self.lost}")
            self._seq += 1
            seq = self._seq
            try:
                self._sock.settimeout(self.timeout_s if timeout_s is None else timeout_s)
                w.send_frame(self._sock, {"wire": w.WIRE_VERSION, "seq": seq, "op": op, **fields})
                reply = w.read_frame(self._sock, f"reply to {op}")
                if reply.get("wire") != w.WIRE_VERSION:
                    raise w.WireError(f"the reply to {op} is wire {reply.get('wire')!r}, this station speaks "
                                      f"{w.WIRE_VERSION}")
                if reply.get("seq") is None and reply.get("ok") is False:  # refused before reading (busy)
                    self._lose(f"{op}: refused: {reply.get('error')}")
                    raise _errors().IsaacServerError(f"the Isaac server refused {op}: {reply.get('error')}")
                if reply.get("seq") != seq:
                    raise w.WireError(f"the reply to {op} answers request {reply.get('seq')!r}, not {seq}")
            except (w.WireError, ValueError) as e:
                self._lose(f"{op}: {e}")
                raise _errors().IsaacLinkLost(f"the link to the Isaac server at {self.address} is lost: {self.lost}") from None
            except BaseException:  # Ctrl-C mid-request: the reply would be read by the next request; drop the link
                if self.lost is None:
                    self._lose(f"{op}: interrupted mid-request")
                raise
            if reply.get("ok") is not True:
                err = reply.get("error")
                raise _errors().IsaacServerError(f"the Isaac server refused {op}: "
                                       f"{err if isinstance(err, str) and err else 'no reason given'}")
            return reply

    def _lose(self, why: str) -> None:
        self.lost = why
        try:
            self._sock.close()
        except OSError:
            pass

    def close(self, say_bye: bool) -> None:
        with self._lock:
            if self.lost is None and say_bye:
                try:
                    self._sock.settimeout(2.0)
                    w = self.wire
                    self._seq += 1
                    w.send_frame(self._sock, {"wire": w.WIRE_VERSION, "seq": self._seq, "op": "bye"})
                    w.read_frame(self._sock, "reply to bye")
                except (self.wire.WireError, ValueError):
                    pass  # it is closing anyway; the server holds the arm either way
            if self.lost is None:
                self.lost = "closed by the station"
            try:
                self._sock.close()
            except OSError:
                pass


@register("robot", "sim6_isaac")
class IsaacCellArm(Sim6Arm):
    """The sim6 arm in its ball into tray cell, simulated on an Isaac server (Isaac Lab, or the fake). Sim only."""

    CAPABILITIES = frozenset({"reset_scene", "success_signal"})
    FAKE = True  # a simulated arm moves nothing real, wherever its physics runs (stated on the class itself)
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "simulated station sim6 on an Isaac server"
    MODEL = "sim6_isaac"

    def __init__(self, role: str = "follower", control_hz: float = 50.0, clock: Callable[[], float] = time.monotonic,
                 asset_root: Any = None, initial_condition: Any | None = None, *, server: str | None = None,
                 engine: str | None = None, timeout_s: float = STEP_TIMEOUT_S,
                 hello_timeout_s: float = HELLO_TIMEOUT_S):
        from rplat.adapters.simulator.isaac_server import wire

        self._link: _Link | None = None
        self._driven = False  # set by the first step or scene reset System 0 sends: no reconnect after that
        self._state: dict[str, Any] | None = None
        self._facts: dict[str, Any] | None = None
        address = os.environ.get(ENV, "") if server is None else server
        if not address or not str(address).strip():
            raise ValueError(f"{self.MODEL}: no Isaac server address: set {ENV} to tcp://127.0.0.1:PORT (an ssh "
                             "tunnel to the GPU box) or unix:///path")
        wire.parse_address(address)  # a bad or non-loopback address is refused here, before anything connects
        for what, v in (("timeout_s", timeout_s), ("hello_timeout_s", hello_timeout_s)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf"):
                raise ValueError(f"{what} must be a number > 0, got {v!r}")
        try:
            wire.control_hz(control_hz)  # the server refuses the same range: a rate near zero wedges its physics
        except wire.WireError as e:
            raise ValueError(str(e)) from None
        if engine is not None and (not isinstance(engine, str) or not engine):
            raise ValueError(f"engine must name the engine the server must be, got {engine!r}")
        self._address = str(address).strip()
        self._engine = engine
        self._timeout_s, self._hello_timeout_s = float(timeout_s), float(hello_timeout_s)
        super().__init__(role=role, control_hz=control_hz, clock=clock, asset_root=asset_root,
                         initial_condition=initial_condition)  # the mirror: never steps
        self._open()  # the server states its engine now, so the arm's devices are known before connect

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["IsaacCellArm"]:
        """The arm against a fake Isaac server of its own (MuJoCo behind the wire), on a private socket."""
        from rplat.adapters.simulator.fake_isaac import fake_server

        with fake_server() as srv:
            arm = cls(server=srv.address, engine="fake_isaac")
            try:
                yield arm
            finally:
                arm.disconnect()

    # ------------------------------------------------------------ the link

    def _request(self, op: str, **fields: Any) -> dict[str, Any]:
        if self._link is None:
            raise RuntimeError("robot is not connected")
        try:
            return self._link.request(op, **fields)
        except _errors().IsaacCellFault as e:
            self.fault = str(e)  # latched: observe and act refuse until the link is opened again
            raise
        except _errors().IsaacServerError as e:
            self.fault = str(e)
            raise _errors().IsaacCellFault(str(e)) from None

    def connect(self) -> None:
        """Mark the arm connected; a link that was closed or lost is opened again first (hello, then the cell is
        reset to the pose the mirror holds). Opening a link resets the cell outside System 0, so it is refused once
        System 0 has driven this arm (a step or a scene reset): a session never sees its arm teleported. Station
        setup builds a new arm to start again."""
        if self._link is None or self._link.lost is not None:
            if self._driven:
                raise _errors().IsaacUnavailable(
                    f"{self.MODEL}: will not reconnect an arm System 0 has driven: opening the link resets the cell "
                    "outside System 0; set the station up again for a new arm")
            self._open()
        self.connected = True

    def _open(self) -> None:
        """Open the link: hello (the server builds the cell and states what it is), the facts checked against this
        station's arm, then the cell reset to the mirror's scene. Any failure leaves no link open."""
        try:
            self._open_link()
        except _errors().IsaacServerError as e:
            raise _errors().IsaacUnavailable(str(e)) from None

    def _open_link(self) -> None:
        self._drop_link(say_bye=False)
        from rplat.adapters.simulator.isaac_server import wire

        link = _Link(self._address, self._timeout_s)
        try:
            sha = self._asset_pins[self.ASSET_FILE]
            digest = _scene_digest(sha)
            reply = link.request("hello", timeout_s=self._hello_timeout_s, role=self.role,
                                 control_hz=self.control_hz, joints=list(self.joint_names),
                                 asset={"file": self.ASSET_FILE, "sha256": sha}, scene_digest=digest)
            try:
                facts = wire.check_facts(reply.get("facts"))
            except wire.WireError as e:
                raise _errors().IsaacServerError(f"the Isaac server's hello facts break the wire: {e}") from None
            self._check_facts(facts, sha, digest)
        except BaseException:
            link.close(say_bye=False)
            raise
        self._link, self._facts = link, facts
        self.fault = None
        try:
            self._push_scene()  # the cell starts as the mirror stands: a reconnect keeps the pose
        except BaseException:
            self._drop_link(say_bye=False)
            raise

    def _check_facts(self, facts: dict[str, Any], sha: str, digest: str) -> None:
        problems = []
        if self._engine is not None and facts["engine"] != self._engine:
            problems.append(f"the server is engine {facts['engine']!r}, this arm needs {self._engine!r}")
        if facts["asset_sha256"] != sha:
            problems.append(f"the server built {self.ASSET_FILE} {facts['asset_sha256'][:12]}, the station's is "
                            f"{sha[:12]}")
        if facts["scene_digest"] != digest:
            problems.append(f"the server built scene {facts['scene_digest'][:12]}, the station's is {digest[:12]}")
        if facts["joints"] != list(self.joint_names):
            problems.append(f"the server's joints {facts['joints']} are not {list(self.joint_names)}")
        else:
            for n, lo, hi, mlo, mhi in zip(self.joint_names, facts["lo"], facts["hi"], self._lo, self._hi):
                if abs(lo - mlo) > LIMIT_TOL or abs(hi - mhi) > LIMIT_TOL:
                    problems.append(f"joint {n}: the server's limits [{lo}, {hi}] are not [{mlo}, {mhi}]")
        if abs(facts["control_hz"] - self.control_hz) > 1e-9:
            problems.append(f"the server runs {facts['control_hz']} Hz, the station {self.control_hz} Hz")
        if problems:
            raise _errors().IsaacServerError("the Isaac server's cell is not this station's: " + "; ".join(problems))

    def _drop_link(self, say_bye: bool) -> None:
        link, self._link = self._link, None
        if link is not None:
            link.close(say_bye=say_bye)

    def disconnect(self) -> None:
        """Close the link. The server holds the arm where it is (it never moves on a disconnect)."""
        self.connected = False
        self._drop_link(say_bye=True)

    def _mirror_scene(self) -> tuple[list[float], list[float], list[float]]:
        d, m = self.data, self.model
        arm = [float(x) for x in d.qpos[self._qadr]]
        ball = [float(x) for x in d.qpos[self._ball_adr:self._ball_adr + 7]]
        tray = [float(x) for x in m.body_pos[self._tray_body]]
        return arm, ball, tray

    def _push_scene(self) -> None:
        arm, ball, tray = self._mirror_scene()
        self._sync(self._reply_state(self._request("reset", arm=arm, ball=ball, tray=tray), "reset"), tick=0)

    def _reply_state(self, reply: dict[str, Any], op: str) -> Any:
        if "state" not in reply:
            self.fault = f"the Isaac server's reply to {op} has no state"
            raise _errors().IsaacCellFault(self.fault)
        return reply["state"]

    def _sync(self, raw: Any, tick: int, after: float | None = None) -> dict[str, Any]:
        """Check a state from the server and copy it into the mirror. A state off by a tick, held, breaking the
        wire, with a joint past its limit, or (``after``, on a step) whose sim time did not move forward latches a
        fault: nothing goes on from a cell the station cannot account for."""
        from rplat.adapters.simulator.isaac_server import wire

        try:
            s = wire.check_state(raw, self._eq.dof, lo=list(self._lo), hi=list(self._hi), after=after)
        except wire.WireError as e:
            self.fault = f"the Isaac server's state breaks the wire: {e}"
            raise _errors().IsaacCellFault(self.fault) from None
        if s["tick"] != tick:
            self.fault = f"the Isaac server is at tick {s['tick']}, the station expected {tick}"
            raise _errors().IsaacCellFault(self.fault)
        if s["held"] is not None:
            self.fault = f"the Isaac server holds the arm: {s['held']}"
            raise _errors().IsaacCellFault(self.fault)
        d, m = self.data, self.model
        d.qpos[self._qadr] = s["joints"]
        d.qpos[self._ball_adr:self._ball_adr + 7] = s["ball"]
        m.body_pos[self._tray_body] = s["tray"]
        d.qvel[:] = 0.0
        d.time = s["sim_time"]
        self._mj.mj_forward(m, d)  # kinematics only: the mirror never steps
        self._settled_s = s["settled_s"]
        self._state = s
        if s["fault"]:
            self.fault = s["fault"]
        return s

    # ------------------------------------------------------------ slot interface

    def _need_ready(self) -> None:
        if self._link is not None and self._link.lost is not None:
            raise _errors().IsaacLinkLost(f"the link to the Isaac server at {self._address} is lost: {self._link.lost}")
        super()._need_ready()
        if self._link is None or self._state is None:
            raise RuntimeError("robot is not connected")

    def observe(self) -> Observation:
        self._need_ready()
        s = self._state
        assert s is not None
        np = self._np
        return Observation(t=self._clock(), joints=np.asarray(s["joints"], dtype=float),
                           extra={"ball": np.asarray(s["ball"][:3], dtype=float), "ball_speed": s["ball_speed"],
                                  "sim_time": s["sim_time"], "in_tray": self.task_success()})

    def act(self, action: Any) -> None:
        """One control tick on the server. Only System 0 calls this (it is the arm's motor write)."""
        self._need_ready()
        target = self._np.clip(self._pose(action, "target"), self._lo, self._hi)  # servos stop at their limits
        self.sent.append(target.copy())
        assert self._state is not None
        tick, before = self._state["tick"] + 1, self._state["sim_time"]
        self._driven = True  # from the request on: it may reach the cell whatever comes back
        s = self._sync(self._reply_state(self._request("step", target=[float(x) for x in target], tick=tick), "step"),
                       tick=tick, after=before)
        if s["fault"]:
            raise Sim6Fault(f"simulation faulted on the Isaac server: {s['fault']}")

    def _apply_scene(self, q: Any, ball: Any, tray: Any) -> None:
        """The mirror first (it checks and resolves the scene), then the server's cell, when connected."""
        super()._apply_scene(q, ball, tray)
        if getattr(self, "_link", None) is not None:
            self._driven = True  # a scene reset after construction comes from System 0
            self._push_scene()

    def devices(self) -> list[dict[str, Any]]:
        """The arm, bound by serial, with what served it: the engine, its version, the GPU and the scene digest."""
        (dev,) = super().devices()
        f = self._facts
        assert f is not None  # stated at construction: no arm exists without its server's hello
        dev["asset_pins"] = {**dev["asset_pins"], "isaac.engine": f"{f['engine']} {f['engine_version']}",
                             "isaac.gpu": f["gpu"] or "none", "isaac.scene": f["scene_digest"]}
        return [dev]

    def ball_speed(self) -> float:
        if getattr(self, "_state", None) is None:
            return super().ball_speed()
        return float(self._state["ball_speed"])

    def truth(self) -> dict[str, Any]:
        self._need_ready()
        s = self._state
        assert s is not None
        return {"in_tray": self.task_success(), "ball_pos": list(s["ball"][:3]), "tray_pos": list(s["tray"]),
                "ball_radius": float(self.model.geom("ball_geom").size[0]), "ball_speed": s["ball_speed"],
                "settled_s": s["settled_s"], "sim_time": s["sim_time"]}

    @property
    def facts(self) -> dict[str, Any] | None:
        """What the server stated at its last hello: engine, version, GPU, what it built."""
        return None if self._facts is None else dict(self._facts)


@register("simulator", "isaac_lab")
class IsaacLabSimulator(Simulator):
    """Isaac Lab physics on an NVIDIA RTX GPU, through an Isaac server: the sim6 cell, the same task as MuJoCo's."""

    REQUIRES = ("hardware:nvidia_rtx_gpu",)
    BLOCKS = "Isaac Lab simulation (sim6 on an NVIDIA RTX GPU)"
    ENGINE = "isaac_lab"

    def __init__(self, clock: Callable[[], float] = time.monotonic, server: str | None = None):
        self._clock = clock
        self._server = server

    def example_scene(self) -> Any:
        return {"robot": "sim6", "arm": "follower", "control_hz": 50.0}

    def build(self, scene: Any) -> Robot:
        from collections.abc import Mapping

        if not isinstance(scene, Mapping) or scene.get("robot") != "sim6":
            raise ValueError(f"the {self.ENGINE} simulator builds only {{'robot': 'sim6', ...}} scenes")
        unknown = set(scene) - SCENE_KEYS
        if unknown:
            raise ValueError(f"unknown scene keys {sorted(unknown)}; known: {sorted(SCENE_KEYS)}")
        kw = {"control_hz": scene["control_hz"]} if "control_hz" in scene else {}
        return IsaacCellArm(role=scene.get("arm", "follower"), clock=self._clock, server=self._server,
                            engine=self.ENGINE, **kw)


def private_socket() -> str:
    """A unix socket address in a new private directory (short: socket paths have a length limit)."""
    return f"unix://{tempfile.mkdtemp(prefix='rpi-')}/isaac.sock"
