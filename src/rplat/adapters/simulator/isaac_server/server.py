"""The Isaac server: serves one simulated cell to one station at a time over the wire (``wire.py``).

Standard library only, like ``wire.py``: the physics is a ``Backend``. ``isaac_lab_backend.IsaacLabBackend`` is Isaac
Lab on an NVIDIA RTX GPU; ``rplat.adapters.simulator.fake_isaac`` serves the same cell with MuJoCo for CI and this Mac.

Sim time. The cell moves only on ``step``: one step is one control tick (``1 / control_hz`` seconds of sim time),
whatever the wall clock says. A slow link slows the run and never changes it.

Held. When the station's connection drops (or it says ``bye``), the server stops stepping and the arm holds: its
position targets stay where the last step put them and nothing moves it until a station connects and says
``hello`` again (which rebuilds the cell). ``held`` in the state and the server's event log name why.

One station at a time. A second connection while one is served is refused with ``busy`` and closed: two stations
driving one arm is never what anyone wants.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from typing import Any, Callable

from rplat.adapters.simulator.isaac_server import wire


class Backend:
    """The physics behind a server. Every method runs on the server's one serving thread."""

    ENGINE = ""

    def build(self, hello: dict[str, Any]) -> dict[str, Any]:
        """(Re)build the cell for this hello. Returns the facts the wire defines, except the ones the server adds
        (``engine``, ``control_hz``). Refuses (``ValueError``) a cell it cannot build exactly as asked."""
        raise NotImplementedError

    def reset(self, arm: list[float], ball: list[float], tray: list[float]) -> None:
        raise NotImplementedError

    def step(self, target: list[float]) -> None:
        """Set the position targets and advance one control tick of sim time."""
        raise NotImplementedError

    def state(self) -> dict[str, Any]:
        """``sim_time``, ``joints``, ``ball``, ``ball_speed``, ``tray``, ``settled_s``, ``fault``."""
        raise NotImplementedError

    def hold(self, reason: str) -> None:
        """Stop: keep the arm's position targets as they are and step no more until the next ``build``."""

    def close(self) -> None:
        """Release the engine."""


#: seconds a new station waits for the one before it to be seen gone, before it is refused as busy
BUSY_WAIT_S = 2.0
#: seconds ``close`` takes at most, all of it: waiting for the accept loop to end and for a backend call in flight,
#: before it gives up on closing the engine (and says so). A wedged backend never keeps the server from exiting
CLOSE_WAIT_S = 10.0
#: seconds between the accept loop's looks at the stop flag: closing a listener does not wake a blocked ``accept`` on
#: Linux, so the loop never blocks longer than this
ACCEPT_POLL_S = 0.1
#: radians: a target or reset pose this far past a joint limit is refused; within it, clipped to the limit (the
#: station's limits match the server's to this tolerance, checked at hello)
LIMIT_TOL = 1e-6


class IsaacServer:
    """Serves ``backend`` on ``listen`` (``wire.parse_address``). ``start()`` returns once it listens."""

    def __init__(self, backend: Backend, listen: str, *, log: Callable[[str], None] | None = None,
                 idle_timeout_s: float = 3600.0):
        self.kind, self.where = wire.parse_address(listen)
        self.address = listen
        self.backend = backend
        self.events: list[dict[str, Any]] = []  # what happened, in order: tests and the server log read it
        self._log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self._idle_s = float(idle_timeout_s)
        self._lock = threading.Lock()
        self._active: socket.socket | None = None
        self._cut: socket.socket | None = None  # a cut connection: nothing it sent after the cut is handled
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._phys = threading.Lock()  # every backend call: close never tears the engine down under a step
        self.failed: str | None = None  # a backend call raised part way: the cell is unknown until the next hello
        self.tick = 0
        self.held: str | None = None
        self.built = False
        self.after_step: Callable[[int], None] | None = None  # a test hook (``fake_isaac`` drops links with it)

    # ------------------------------------------------------------ lifecycle

    def start(self) -> "IsaacServer":
        if self.kind == "unix":
            if os.path.lexists(self.where):  # a dangling symlink too: bind would follow it somewhere else
                raise ValueError(f"{self.where} already exists: another server, or a stale socket to remove first")
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        else:
            ls = socket.socket(socket.AF_INET6 if ":" in self.where[0] else socket.AF_INET, socket.SOCK_STREAM)
            ls.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            if self.kind == "unix":
                old = os.umask(0o177)  # the socket is born owner-only: no moment where another user can connect
                try:
                    ls.bind(self.where)
                finally:
                    os.umask(old)
                os.chmod(self.where, 0o600)
            else:
                ls.bind(self.where)
            ls.listen(4)
        except OSError:
            ls.close()
            raise
        if self.kind == "tcp" and self.where[1] == 0:
            self.address = f"tcp://{self.where[0]}:{ls.getsockname()[1]}"
        ls.settimeout(ACCEPT_POLL_S)
        self._listener = ls
        self._thread = threading.Thread(target=self._accept_loop, name="isaac-server", daemon=True)
        self._thread.start()
        self._event("listening", address=self.address, engine=self.backend.ENGINE)
        return self

    def close(self) -> None:
        deadline = time.monotonic() + CLOSE_WAIT_S  # one deadline for the whole close, on any machine
        self._stopping.set()
        self.cut("the server is shutting down")
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if self.kind == "unix":
            try:
                os.unlink(self.where)
            except FileNotFoundError:
                pass
        if self._phys.acquire(timeout=max(0.0, deadline - time.monotonic())):  # after any step in flight
            try:
                self.backend.close()
            finally:
                self._phys.release()
        else:
            self._event("close_abandoned", reason=f"a {self.backend.ENGINE} backend call still runs after "
                        f"{CLOSE_WAIT_S:g} s: the engine is left to the process exit")

    def __enter__(self) -> "IsaacServer":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def cut(self, why: str) -> None:
        """Drop the station's connection now, as a broken link would (tests, shutdown)."""
        with self._lock:
            s = self._active
            self._cut = s
        if s is not None:
            self._event("cut", reason=why)
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # ------------------------------------------------------------ serving

    def _event(self, kind: str, **fields: Any) -> None:
        e = {"event": kind, "t": time.time(), **fields}
        self.events.append(e)
        self._log(f"isaac-server {kind}: " + " ".join(f"{k}={v}" for k, v in fields.items()))

    def _accept_loop(self) -> None:
        assert self._listener is not None
        while not self._stopping.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:  # a look at the stop flag (``ACCEPT_POLL_S``)
                continue
            except OSError:
                return
            threading.Thread(target=self._admit, args=(conn,), name="isaac-station", daemon=True).start()

    def _admit(self, conn: socket.socket) -> None:
        """Serve ``conn`` once no other station is served. A station that just closed its link may not be seen gone
        yet, so a newcomer waits up to ``BUSY_WAIT_S`` for the slot before it is refused."""
        deadline = time.monotonic() + BUSY_WAIT_S
        while True:
            with self._lock:
                if self._active is None:
                    self._active = conn
                    break
            if time.monotonic() >= deadline or self._stopping.is_set():
                self._refuse_busy(conn)
                return
            time.sleep(0.01)
        self._serve(conn)

    def _refuse_busy(self, conn: socket.socket) -> None:
        self._event("refused", reason="busy: another station is connected")
        try:
            conn.settimeout(2.0)
            wire.send_frame(conn, {"wire": wire.WIRE_VERSION, "seq": None, "ok": False,
                                   "error": "busy: another station is connected to this Isaac server"})
        except wire.WireError:
            pass
        finally:
            conn.close()

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(self._idle_s)
        self._event("connected")
        why = "the station closed the connection"
        try:
            while True:
                try:
                    req = wire.read_frame(conn, "request")
                except wire.WireError as e:
                    why = str(e)
                    break
                with self._lock:
                    cut = self._cut is conn
                if cut:  # a request already in the socket buffer when it was cut (Linux still delivers it)
                    why = "the connection was cut"
                    break
                reply, done = self._handle(req)
                try:
                    wire.send_frame(conn, reply)
                except wire.WireError as e:
                    why = str(e)
                    break
                if done:
                    why = "the station said bye"
                    break
                if reply.get("ok") and req.get("op") == "step" and self.after_step is not None:
                    self.after_step(self.tick)
        finally:
            self._hold(f"{why} at tick {self.tick}")
            with self._lock:
                self._active = None
            try:
                conn.close()
            except OSError:
                pass

    def _hold(self, why: str) -> None:
        if self.built and self.held is None:
            self.held = why
            try:
                with self._phys:
                    self.backend.hold(why)
            finally:
                self._event("held", reason=why, tick=self.tick)

    def state(self) -> dict[str, Any]:
        with self._phys:
            s = self.backend.state()
        return {"tick": self.tick, "held": self.held, **{k: s[k] for k in wire.STATE_KEYS if k in s}}

    def _handle(self, req: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        seq = req.get("seq")
        base = {"wire": wire.WIRE_VERSION, "seq": seq}
        try:
            if req.get("wire") != wire.WIRE_VERSION:
                raise ValueError(f"wire version {req.get('wire')!r} is not this server's {wire.WIRE_VERSION}")
            if isinstance(seq, bool) or not isinstance(seq, int):
                raise ValueError(f"seq must be a whole number, got {seq!r}")
            op = req.get("op")
            if op not in wire.OPS:
                raise ValueError(f"unknown op {op!r}; ops: {list(wire.OPS)}")
            if op != "hello" and not self.built:
                raise ValueError(f"{op}: say hello first (the cell is built at hello)")
            if op == "hello":
                return {**base, "ok": True, **self._hello(req)}, False
            if op == "bye":
                return {**base, "ok": True}, True
            if op == "state":
                return {**base, "ok": True, "state": self.state()}, False
            if self.held is not None:
                raise ValueError(f"the arm is held ({self.held}); say hello to start again")
            if self.failed is not None:
                raise ValueError(f"the {self.backend.ENGINE} backend failed part way ({self.failed}); the cell is "
                                 "unknown: say hello to rebuild it")
            dof = len(self._joints)
            if op == "reset":
                _only(req, ("arm", "ball", "tray"))
                arm = self._within("arm", wire.numbers(req.get("arm"), dof, "arm"))
                ball, tray = wire.numbers(req.get("ball"), 7, "ball"), wire.numbers(req.get("tray"), 3, "tray")
                self._run("reset", lambda: self.backend.reset(arm, ball, tray))
                self.tick = 0
                return {**base, "ok": True, "state": self.state()}, False
            # step
            _only(req, ("target", "tick"))
            target = self._within("target", wire.numbers(req.get("target"), dof, "target"))
            tick = wire.whole(req.get("tick"), "tick")
            if tick != self.tick + 1:
                raise ValueError(f"step for tick {tick}, but the next tick is {self.tick + 1}: a lost or repeated "
                                 "step would shift sim time")
            fault = self.state().get("fault")
            if fault:
                raise ValueError(f"the physics faulted ({fault}); reset the scene first")
            self._run(f"step for tick {tick}", lambda: self.backend.step(target))
            self.tick = tick
            return {**base, "ok": True, "state": self.state()}, False
        except (ValueError, wire.WireError, KeyError) as e:
            return {**base, "ok": False, "error": str(e)}, False
        except Exception as e:  # noqa: BLE001 (the backend failed: say so by name, keep serving)
            return {**base, "ok": False, "error": f"the {self.backend.ENGINE} backend failed: {type(e).__name__}: {e}"}, False

    def _hello(self, req: dict[str, Any]) -> dict[str, Any]:
        _only(req, ("role", "control_hz", "joints", "asset", "scene_digest"))
        hz = wire.control_hz(req.get("control_hz"))
        joints = req.get("joints")
        if not isinstance(joints, list) or not joints or not all(isinstance(j, str) and j for j in joints):
            raise ValueError(f"joints must be a non-empty list of names, got {joints!r}")
        asset = req.get("asset")
        if not (isinstance(asset, dict) and set(asset) == {"file", "sha256"}
                and all(isinstance(v, str) and v for v in asset.values())):
            raise ValueError(f"asset must be {{file, sha256}}, got {asset!r}")
        if not isinstance(req.get("scene_digest"), str) or not req["scene_digest"]:
            raise ValueError("scene_digest must name the twin scene the cell is built from")
        role = req.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("role must be a non-empty string")
        self.built = False
        self.held = None
        self.failed = None
        self.tick = 0
        with self._phys:
            facts = self.backend.build({"control_hz": hz, "joints": list(joints), "asset": dict(asset),
                                        "scene_digest": req["scene_digest"], "role": role})
        facts = wire.check_facts({**facts, "engine": self.backend.ENGINE, "control_hz": hz})  # every joint's limits
        if facts["joints"] != list(joints):
            raise ValueError(f"the cell's joints {facts['joints']} are not the station's {list(joints)}")
        bad = [j for j, lo, hi in zip(joints, facts["lo"], facts["hi"]) if not lo <= hi]
        if bad:
            raise ValueError(f"the cell's limits are inverted for {bad}")
        self._joints, self._lo, self._hi = list(joints), list(facts["lo"]), list(facts["hi"])
        self.built = True
        self._event("built", engine=facts["engine"], engine_version=facts.get("engine_version"), gpu=facts.get("gpu"))
        return {"facts": facts}  # the station resets the scene next: that reset is the cell's first state


    def _within(self, what: str, q: list[float]) -> list[float]:
        """``q`` inside the cell's joint limits: refused past ``LIMIT_TOL``, clipped within it. A peer that skips the
        station's own clip never drives a joint past its limit."""
        out = []
        for name, x, lo, hi in zip(self._joints, q, self._lo, self._hi):
            if not lo - LIMIT_TOL <= x <= hi + LIMIT_TOL:
                raise ValueError(f"{what} {name} = {x} is outside its limits [{lo}, {hi}]")
            out.append(min(max(x, lo), hi))
        return out

    def _run(self, what: str, call: Callable[[], None]) -> None:
        """A backend call that changes the cell. One that raises may have changed it part way, so the cell is marked
        unknown (``failed``): no step or reset runs again until a hello rebuilds it."""
        with self._phys:
            try:
                call()
            except Exception as e:
                self.failed = f"{what}: {type(e).__name__}: {e}"
                self._event("failed", reason=self.failed, tick=self.tick)
                raise


def _only(req: dict[str, Any], keys: tuple[str, ...]) -> None:
    extra = sorted(set(req) - {"wire", "seq", "op", *keys})
    if extra:
        raise ValueError(f"{req.get('op')}: unknown fields {extra}")
