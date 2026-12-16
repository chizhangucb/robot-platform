"""The fake Isaac server: the Isaac server loop and wire with MuJoCo physics behind them, for CI and this Mac.

Everything between a station and Isaac Lab is real here (``isaac_server.server``, ``isaac_server.wire``, the client
arm ``sim6_isaac``, System 0); only the backend is MuJoCo instead of Isaac Lab. It builds the sim6 cell from the same
pinned MJCF and the same twin scene, and steps it exactly as the ``sim6`` arm does, so a station on the fake server
gets the MuJoCo station's results tick for tick (a test holds it to that). What it cannot show is Isaac Lab's own
physics: that is the paid run (``docs/build-plan.md`` C14).

Test knobs, off by default: ``step_delay_s`` (each step answers that much later: a slow link) and ``drop_at_tick``
(the server cuts the station's connection right after that tick: a dropped link).

    python -m rplat.adapters.simulator.isaac_server --fake --listen tcp://127.0.0.1:8900

Registered as simulator ``fake_isaac`` (a fake: ``allow_fakes``): it starts a server of its own on a private socket
and builds ``sim6_isaac`` arms connected to it.
"""
from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from rplat.adapters.simulator.isaac_lab import SCENE_KEYS, IsaacCellArm, private_socket
from rplat.adapters.simulator.isaac_server.server import Backend, IsaacServer
from rplat.slots import Robot, Simulator, register

ENGINE = "fake_isaac"
VERSION = "1"


class MujocoCellBackend(Backend):
    """The sim6 cell in MuJoCo behind the Isaac wire. Steps exactly as ``Sim6Arm`` does."""

    ENGINE = ENGINE

    def __init__(self, step_delay_s: float = 0.0):
        if isinstance(step_delay_s, bool) or not isinstance(step_delay_s, (int, float)) or not 0 <= step_delay_s < 60:
            raise ValueError(f"step_delay_s must be a number from 0 to 60, got {step_delay_s!r}")
        self.step_delay_s = float(step_delay_s)
        self.arm: Any = None
        self.fault: str | None = None
        self.held: str | None = None
        self.steps = 0  # steps taken since the last build: tests check nothing steps while held

    def build(self, hello: dict[str, Any]) -> dict[str, Any]:
        import mujoco

        from rplat import assets
        from rplat.adapters.robot.sim6 import ASSET, Sim6Arm
        from rplat.adapters.simulator.isaac_lab import _scene_digest

        asset = hello["asset"]
        pins = assets.pins()
        if asset["file"] != ASSET or pins.get(ASSET) != asset["sha256"]:
            raise ValueError(f"the fake Isaac server builds {ASSET} {pins.get(ASSET, '')[:12]} only, not "
                             f"{asset['file']} {asset['sha256'][:12]}")
        digest = _scene_digest(asset["sha256"])
        if hello["scene_digest"] != digest:
            raise ValueError(f"the fake Isaac server builds the pinned sim6 scene {digest[:12]} only, not "
                             f"{hello['scene_digest'][:12]}")
        arm = Sim6Arm(role=hello["role"], control_hz=hello["control_hz"], clock=lambda: 0.0)
        if list(arm.joint_names) != list(hello["joints"]):
            raise ValueError(f"the cell's joints are {list(arm.joint_names)}, not {hello['joints']}")
        self.arm, self.fault, self.held, self.steps = arm, None, None, 0
        eq = arm.equipment()
        return {"engine_version": f"{VERSION} (MuJoCo {mujoco.__version__})", "gpu": "",
                "asset_sha256": asset["sha256"], "scene_digest": digest, "joints": list(arm.joint_names),
                "lo": list(eq.lo), "hi": list(eq.hi)}

    def reset(self, arm: list[float], ball: list[float], tray: list[float]) -> None:
        a = self.arm
        a._reset({"arm_start": {a.role: arm}, "objects": {"ball": ball, "tray": tray}})  # checks, then places
        self.fault, self.held = None, None

    def step(self, target: list[float]) -> None:
        """``Sim6Arm``'s control tick, on the server's own arm (System 0 is on the station, not here)."""
        import mujoco
        import numpy as np

        from rplat.adapters.robot.sim6 import REST_SPEED, ball_in_tray

        a = self.arm
        d = a.data
        d.ctrl[:] = np.clip(np.asarray(target, dtype=float), a._lo, a._hi)
        for _ in range(a._substeps):
            mujoco.mj_step(a.model, d)
        self.steps += 1
        why = a._health()
        if why:
            self.fault = why
        else:
            radius = float(a.model.geom("ball_geom").size[0])
            inside = ball_in_tray(d.xpos[a._ball_body], d.xpos[a._tray_body], radius) and a.ball_speed() < REST_SPEED
            a._settled_s = a._settled_s + float(a._substeps) * float(a.model.opt.timestep) if inside else 0.0
        if self.step_delay_s:
            time.sleep(self.step_delay_s)

    def state(self) -> dict[str, Any]:
        a = self.arm
        d = a.data
        # the ball as the physics has it now, like the joints (``qpos``, after the step's integration). ``Sim6Arm``'s
        # own ``observe`` reads the body pose of the step's forward pass, one integration earlier (under 1e-4 m apart)
        ball = [float(x) for x in d.qpos[a._ball_adr:a._ball_adr + 7]]
        return {"sim_time": float(d.time), "joints": [float(x) for x in d.qpos[a._qadr]], "ball": ball,
                "ball_speed": a.ball_speed(), "tray": [float(x) for x in d.xpos[a._tray_body]],
                "settled_s": float(a._settled_s), "fault": self.fault}

    def hold(self, reason: str) -> None:
        self.held = reason  # the targets stay in ctrl and nothing steps: the arm holds where it is


class FakeIsaacServer(IsaacServer):
    """An Isaac server with the MuJoCo backend. ``drop_at_tick``: cut the station's link right after that tick."""

    def __init__(self, listen: str, *, step_delay_s: float = 0.0, drop_at_tick: int | None = None,
                 log: Callable[[str], None] | None = None):
        super().__init__(MujocoCellBackend(step_delay_s), listen, log=log or (lambda line: None))
        if drop_at_tick is not None and (isinstance(drop_at_tick, bool) or not isinstance(drop_at_tick, int)
                                         or drop_at_tick < 1):
            raise ValueError(f"drop_at_tick must be a whole number >= 1, got {drop_at_tick!r}")
        self.drop_at_tick = drop_at_tick
        if drop_at_tick is not None:
            self.after_step = self._maybe_drop

    def _maybe_drop(self, tick: int) -> None:
        if tick == self.drop_at_tick:
            self.drop_at_tick = None  # once
            self.cut(f"test: link dropped after tick {tick}")


@contextlib.contextmanager
def fake_server(listen: str | None = None, **kw: Any) -> Iterator[FakeIsaacServer]:
    """A running fake server (a private unix socket unless ``listen`` says otherwise), closed on exit."""
    addr = listen or private_socket()
    srv = FakeIsaacServer(addr, **kw).start()
    try:
        yield srv
    finally:
        srv.close()
        if listen is None:
            with contextlib.suppress(OSError):
                Path(addr.removeprefix("unix://")).parent.rmdir()


@register("simulator", "fake_isaac")
class FakeIsaacSimulator(Simulator):
    """The Isaac simulator path with MuJoCo behind it: a fake Isaac server of its own. Tests and this Mac only."""

    FAKE = True
    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "the fake Isaac server (tests)"
    ENGINE = ENGINE

    def __init__(self, clock: Callable[[], float] = time.monotonic, server: str | None = None):
        self._clock = clock
        self._own: contextlib.ExitStack | None = None
        if server is None:
            self._own = contextlib.ExitStack()
            server = self._own.enter_context(fake_server()).address
        self.address = server

    def close(self) -> None:
        if self._own is not None:
            self._own.close()
            self._own = None

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["FakeIsaacSimulator"]:
        sim = cls()
        try:
            yield sim
        finally:
            sim.close()

    def example_scene(self) -> Any:
        return {"robot": "sim6", "arm": "follower", "control_hz": 50.0}

    def build(self, scene: Any) -> Robot:
        from collections.abc import Mapping

        if not isinstance(scene, Mapping) or scene.get("robot") != "sim6":
            raise ValueError("the fake_isaac simulator builds only {'robot': 'sim6', ...} scenes")
        unknown = set(scene) - SCENE_KEYS
        if unknown:
            raise ValueError(f"unknown scene keys {sorted(unknown)}; known: {sorted(SCENE_KEYS)}")
        kw = {"control_hz": scene["control_hz"]} if "control_hz" in scene else {}
        return IsaacCellArm(role=scene.get("arm", "follower"), clock=self._clock, server=self.address,
                            engine=self.ENGINE, **kw)


def main(argv: list[str] | None = None, stop: threading.Event | None = None) -> int:
    """``python -m rplat.adapters.simulator.isaac_server --fake [...]``: serve until SIGTERM or Ctrl-C (or ``stop``).
    Run through the server package: run as ``-m`` here, this module would register its adapter as ``__main__``."""
    import argparse
    import signal
    import sys

    ap = argparse.ArgumentParser(prog="python -m rplat.adapters.simulator.isaac_server --fake")
    ap.add_argument("--listen", default="tcp://127.0.0.1:8900", help="tcp://127.0.0.1:PORT or unix:///path")
    ap.add_argument("--step-delay-ms", type=float, default=0.0, help="answer each step this much later (a slow link)")
    ap.add_argument("--drop-at-tick", type=int, default=None, help="cut the station's link right after this tick")
    args = ap.parse_args(argv)
    if stop is None:
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
    log = lambda line: print(line, file=sys.stderr, flush=True)  # noqa: E731
    with FakeIsaacServer(args.listen, step_delay_s=args.step_delay_ms / 1000.0, drop_at_tick=args.drop_at_tick,
                         log=log) as srv:
        print(f"fake-isaac: serving the sim6 cell (MuJoCo) on {srv.address}", file=sys.stderr, flush=True)
        try:
            stop.wait()
        except KeyboardInterrupt:
            pass
    return 0
