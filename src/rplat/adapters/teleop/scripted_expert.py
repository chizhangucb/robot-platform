"""Scripted expert: plays the ball into tray demonstration for a person, using what only the simulator knows.

The expert may read simulator ground truth: that is what makes it an expert. The read happens here, once per take, in
``begin``, and goes no further: a reading is a joint target and nothing else, so the truth never enters a recorded
observation (the station records joint states and camera images only, ``rplat.station.executor``).

Given the ball's real place it plans a sweep with the nominal shape of ``SCRIPTED_WAYPOINTS``: lower the closed
gripper behind the ball, sweep it round the base so the ball rolls over the tray's low wall, lift, go home. The
arm angle follows the ball's bearing and the reach (shoulder lift, elbow, wrist) follows its distance, from inverse
kinematics on a private copy of the cell model. Without a truth source it plays the nominal path.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rplat.adapters.robot.sim6 import HOME, NOMINAL_BALL, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS
from rplat.adapters.teleop._path import JOINTS, Stamper, Trajectory
from rplat.slots import Teleop, TeleopReading, register

#: tip height at each of the seven sweep poses (pre-position, lower, lower, sweep x3, lift)
_Z = (0.11, 0.07, 0.055, 0.055, 0.055, 0.055, 0.11)
_PITCH = -1.429  # the gripper points down, as in the nominal path
_TIP_R = 0.215  # nominal reach of the tip: also the tray's distance from the base
_REACH_TRIM = -0.008  # m: the jaw meets the ball a little inside the tip site (found by sweeping seeded balls)
_PAN_START, _PAN_END = SCRIPTED_WAYPOINTS[0][0], SCRIPTED_WAYPOINTS[5][0]
_PAN_MID = (SCRIPTED_WAYPOINTS[3][0], SCRIPTED_WAYPOINTS[4][0])


class _Arm:
    """Forward and inverse kinematics of the cell's arm on a private copy of the model."""

    def __init__(self) -> None:
        import mujoco
        import numpy as np

        from rplat import assets

        self._mj, self._np = mujoco, np
        self.m = mujoco.MjModel.from_xml_path(str(assets.asset_path("sim6_cell.xml")))
        self.d = mujoco.MjData(self.m)
        self._adr = [self.m.jnt_qposadr[self.m.joint(n).id] for n in JOINTS]
        self._site = self.m.site("grasp").id

    def fk(self, q):
        np = self._np
        self.d.qpos[self._adr] = q
        self._mj.mj_kinematics(self.m, self.d)
        p = self.d.site_xpos[self._site]
        axis = self.d.site_xmat[self._site].reshape(3, 3)[:, 2]
        th = math.atan2(p[1], p[0])
        pitch = math.atan2(axis[2], axis[0] * math.cos(th) + axis[1] * math.sin(th))
        return np.array([math.hypot(p[0], p[1]), p[2], pitch])

    def ik(self, reach: float, height: float, q0):
        """Shoulder lift, elbow and wrist flex that put the tip at ``reach`` and ``height`` with the nominal pitch."""
        np = self._np
        q = np.array(q0, dtype=float)
        want = np.array([reach, height, _PITCH])
        for _ in range(60):
            f = self.fk(q)
            err = want - f
            if float(np.abs(err).max()) < 1e-5:
                break
            jac = np.zeros((3, 3))
            for k, j in enumerate((1, 2, 3)):
                q2 = q.copy()
                q2[j] += 1e-5
                jac[:, k] = (self.fk(q2) - f) / 1e-5
            q[1:4] += np.clip(np.linalg.solve(jac.T @ jac + 1e-6 * np.eye(3), jac.T @ err), -0.2, 0.2)
        if float(np.abs(want - self.fk(q)).max()) > 1e-3:
            raise ValueError(f"the ball is out of the arm's reach (tip reach {reach:.3f} m)")
        return q


@register("teleop", "scripted_expert")
class ScriptedExpert(Teleop):
    """A scripted demonstrator for ball into tray on sim6. Reads simulator truth inside ``begin``, nowhere else.

    ``truth`` is a callable returning the simulator's facts (``Sim6Arm.truth``: ``ball_pos``). Without it the expert
    plays the nominal path. No leader sync: it has no motors.
    """

    REQUIRES = ("pkg:mujoco",)
    BLOCKS = "the scripted expert demonstrator on simulated stations"
    FAKE = True  # sim only: it reads simulator truth, so it can never drive a real station

    def __init__(self, arm: str = "follower", truth: Callable[[], Mapping[str, Any]] | None = None,
                 speed: float = SCRIPTED_SPEED, clock_ns: Callable[[], int] | None = None):
        self.arm = arm
        self.speed = speed
        self._truth = truth
        self._stamp = Stamper(clock_ns)
        self.connected = False
        self._kin: _Arm | None = None
        self._path: Trajectory | None = None
        self._pose = tuple(HOME)
        self._t0 = 0
        self.planned_for: tuple[float, float] | None = None  # the ball (x, y) the last take was planned for

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def plan(self, ball_xy: Sequence[float]) -> list[tuple[float, ...]]:
        """The joint waypoints of the sweep for a ball at ``ball_xy`` (metres, base frame)."""
        if self._kin is None:
            self._kin = _Arm()
        bx, by = float(ball_xy[0]), float(ball_xy[1])
        d_reach = math.hypot(bx, by) - math.hypot(*NOMINAL_BALL)
        d_bearing = math.atan2(by, bx) - math.atan2(NOMINAL_BALL[1], NOMINAL_BALL[0])
        reach = _TIP_R + d_reach + _REACH_TRIM
        pans = (_PAN_START + d_bearing,) * 3 + (_PAN_MID[0] + 0.5 * d_bearing, _PAN_MID[1], _PAN_END, _PAN_END)
        out, q = [], SCRIPTED_WAYPOINTS[2]
        for pan, z in zip(pans, _Z):
            q = self._ik_clear(reach, z, q)
            q = q.copy()
            q[0] = pan
            out.append(tuple(float(x) for x in q))
        out.append(tuple(HOME))
        return out

    def _ik_clear(self, reach: float, height: float, q0):
        """The pose at ``height``; a pre-position or lift height the arm cannot hold at this reach comes down 5 mm at a
        time to the lowest sweep height, the first that it can. The lowest itself must be reachable, or ValueError."""
        h = height
        while True:
            try:
                return self._kin.ik(reach, h, q0)
            except ValueError:
                if h - 0.005 < _Z[2] - 1e-9:
                    raise
                h = max(_Z[2], h - 0.005)

    def begin(self, pose: Sequence[float]) -> None:
        """A take starts from ``pose`` (the follower's): read where the ball is and plan the sweep. Not a motor write."""
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        vals = tuple(float(v) for v in pose)
        if len(vals) != len(JOINTS) or not all(math.isfinite(v) for v in vals):
            raise ValueError(f"begin takes {len(JOINTS)} finite values")
        self._pose = vals
        if self._truth is None:
            wps = [tuple(w) for w in SCRIPTED_WAYPOINTS]
            self.planned_for = None
        else:
            ball = self._truth()["ball_pos"]
            wps = self.plan(ball)
            self.planned_for = (float(ball[0]), float(ball[1]))
        self._path = Trajectory(vals, wps, self.speed)
        self._t0 = self._stamp.now()

    def read(self) -> TeleopReading:
        if not self.connected:
            raise RuntimeError("teleop device is not connected")
        t = self._stamp.now()
        if self._path is None:
            return TeleopReading(time_ns=t, values=self._pose, engaged=True)
        return TeleopReading(time_ns=t, values=self._path.at((t - self._t0) / 1e9), engaged=True)
