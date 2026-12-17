"""Scripted skills: named joint paths for one arm, plus ``home`` and ``move_to``. No model.

Every skill follows its waypoints at its speed with the scripted policy's path follower (``policy:scripted``), one
chunk of ``horizon`` rows ``dt`` apart per step, so its chunks have the shape a station's execution settings name.
A skill is done, ``ok``, once the arm reads within ``tol`` of its last waypoint on every joint. Out of ``max_steps``
first, it is done and not ok. A skill only proposes chunks: the station runs them through System 0.

- ``home``: to the ``home`` pose given (all zeros if none).
- ``move_to``: to ``target`` (one value per joint, finite).
- ``paths``: ``{name: {"waypoints": [...], "speed": s, "description": text}}``, each a skill of its own. A path may
  not take the name of ``home`` or ``move_to``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from rplat.slots import PolicyInput, Skills, SkillSpec, SkillStep, check_input, register

SO101_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
BUILT_IN = ("home", "move_to")


def _pose(v: Any, n: int, what: str) -> tuple[float, ...]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) or len(v) != n:
        raise ValueError(f"{what} needs {n} values, one per joint")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"{what} holds {x!r}: every value must be a finite number")
        out.append(float(x))
    return tuple(out)


def _positive(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a finite number > 0, got {v!r}")
    return float(v)


@register("skills", "scripted")
class ScriptedSkills(Skills):
    """Named joint paths, home and move_to for one arm, followed at a set speed. No model."""

    def __init__(self, arm: str = "follower", joints: Sequence[str] = SO101_JOINTS,
                 home: Sequence[float] | None = None, paths: Mapping[str, Mapping[str, Any]] | None = None,
                 speed: float = 0.5, tol: float = 0.01, horizon: int = 10, dt: float = 1 / 30,
                 max_steps: int = 2000, units: str = "rad"):
        self.arm, self.joints, self.units = arm, tuple(joints), units
        n = len(self.joints)
        if n == 0 or len(set(self.joints)) != n:
            raise ValueError("joints must name each joint once")
        self.home = (0.0,) * n if home is None else _pose(home, n, "home")
        self.speed, self.tol, self.dt = _positive(speed, "speed"), _positive(tol, "tol"), _positive(dt, "dt")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"horizon must be a whole number >= 1, got {horizon!r}")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be a whole number >= 1, got {max_steps!r}")
        self.horizon, self.max_steps = horizon, max_steps
        self.paths: dict[str, tuple[tuple[tuple[float, ...], ...], float, str]] = {}
        for name, p in (paths or {}).items():
            if not isinstance(name, str) or not name or name in BUILT_IN:
                raise ValueError(f"path name {name!r} is empty or taken by a built-in skill {BUILT_IN}")
            if not isinstance(p, Mapping) or set(p) - {"waypoints", "speed", "description"}:
                raise ValueError(f"path {name!r} must be {{waypoints, speed, description}}")
            wps = p.get("waypoints")
            if isinstance(wps, (str, bytes)) or not isinstance(wps, Sequence) or not wps:
                raise ValueError(f"path {name!r} needs one or more waypoints")
            pts = tuple(_pose(w, n, f"path {name!r} waypoint {i}") for i, w in enumerate(wps))
            sp = _positive(p.get("speed", self.speed), f"path {name!r} speed")
            self.paths[name] = (pts, sp, str(p.get("description") or f"follow the {name} path"))
        self._run: tuple[str, Any, tuple[float, ...], int] | None = None  # (skill, follower, goal, steps taken)

    def skills(self) -> tuple[SkillSpec, ...]:
        return (SkillSpec("home", "move every joint to the home pose"),
                SkillSpec("move_to", "move to a joint target", params=("target",)),
                *(SkillSpec(n, d) for n, (_, _, d) in self.paths.items()))

    def _known(self, skill: str) -> SkillSpec:
        for s in self.skills():
            if s.name == skill:
                return s
        raise KeyError(f"no skill {skill!r}")

    def observation_spec(self, skill: str):
        from rplat.schema import ObservationPart

        self._known(skill)
        return (ObservationPart(key=f"{self.arm}/joint_states", kind="joint_state", role=self.arm,
                                shape=(len(self.joints),)),)

    def action_spec(self, skill: str):
        from rplat.schema import ActionPart, ActionSpec

        self._known(skill)
        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute",
                                            units=self.units, components=self.joints)])

    def start(self, skill: str, args: Mapping[str, Any]) -> None:
        from rplat import slots

        spec = self._known(skill)
        if not isinstance(args, Mapping):
            raise ValueError(f"skill {skill!r}: args must be a mapping")
        missing = [p for p in spec.params if p not in args]
        if missing:
            raise ValueError(f"skill {skill!r} needs {missing}")
        extra = sorted(set(args) - set(spec.params))
        if extra:
            raise ValueError(f"skill {skill!r} takes no {extra}")
        if skill == "home":
            pts, sp = (self.home,), self.speed
        elif skill == "move_to":
            pts, sp = (_pose(args["target"], len(self.joints), "target"),), self.speed
        else:
            pts, sp, _ = self.paths[skill]
        follower = slots.create("policy", "scripted", arm=self.arm, joints=self.joints, waypoints=pts, speed=sp,
                                tol=self.tol, horizon=self.horizon, dt=self.dt, units=self.units)
        follower.load(None)
        follower.reset()
        self._run = (skill, follower, pts[-1], 0)

    def step(self, inp: PolicyInput) -> SkillStep:
        import numpy as np

        if self._run is None:
            raise RuntimeError("no skill is running")
        skill, follower, goal, taken = self._run
        check_input(self.observation_spec(skill), inp)
        q = np.asarray(inp.observations[f"{self.arm}/joint_states"], dtype=float)
        if float(np.max(np.abs(q - np.asarray(goal)))) <= self.tol:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=True)
        if taken >= self.max_steps:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=False)
        self._run = (skill, follower, goal, taken + 1)
        return SkillStep(chunk=follower.infer(inp), done=False)
