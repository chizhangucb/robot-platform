"""In-memory skills: move the arm home, or to a target, at most 0.1 per step."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rplat.slots import PolicyInput, Skills, SkillSpec, SkillStep, check_input, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
MAX_STEP = 0.1


@register("skills", "fake")
class FakeSkills(Skills):
    """Scripted home and move_to for one six-joint arm. Tests only."""

    FAKE = True

    def __init__(self, arm: str = "follower"):
        self.arm = arm
        self._target: tuple[float, ...] | None = None

    def skills(self) -> tuple[SkillSpec, ...]:
        return (SkillSpec("home", "move every joint to zero"),
                SkillSpec("move_to", "move to a joint target", params=("target",)))

    def _known(self, skill: str) -> SkillSpec:
        for s in self.skills():
            if s.name == skill:
                return s
        raise KeyError(f"no skill {skill!r}")

    def observation_spec(self, skill: str):
        from rplat.schema import ObservationPart

        self._known(skill)
        return (ObservationPart(key=f"{self.arm}/joint_states", kind="joint_state", role=self.arm, shape=(6,)),)

    def action_spec(self, skill: str):
        from rplat.schema import ActionPart, ActionSpec

        self._known(skill)
        return ActionSpec(parts=[ActionPart(arm=self.arm, space="joint_position", reference="absolute",
                                            units="rad", components=JOINTS)])

    def start(self, skill: str, args: Mapping[str, Any]) -> None:
        spec = self._known(skill)
        missing = [p for p in spec.params if p not in args]
        if missing:
            raise ValueError(f"skill {skill!r} needs {missing}")
        if skill == "home":
            self._target = (0.0,) * len(JOINTS)
        else:
            target = tuple(float(v) for v in args["target"])
            if len(target) != len(JOINTS):
                raise ValueError(f"target needs {len(JOINTS)} values")
            self._target = target
        self._skill = skill

    def step(self, inp: PolicyInput) -> SkillStep:
        import numpy as np

        from rplat.schema import ActionChunk

        if self._target is None:
            raise RuntimeError("no skill is running")
        check_input(self.observation_spec(self._skill), inp)
        q = np.asarray(inp.observations[f"{self.arm}/joint_states"], dtype=float)
        gap = np.asarray(self._target) - q
        if np.max(np.abs(gap)) < 1e-6:
            self._target = None
            return SkillStep(chunk=None, done=True, ok=True)
        nxt = q + np.clip(gap, -MAX_STEP, MAX_STEP)
        chunk = ActionChunk(names=self.action_spec(self._skill).names, horizon=1, dt=0.05,
                            data=tuple(float(x) for x in nxt))
        return SkillStep(chunk=chunk, done=False)
