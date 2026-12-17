"""A policy as a skill: one learned (or scripted) policy run until the arm settles.

A policy has no postcondition of its own, so this skill's is stated plainly: done and ``ok`` once the arm has moved
less than ``settle_tol`` (every joint, between two steps) for ``settle_steps`` steps in a row; done and not ok when
``max_steps`` run out first. The policy is given (``policy``, already loaded: the cell opens a checkpoint with its
checks) or built by name from the policy slot (``policy_adapter`` with ``policy_config``, loaded with no artifact).
The skill's specs are the policy's. ``reset`` runs at every start, so no state carries from one run to the next.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rplat.slots import PolicyInput, Skills, SkillSpec, SkillStep, check_input, register


@register("skills", "policy_skill")
class PolicySkill(Skills):
    """One policy run as a skill until the arm settles or its step budget runs out."""

    CAPABILITIES = frozenset({"policy_backed"})

    def __init__(self, policy: Any = None, skill: str = "policy", description: str = "",
                 policy_adapter: str | None = None, policy_config: Mapping[str, Any] | None = None,
                 settle_tol: float = 1e-3, settle_steps: int = 5, max_steps: int = 2000):
        from rplat import slots

        if policy is not None and policy_adapter is not None:
            raise ValueError("give a policy or a policy_adapter, not both")
        if policy is None:
            policy = slots.create("policy", policy_adapter or "scripted", **dict(policy_config or {}))
            policy.load(None)
        if not isinstance(skill, str) or not skill:
            raise ValueError("a policy skill needs a name (skill)")
        if isinstance(settle_tol, bool) or not isinstance(settle_tol, (int, float)) or not (
                math.isfinite(settle_tol) and settle_tol > 0):
            raise ValueError(f"settle_tol must be a finite number > 0, got {settle_tol!r}")
        for what, v in (("settle_steps", settle_steps), ("max_steps", max_steps)):
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{what} must be a whole number >= 1, got {v!r}")
        self.policy, self.name = policy, skill
        self.description = description or f"run policy {getattr(type(policy), 'ADAPTER_NAME', '') or skill} " \
                                          "until the arm settles"
        self.settle_tol, self.settle_steps, self.max_steps = float(settle_tol), settle_steps, max_steps
        self._run: dict[str, Any] | None = None

    def skills(self) -> tuple[SkillSpec, ...]:
        return (SkillSpec(self.name, self.description),)

    def _known(self, skill: str) -> None:
        if skill != self.name:
            raise KeyError(f"no skill {skill!r}")

    def observation_spec(self, skill: str):
        self._known(skill)
        return tuple(self.policy.observation_spec())

    def action_spec(self, skill: str):
        self._known(skill)
        return self.policy.action_spec()

    def start(self, skill: str, args: Mapping[str, Any]) -> None:
        self._known(skill)
        if not isinstance(args, Mapping) or args:
            raise ValueError(f"skill {skill!r} takes no args")
        self.policy.reset()
        self._run = {"prev": None, "still": 0, "steps": 0}

    def step(self, inp: PolicyInput) -> SkillStep:
        import numpy as np

        if self._run is None:
            raise RuntimeError("no skill is running")
        check_input(self.observation_spec(self.name), inp)
        state = [p.key for p in self.observation_spec(self.name) if p.kind == "joint_state"]
        if not state:
            raise RuntimeError(f"policy skill {self.name!r}: the policy reads no joint state, so it cannot tell "
                               "when the arm settles")
        q = np.concatenate([np.asarray(inp.observations[k], dtype=float).reshape(-1) for k in state])
        run = self._run
        if run["prev"] is not None and float(np.max(np.abs(q - run["prev"]))) < self.settle_tol:
            run["still"] += 1
        else:
            run["still"] = 0
        run["prev"] = q
        if run["still"] >= self.settle_steps:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=True)
        if run["steps"] >= self.max_steps:
            self._run = None
            return SkillStep(chunk=None, done=True, ok=False)
        run["steps"] += 1
        return SkillStep(chunk=self.policy.infer(inp), done=False)
