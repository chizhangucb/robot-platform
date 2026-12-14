"""In-memory policy: returns a short chunk that walks from the observed joints by a saved step."""
from __future__ import annotations

import json

from rplat.slots import Policy, PolicyInput, check_input, register

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@register("policy", "fake")
class FakePolicy(Policy):
    """Reads one arm's joints and a camera, returns a 4-step chunk. Tests only."""

    CAPABILITIES = frozenset({"chunks", "language", "save"})
    FAKE = True
    HORIZON = 4
    DT = 1 / 30

    def __init__(self, arm: str = "follower", step: float = 0.01):
        self.arm = arm
        self.step = float(step)
        self.calls = 0

    def observation_spec(self):
        from rplat.schema import ObservationPart

        return (ObservationPart(key=f"{self.arm}/joint_states", kind="joint_state", role=self.arm, shape=(6,)),
                ObservationPart(key="cam_top", kind="image", role="cam_top", shape=(48, 64, 3)),
                ObservationPart(key="instruction", kind="language"))

    def action_spec(self):
        from rplat.schema import ActionPart, ActionSpec

        return ActionSpec(parts=[
            ActionPart(arm=self.arm, space="joint_position", reference="absolute", units="rad", components=JOINTS[:5]),
            ActionPart(arm=self.arm, space="gripper", reference="absolute", units="normalized", components=JOINTS[5:]),
        ])

    def load(self, artifact_path: str | None) -> None:
        if artifact_path is None:
            return
        with open(artifact_path) as f:
            body = json.load(f)
        if body.get("kind") != "fake_policy":
            raise ValueError(f"{artifact_path} is not a fake policy artifact")
        self.step = float(body["step"])

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"kind": "fake_policy", "step": self.step}, f)

    def reset(self) -> None:
        self.calls = 0

    def infer(self, inp: PolicyInput):
        import numpy as np

        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)
        self.calls += 1
        q = np.asarray(inp.observations[f"{self.arm}/joint_states"], dtype=float)
        sign = -1.0 if "back" in inp.instruction else 1.0
        rows = [q + sign * self.step * (i + 1) for i in range(self.HORIZON)]
        return ActionChunk(names=self.action_spec().names, horizon=self.HORIZON, dt=self.DT,
                           data=tuple(float(x) for x in np.concatenate(rows)))
