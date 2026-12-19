"""Inputs built from an observation spec, for the policy and skills conformance tests."""

import numpy as np

from rplat.slots import PolicyInput


def zeros_for(spec, instruction: str = "pick the ball") -> PolicyInput:
    obs = {}
    for p in spec:
        if p.kind == "language":
            continue
        dtype = np.uint8 if p.kind == "image" else np.float32
        lead = (p.history,) if getattr(p, "history", 1) > 1 else ()
        obs[p.key] = np.zeros(lead + tuple(p.shape), dtype=dtype)
    return PolicyInput(observations=obs, instruction=instruction, time_ns=1)
