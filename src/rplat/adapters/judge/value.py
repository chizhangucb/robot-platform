"""Value-model judge: a small logistic value function over the end state gives the chance the task is done.

The model reads four features of the episode's end, computed from the facts a sim6 episode records
(``outcome_evidence``): ``dist_xy`` (max-norm distance in metres from the ball to the tray centre in the plane),
``speed`` (the ball's speed, m/s), ``settled`` (seconds the ball has rested in the tray, capped at 1) and ``fell``
(1 when the ball is below the table, else 0). ``p = sigmoid(bias + sum(weight * feature))``.

The default weights are hand-set, not trained. That is why a value judge's verdicts count only after it is
validated against human labels (``rplat judge validate``): validation, not these numbers, decides whether it is
trusted. Pass ``weights`` and ``bias`` to load a fitted model.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from rplat.slots import Evidence, Judge, Verdict, register

FEATURES = ("dist_xy", "speed", "settled", "fell")
DEFAULT_WEIGHTS = {"dist_xy": -100.0, "speed": -200.0, "settled": 8.0, "fell": -20.0}
DEFAULT_BIAS = 2.0
DEFAULT_ABSTAIN = 0.1  # p within 0.5 +- this is too close to call: unknown
SETTLED_CAP_S = 1.0
FELL_Z = -0.01  # a ball centre this far below the table top has fallen off


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _xyz(v: Any, n: int) -> tuple[float, ...] | None:
    if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
        return None
    out = tuple(v)
    if len(out) < n or not all(_finite(x) for x in out[:n]):
        return None
    return tuple(float(x) for x in out)


def features(facts: Mapping[str, Any]) -> tuple[dict[str, float], list[str]]:
    """The model's features from the facts, and the facts that were missing or not finite numbers."""
    missing = []
    ball, tray = _xyz(facts.get("ball_pos"), 3), _xyz(facts.get("tray_pos"), 2)
    if ball is None:
        missing.append("ball_pos")
    if tray is None:
        missing.append("tray_pos")
    speed, settled = facts.get("ball_speed"), facts.get("settled_s")
    if not _finite(speed) or speed < 0:
        missing.append("ball_speed")
    if not _finite(settled) or settled < 0:
        missing.append("settled_s")
    if missing:
        return {}, missing
    assert ball is not None and tray is not None
    return {"dist_xy": max(abs(ball[0] - tray[0]), abs(ball[1] - tray[1])), "speed": float(speed),
            "settled": min(float(settled), SETTLED_CAP_S), "fell": 1.0 if ball[2] < FELL_Z else 0.0}, []


@register("judge", "value")
class ValueJudge(Judge):
    """Success when a logistic value model of the end state says the task is done; unknown when it is too close
    to call or a feature is missing. Counts only once validated."""

    CAPABILITIES = frozenset({"confidence"})
    KIND = "model"

    def __init__(self, weights: Mapping[str, Any] | None = None, bias: Any = DEFAULT_BIAS,
                 abstain: Any = DEFAULT_ABSTAIN):
        w = dict(DEFAULT_WEIGHTS if weights is None else weights)
        unknown = sorted(set(w) - set(FEATURES))
        if unknown:
            raise ValueError(f"unknown value-model features {unknown}; features: {', '.join(FEATURES)}")
        lacking = sorted(set(FEATURES) - set(w))
        if lacking:
            raise ValueError(f"value-model weights must name every feature; missing {lacking}")
        for k, v in w.items():
            if not _finite(v):
                raise ValueError(f"weight {k} must be a finite number, got {v!r}")
        if not _finite(bias):
            raise ValueError(f"bias must be a finite number, got {bias!r}")
        if not _finite(abstain) or not 0 <= abstain < 0.5:
            raise ValueError(f"abstain must be a number in [0, 0.5), got {abstain!r}")
        self.weights = {k: float(w[k]) for k in FEATURES}
        self.bias = float(bias)
        self.abstain = float(abstain)

    def normalized_config(self) -> dict[str, Any]:
        """Its full parameter set, defaults filled in and every number a float: the same model however its config
        spells it (``judge_validation.judge_digest``)."""
        return {"weights": dict(self.weights), "bias": self.bias, "abstain": self.abstain}

    def example_evidence(self) -> list[tuple[Evidence, str]]:
        tray = [0.141, 0.162, 0.0]
        ok = {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": tray, "ball_speed": 0.0, "settled_s": 0.5}
        out = {"ball_pos": [0.20, -0.08, 0.02], "tray_pos": tray, "ball_speed": 0.0, "settled_s": 0.0}
        rolling = {"ball_pos": [0.14, 0.16, 0.024], "tray_pos": tray, "ball_speed": 0.05, "settled_s": 0.0}
        return [(Evidence("ep_0000000000000000", "ball_into_tray", ok), "success"),
                (Evidence("ep_0000000000000001", "ball_into_tray", out), "failure"),
                (Evidence("ep_0000000000000002", "ball_into_tray", rolling), "failure"),
                (Evidence("ep_0000000000000003", "ball_into_tray", {"ball_pos": [0.14, 0.16, 0.024]}), "unknown")]

    def value(self, facts: Mapping[str, Any]) -> float | None:
        """The model's chance that the task is done, or None when a feature is missing."""
        x, missing = features(facts)
        if missing:
            return None
        z = self.bias + sum(self.weights[k] * x[k] for k in FEATURES)
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))

    def judge(self, evidence: Evidence) -> Verdict:
        x, missing = features(evidence.facts)
        if missing:
            return Verdict("unknown", f"the value model needs {', '.join(missing)}", 0.0)
        p = self.value(evidence.facts)
        assert p is not None
        if abs(p - 0.5) <= self.abstain:
            return Verdict("unknown", f"value {p:.3f} is too close to call (within {self.abstain:g} of 0.5)", 0.0)
        out = "success" if p > 0.5 else "failure"
        return Verdict(out, f"value {p:.3f} (ball {x['dist_xy'] * 100:.1f} cm from the tray centre, speed "
                            f"{x['speed']:.3f} m/s, settled {x['settled']:.2f} s)", max(p, 1 - p))
