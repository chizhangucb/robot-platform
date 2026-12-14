"""Fidelity levels L1 to L3, what each may decide, and the verdicts a twin issues.

The level is computed, never typed in. A twin is at the highest level whose requirements it meets:

* L1: rough geometry with default physics. Needs a scene with geometry, physics and camera values. No gate.
* L2: scanned or measured geometry, calibrated cameras, measured physics. Needs the geometry and contact gates.
* L3: splat visuals, identified contact and actuator models. Needs all three gates.

Every sim verdict carries its validity scope (twin, level, scene digest, gates, task, number of trials), so a
number is never read apart from what it is good for. A verdict that needs a higher level than the twin has is
refused. No twin level may decide promotion or safety clearance: those need real trials (ADR 0005, 0006).

"Too good to be true": a perfect result on a task that is hard, or whose hardness nobody stated, is flagged and the
verdict is not accepted until a person looks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rplat.twin.gates import GATES, TwinState
from rplat.twin.scene import Scene

__all__ = ["LEVELS", "DECISIONS", "NEEDS_REAL_TRIALS", "Assessment", "SimVerdict", "VerdictRefused", "assess",
           "issue_verdict", "too_good_flags", "may_decide", "required_level"]

LEVELS = ("L1", "L2", "L3")
LEVEL_GATES: dict[str, tuple[str, ...]] = {"L1": (), "L2": GATES[:2], "L3": GATES}
#: weakest evidence rank each section may hold at a level (scene.SOURCE_TAGS ranks); a section not listed is free
LEVEL_RANKS: dict[str, dict[str, int]] = {
    "L1": {},
    "L2": {"geometry": 2, "physics": 2, "cameras": 2},
    "L3": {"geometry": 2, "physics": 3, "cameras": 2, "visual": 3},
}
LEVEL_SECTIONS: dict[str, tuple[str, ...]] = {"L1": ("geometry", "physics", "cameras"),
                                              "L2": ("geometry", "physics", "cameras"),
                                              "L3": ("geometry", "physics", "cameras", "visual")}

#: decision -> the lowest level that may take it
DECISIONS: dict[str, str] = {
    "pipeline_check": "L1",
    "reachability": "L1",
    "scripted_baseline_smoke": "L1",
    "contact_outcome": "L2",
    "state_policy_ranking": "L2",
    "failure_reproduction": "L2",
    "image_policy_ranking": "L3",
    "cotraining_data": "L3",
}
#: decisions no twin may take at any level
NEEDS_REAL_TRIALS = frozenset({"promotion", "safety_clearance"})

PERFECT_MIN_TRIALS = 5  # fewer trials than this and a perfect score is not remarkable
HARD_BELOW = 0.8  # a reference success rate at or under this counts as a hard task
FAR_ABOVE_REFERENCE = 0.25  # sim rate this far above the reference rate is flagged too


class VerdictRefused(ValueError):
    """A sim verdict the twin may not issue."""


@dataclass(frozen=True)
class Assessment:
    twin_of: str
    scene_digest: str
    level: str | None  # None: not even L1 (scene incomplete)
    gates_passed: tuple[str, ...]
    stale_gates: tuple[str, ...]
    blockers: dict[str, list[str]]  # level -> what it still lacks, for each level above the current one

    @property
    def level_name(self) -> str:
        return self.level or "none"


def _lacks(level: str, scene: Scene, passed: tuple[str, ...]) -> list[str]:
    out = []
    for sec in LEVEL_SECTIONS[level]:
        if scene.min_rank(sec) is None:
            out.append(f"scene has no {sec} values")
    for sec, need in LEVEL_RANKS[level].items():
        rank = scene.min_rank(sec)
        if rank is not None and rank < need:
            weak = sorted(k for k, v in scene.section(sec).items() if v.source.rank < need)
            out.append(f"{sec} values need sources of rank {need} or better; weak: {', '.join(weak[:3])}"
                       + (f" and {len(weak) - 3} more" if len(weak) > 3 else ""))
    out += [f"{g} gate not passed" for g in LEVEL_GATES[level] if g not in passed]
    return out


def assess(scene: Scene, state: TwinState) -> Assessment:
    digest = scene.digest()
    passed = state.passed_gates(digest)
    level, blockers = None, {}
    for lv in LEVELS:
        lacks = _lacks(lv, scene, passed)
        if lacks:
            blockers[lv] = lacks
            break  # a level needs the one below it; later levels are not asked
        level = lv
    return Assessment(scene.twin_of, digest, level, passed, state.stale_gates(digest), blockers)


def required_level(decision: str) -> str:
    if decision in NEEDS_REAL_TRIALS:
        raise VerdictRefused(f"{decision} needs real trials on the real station; no twin level may decide it")
    try:
        return DECISIONS[decision]
    except KeyError:
        raise VerdictRefused(f"unknown decision {decision!r}; decisions: {', '.join(sorted({*DECISIONS, *NEEDS_REAL_TRIALS}))}") from None


def may_decide(level: str | None) -> dict[str, bool]:
    """Every decision a twin could be asked for, and whether this level allows it. Real-trial decisions are False."""
    rank = LEVELS.index(level) if level else -1
    out = {d: LEVELS.index(lv) <= rank for d, lv in DECISIONS.items()}
    out.update({d: False for d in sorted(NEEDS_REAL_TRIALS)})
    return out


def too_good_flags(successes: int, n: int, *, hard: bool | None = None, reference_rate: float | None = None) -> tuple[str, ...]:
    """Reasons a sim result looks too good. ``hard`` says the task is hard; when it is None the reference rate (a real
    or scripted baseline) decides, and when neither is given hardness is unknown."""
    flags = []
    rate = successes / n if n else 0.0
    is_hard = hard if hard is not None else (reference_rate <= HARD_BELOW if reference_rate is not None else None)
    if n >= PERFECT_MIN_TRIALS and successes == n:
        if is_hard:
            flags.append("perfect_on_hard_task")
        elif is_hard is None:
            flags.append("perfect_hardness_unknown")
    if reference_rate is not None and n >= PERFECT_MIN_TRIALS and rate - reference_rate > FAR_ABOVE_REFERENCE:
        flags.append("far_above_reference")
    return tuple(flags)


@dataclass(frozen=True)
class SimVerdict:
    """A sim result with the scope it is valid in. ``accepted`` is False while a too-good flag stands."""

    decision: str
    required_level: str
    twin_id: str | None
    twin_of: str
    twin_level: str
    scene_digest: str
    gates_passed: tuple[str, ...]
    task: str
    successes: int
    n: int
    flags: tuple[str, ...] = ()
    scope: str = field(default="")

    @property
    def rate(self) -> float:
        return self.successes / self.n

    @property
    def accepted(self) -> bool:
        return not self.flags

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision, "required_level": self.required_level, "twin_id": self.twin_id,
                "twin_of": self.twin_of, "twin_level": self.twin_level, "scene_digest": self.scene_digest,
                "gates_passed": list(self.gates_passed), "task": self.task, "successes": self.successes, "n": self.n,
                "rate": self.rate, "flags": list(self.flags), "accepted": self.accepted, "scope": self.scope}


def issue_verdict(assessment: Assessment, decision: str, *, task: str, successes: int, n: int, twin_id: str | None = None,
                  hard: bool | None = None, reference_rate: float | None = None) -> SimVerdict:
    """A verdict the twin may issue, with its validity scope, or ``VerdictRefused``."""
    need = required_level(decision)
    if assessment.level is None or LEVELS.index(assessment.level) < LEVELS.index(need):
        raise VerdictRefused(f"{decision} needs a twin at {need} or better; this twin of {assessment.twin_of} is at "
                             f"{assessment.level_name}. Still lacking for {need}: "
                             + "; ".join(assessment.blockers.get(need, ["a lower level first"])))
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or not isinstance(successes, int) or not 0 <= successes <= n:
        raise VerdictRefused(f"a verdict needs 0 <= successes <= n and n > 0, got {successes}/{n}")
    flags = too_good_flags(successes, n, hard=hard, reference_rate=reference_rate)
    scope = (f"valid for {decision} on {task} at {assessment.level} (twin of {assessment.twin_of}, scene "
             f"{assessment.scene_digest[:12]}, gates {', '.join(assessment.gates_passed) or 'none'}), "
             f"{successes}/{n} trials; not valid for promotion or any decision above {assessment.level}")
    return SimVerdict(decision, need, twin_id, assessment.twin_of, assessment.level, assessment.scene_digest,
                      assessment.gates_passed, task, successes, n, flags, scope)
