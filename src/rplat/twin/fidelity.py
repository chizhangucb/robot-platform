"""Fidelity levels L1 to L3, what each may decide, and the verdicts a twin issues.

The level is computed, never typed in. A twin is at the highest level whose requirements it meets:

* L1: rough geometry with default physics. Needs a scene with geometry, physics and camera values. No gate.
* L2: scanned or measured geometry, calibrated cameras, measured physics. Needs the geometry and contact gates.
* L3: splat visuals, identified contact and actuator models. Needs all three gates.

Every sim verdict carries its validity scope (twin, level, scene digest, gates, task, number of trials), so a
number is never read apart from what it is good for. A verdict that needs a higher level than the twin has is
refused. No twin level may decide promotion or safety clearance: those need real trials (ADR 0005, 0006).

"Too good to be true": a perfect result on a task that is hard, or whose hardness nobody stated, is flagged and the
verdict is refused (TooGoodToBeTrue) until a person looks, however few trials it rests on.

Counts and rates are checked where they enter: successes and n are whole numbers with 0 <= successes <= n and n > 0,
a reference rate is a finite number in 0..1, and ``hard`` is True, False or None. A NaN reference rate would compare
false against every threshold and so read as an easy task; it is refused instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rplat.twin._num import finite, whole
from rplat.twin.gates import GATES, TwinState
from rplat.twin.scene import Scene, base_keys

__all__ = ["LEVELS", "DECISIONS", "NEEDS_REAL_TRIALS", "Assessment", "SimVerdict", "VerdictRefused", "assess",
           "issue_verdict", "too_good_flags", "check_result", "TooGoodToBeTrue", "may_decide", "required_level"]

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

HARD_BELOW = 0.8  # a reference success rate at or under this counts as a hard task
FAR_ABOVE_REFERENCE = 0.25  # sim rate this far above the reference rate is flagged too


class VerdictRefused(ValueError):
    """A sim verdict the twin may not issue."""


class TooGoodToBeTrue(VerdictRefused):
    """A result that looks too good for its task; a person looks before it counts as a verdict."""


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
    passed = state.held_gates(scene)
    level, blockers = None, {}
    gone = sorted(base_keys(scene.twin_of) - set(scene.values))
    if gone:  # every level covers the station's whole base scene: deleting values cannot raise a level
        blockers["L1"] = [f"scene is missing {len(gone)} base values: {', '.join(gone[:3])}" + (" ..." if len(gone) > 3 else "")]
        return Assessment(scene.twin_of, digest, None, passed, state.stale_gates(digest), blockers)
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


def check_result(successes: Any, n: Any, hard: Any = None, reference_rate: Any = None) -> tuple[int, int, float | None]:
    """Refuse (``VerdictRefused``) counts, hardness or a reference rate that cannot be judged, through the shared
    number check (``rplat.twin._num``: NumPy numbers count, bools and text do not). Returns successes, n and the
    rate as plain Python numbers."""
    s, total = whole(successes), whole(n)
    if s is None or total is None or total <= 0 or not 0 <= s <= total:
        raise VerdictRefused(f"a sim result needs whole numbers 0 <= successes <= n and n > 0, got {successes!r}/{n!r}")
    if hard is not None and not isinstance(hard, bool):
        raise VerdictRefused(f"hard must be True, False or None, got {hard!r}")
    rate = None
    if reference_rate is not None:
        rate = finite(reference_rate)
        if rate is None or not 0.0 <= rate <= 1.0:
            raise VerdictRefused(f"a reference rate must be a finite number in 0..1, got {reference_rate!r}")
    return s, total, rate


def _name(x: Any) -> str | None:
    """A name with its surrounding blanks stripped, or None when nothing is left or it is not text."""
    return (x.strip() or None) if isinstance(x, str) else None


def too_good_flags(successes: int, n: int, *, hard: bool | None = None, reference_rate: float | None = None) -> tuple[str, ...]:
    """Reasons a sim result looks too good. A task is hard when the caller says so or its reference rate (a real or
    scripted baseline) is at or under ``HARD_BELOW``; either is enough, and ``hard=False`` against a low reference is
    still hard. A task counts as easy only with a reference rate above ``HARD_BELOW``; with no reference rate, a
    perfect result has unknown hardness and is flagged too. Few trials do not excuse a flag: 2/2 on a hard task is
    as much a reason to look as 30/30. Bad numbers are refused (``check_result``), never read as easy."""
    successes, n, reference_rate = check_result(successes, n, hard, reference_rate)
    flags = []
    rate = successes / n
    if hard or (reference_rate is not None and reference_rate <= HARD_BELOW):
        known = "hard"
    elif reference_rate is not None:
        known = "easy"
    else:
        known = "unknown"
    if successes == n and known != "easy":
        flags.append("perfect_on_hard_task" if known == "hard" else "perfect_hardness_unknown")
    if reference_rate is not None and rate - reference_rate > FAR_ABOVE_REFERENCE:
        flags.append("far_above_reference")
    return tuple(flags)


@dataclass(frozen=True)
class SimVerdict:
    """A sim result with the scope it is valid in. A flagged result never becomes a verdict: it is refused.

    Building one, whether ``issue_verdict`` does it or a saved verdict is rebuilt, runs the same checks: the too-good
    check is re-run from the stored counts, hardness and reference rate, and the scope is re-derived. Stored flags or a
    stored scope that disagree with them are refused, never trusted."""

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
    hard: bool | None = None  # what the too-good check was run with, kept so a rebuild runs it again
    reference_rate: float | None = None

    def __post_init__(self) -> None:
        """A verdict cannot claim more than its own fields allow: the decision's level, a twin level at or above it,
        the scene digest it was earned on, the gates that level requires (passed in order), sound counts, and no flags
        (a flagged result is refused, never held as a verdict)."""
        need = required_level(self.decision)
        if self.required_level != need:
            raise VerdictRefused(f"{self.decision} needs {need}, not {self.required_level!r}")
        if self.twin_level not in LEVELS or LEVELS.index(self.twin_level) < LEVELS.index(need):
            raise VerdictRefused(f"{self.decision} needs a twin at {need} or better, got {self.twin_level!r}")
        if not isinstance(self.scene_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.scene_digest):
            raise VerdictRefused(f"a verdict names the scene it was earned on (a sha256 digest), got {self.scene_digest!r}")
        if _name(self.twin_of) is None:
            raise VerdictRefused(f"a verdict names the station its twin copies, got {self.twin_of!r}")
        if self.twin_id is not None and _name(self.twin_id) is None:
            raise VerdictRefused(f"a twin id, when given, is a name, got {self.twin_id!r}")
        gates = tuple(self.gates_passed) if isinstance(self.gates_passed, (tuple, list)) else None
        need_gates = LEVEL_GATES[self.twin_level]
        if gates is None or gates != GATES[:len(gates)] or gates[:len(need_gates)] != need_gates:
            raise VerdictRefused(f"a twin at {self.twin_level} has passed {', '.join(need_gates) or 'no gates'} in order; "
                                 f"this verdict lists {self.gates_passed!r}")
        if _name(self.task) is None:
            raise VerdictRefused(f"a verdict names the task it was earned on, got {self.task!r}")
        successes, n, rate = check_result(self.successes, self.n, self.hard, self.reference_rate)
        for f, v in (("twin_of", _name(self.twin_of)), ("task", _name(self.task)), ("successes", successes), ("n", n),
                     ("gates_passed", tuple(self.gates_passed)), ("reference_rate", rate)):
            object.__setattr__(self, f, v)  # stripped names and plain Python numbers
        flags = too_good_flags(successes, n, hard=self.hard, reference_rate=rate)
        if flags:
            raise TooGoodToBeTrue(f"{successes}/{n} on {self.task} looks too good to be true ({', '.join(flags)}); "
                                  "state the task's hardness and a real reference rate, and have a person look")
        if not isinstance(self.flags, (tuple, list)) or tuple(self.flags):
            raise VerdictRefused(f"stored flags {self.flags!r} do not match the result, which raises none")
        object.__setattr__(self, "flags", ())
        scope = (f"valid for {self.decision} on {self.task} at {self.twin_level} (twin of {self.twin_of}, scene "
                 f"{self.scene_digest[:12]}, gates {', '.join(self.gates_passed) or 'none'}), "
                 f"{successes}/{n} trials; not valid for promotion or any decision above {self.twin_level}")
        if self.scope not in ("", scope):
            raise VerdictRefused(f"stored scope {self.scope!r} does not match the verdict's fields")
        object.__setattr__(self, "scope", scope)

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
                "rate": self.rate, "flags": list(self.flags), "accepted": self.accepted, "scope": self.scope,
                "hard": self.hard, "reference_rate": self.reference_rate}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SimVerdict":
        """Rebuild a saved verdict (``to_dict``). It goes through the same checks as issuing; the derived ``rate`` and
        ``accepted`` must match what the stored numbers give."""
        body = {k: v for k, v in d.items() if k not in ("rate", "accepted")}
        try:
            v = cls(**body)
        except TypeError as e:
            raise VerdictRefused(f"not a saved verdict ({e})") from None
        if d.get("rate", v.rate) != v.rate or d.get("accepted", True) is not True:
            raise VerdictRefused(f"stored rate {d.get('rate')!r} or accepted {d.get('accepted')!r} do not match the verdict")
        return v


def issue_verdict(scene: Scene, state: TwinState, decision: str, *, task: str, successes: int, n: int,
                  twin_id: str | None = None, hard: bool | None = None, reference_rate: float | None = None) -> SimVerdict:
    """A verdict the twin may issue, with its validity scope. The level is assessed here from the scene and the gate
    record, never taken from the caller. Refused (``VerdictRefused``) when the decision needs a higher level, and
    refused as ``TooGoodToBeTrue`` when the result is flagged."""
    if _name(task) is None:
        raise VerdictRefused(f"a verdict names the task it was earned on, got {task!r}")
    task = _name(task)
    successes, n, reference_rate = check_result(successes, n, hard, reference_rate)
    assessment = assess(scene, state)
    need = required_level(decision)
    if assessment.level is None or LEVELS.index(assessment.level) < LEVELS.index(need):
        raise VerdictRefused(f"{decision} needs a twin at {need} or better; this twin of {assessment.twin_of} is at "
                             f"{assessment.level_name}. Still lacking for {need}: "
                             + "; ".join(assessment.blockers.get(need, assessment.blockers.get("L1", ["a lower level first"]))))
    # one path: the too-good check and the scope live in SimVerdict, so issuing and rebuilding cannot diverge
    return SimVerdict(decision, need, twin_id, assessment.twin_of, assessment.level, assessment.scene_digest,
                      assessment.gates_passed, task, successes, n, hard=hard, reference_rate=reference_rate)
