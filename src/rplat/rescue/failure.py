"""The failure judge: why an episode failed, as a tag from a fixed list and a cause in plain words.

It always runs the trivial detector (the ``rule`` judge) and runs any other judge (a learned one) beside it, never in
its place. The outcome is the trivial detector's when they agree; when they disagree, or the trivial detector cannot
tell, the outcome is unknown and the tag ``needs_review``: a person decides, nothing guesses.

Tags, the first that fits (from the facts the episode left):

===============  =======================================================
``stopped``      System 0's stop latch ended it
``aborted``      it ended early on a fault
``stuck``        the stuck monitor fired in it
``failing``      the failing monitor fired in it (System 0 kept changing the policy's rows)
``missed``       it ran to its end without the task done
``needs_review`` the judges disagree, or the evidence does not say
===============  =======================================================

A drift alarm is a warning about the station, not a cause of the episode's failure: it is kept in ``alerts``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

FAILURE_TAGS = ("stopped", "aborted", "stuck", "failing", "missed", "needs_review")


@dataclass(frozen=True)
class FailureLabel:
    """``outcome`` (success, failure, unknown), ``tag`` (one of ``FAILURE_TAGS``; None on success), ``cause`` in
    plain words, and every judge's verdict by name (``verdicts``)."""

    episode_id: str
    outcome: str
    tag: str | None
    cause: str
    verdicts: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    alerts: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "outcome": self.outcome, "tag": self.tag, "cause": self.cause,
                "verdicts": {k: dict(v) for k, v in self.verdicts.items()}, "alerts": list(self.alerts)}


def _tag(facts: Mapping[str, Any]) -> str:
    end, alerts = facts.get("end_reason"), set(facts.get("alerts") or ())
    if end == "stop_latch":
        return "stopped"
    if end == "aborted":
        return "aborted"
    if "stuck" in alerts:
        return "stuck"
    if "failing" in alerts:
        return "failing"
    return "missed"


class FailureJudge:
    """``trivial``: the rule judge (built here when not given). ``learned``: other judges, each run beside it."""

    def __init__(self, learned: Sequence[Any] = (), trivial: Any = None):
        from rplat import slots

        self.trivial = trivial if trivial is not None else slots.create("judge", "rule")
        if getattr(self.trivial, "KIND", None) != "rule":
            raise ValueError("the trivial detector is a rule judge (KIND rule)")
        self.learned = list(learned)
        names = [self._name(j) for j in (self.trivial, *self.learned)]
        if len(set(names)) != len(names):
            raise ValueError(f"two judges share a name: {names}")

    @staticmethod
    def _name(j: Any) -> str:
        return getattr(j, "ADAPTER_NAME", "") or type(j).__name__

    def label(self, episode_id: str, task: str, facts: Mapping[str, Any]) -> FailureLabel:
        from rplat.slots import Evidence

        ev = Evidence(episode_id, task, dict(facts))
        verdicts: dict[str, dict[str, Any]] = {}
        for j in (self.trivial, *self.learned):
            try:
                v = j.judge(ev)
                verdicts[self._name(j)] = {"outcome": v.outcome, "reason": v.reason, "confidence": v.confidence}
            except Exception as e:  # noqa: BLE001 (a judge that fails gives no verdict: unknown, by name)
                verdicts[self._name(j)] = {"outcome": "unknown", "reason": f"{type(e).__name__}: {e}",
                                           "confidence": None}
        alerts = tuple(sorted(set(a for a in (facts.get("alerts") or ()) if isinstance(a, str))))
        base = verdicts[self._name(self.trivial)]
        others = {k: v for k, v in verdicts.items() if k != self._name(self.trivial)}
        if base["outcome"] not in ("success", "failure"):
            return FailureLabel(episode_id, "unknown", "needs_review", f"the trivial detector cannot tell: "
                                f"{base['reason']}", verdicts, alerts)
        off = {k: v for k, v in others.items() if v["outcome"] != base["outcome"]}
        if off:
            said = "; ".join(f"{k} says {v['outcome']} ({v['reason']})" for k, v in sorted(off.items()))
            return FailureLabel(episode_id, "unknown", "needs_review", f"the judges disagree: the trivial detector "
                                f"says {base['outcome']} ({base['reason']}); {said}", verdicts, alerts)
        if base["outcome"] == "success":
            return FailureLabel(episode_id, "success", None, base["reason"], verdicts, alerts)
        return FailureLabel(episode_id, "failure", _tag(facts), base["reason"], verdicts, alerts)


class LabelWriteError(RuntimeError):
    """A label write failed part way. ``written``: what landed before it (the index keeps those)."""

    def __init__(self, message: str, written: list[str]):
        super().__init__(message)
        self.written = written


def record_label(index: Any, label: FailureLabel, *, rescued: bool = False, review: bool = False) -> list[str]:
    """Write the label to the index for a committed episode (``label_committed``): ``validity_flag=needs_review``
    first when a person must review it (the judges cannot tell, or ``review``: the episode's outcome is unknown, as
    for one a stop, a fault or Ctrl-C ended), so a write that fails later never leaves it unflagged,
    ``failure_label`` on a failure or an unknown, a ``label`` per monitor that fired (``alert:<monitor>``) and
    ``rescued`` when a person took over in it. Returns what was written; a failed write raises ``LabelWriteError``
    naming what landed."""
    ep = label.episode_id
    rows: list[tuple[str, str]] = []
    if label.tag == "needs_review" or review:
        rows.append(("validity_flag", "needs_review"))
    if label.tag is not None:
        rows.append(("failure_label", label.tag))
    rows += [("label", f"alert:{a}") for a in label.alerts]
    if rescued:
        rows.append(("label", "rescued"))
    done: list[str] = []
    for key, value in rows:
        try:
            index.label_committed(ep, key, value)
        except Exception as e:
            raise LabelWriteError(f"labelling {ep}: writing {key}={value} failed after {done or 'nothing'}: "
                                  f"{type(e).__name__}: {e}", done) from e
        done.append(f"{key}={value}")
    return done
