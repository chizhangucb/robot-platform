"""Judge validation: a judge's verdicts count only after they agree with a reference on sessions kept apart from
scoring.

Data shape:

- A judge is a ``Judge`` record (``rplat.schema``): ``adapter`` names a registered judge adapter, ``config`` its
  settings, ``kind`` must be the adapter's own ``KIND``. ``validated`` and ``validation_evidence`` are written here
  and nowhere else.
- A reference is a judge whose kind is ``ground_truth`` (the simulator's own positions) or ``person`` (a person's
  label). A reference counts as it is: it is what others are validated against.
- Validation runs the judge and the reference over every episode of the named sessions, from the evidence the index
  holds (``evidence_from_index``): the episode's end reason, the outcome facts its file recorded at the end
  (``outcome_evidence``), the monitors that fired and the outcome a named person gave it. The judge never sees the
  reference's own facts (``REFERENCE_ONLY_FACTS``). An episode the reference cannot call is left out and counted; one
  the judge cannot call (or raises on) counts as a disagreement.
- It passes when the reference saw both outcomes, the lower end of the Wilson interval of the agreement is at least
  ``min_agreement``, and on each outcome the judge agrees at least that often. The whole report, with its digest,
  is written into the judge record (``validation_evidence``) in one conditional write, then logged as a
  ``judge_validation`` event for history.
- ``standing`` is what a comparison asks: does this judge count for these trials? A judge counts when it is a
  reference, or its stored validation passed, still matches its record (adapter, config, the adapter's code and the
  reference's code, by digest) and none of the trials it scored ran in a session it was validated on. Validation
  refuses, the other way round, sessions holding trials this judge already scored.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["REFERENCE_KINDS", "REFERENCE_ONLY_FACTS", "EVENT", "ValidationRefused", "Item", "ValidationReport",
           "JudgeStanding", "adapter_for", "judge_digest", "adapter_digest", "evidence_from_index", "measure",
           "validate", "record", "standing", "sessions_scored_by", "parse_evidence"]

REFERENCE_KINDS = frozenset({"ground_truth", "person"})
#: facts only a reference may read: a person's label and the station's own verdict
REFERENCE_ONLY_FACTS = ("human_label", "labeler", "outcome")
EVENT = "judge_validation"
DEFAULT_MIN_AGREEMENT = 0.9
DEFAULT_LEVEL = 0.95
SHOWN_DISAGREEMENTS = 20


class ValidationRefused(ValueError):
    """Validation could not run, or a judge cannot be built from its record. Names why."""


@dataclass(frozen=True)
class Item:
    """One episode to validate on: where it ran and the evidence about it."""

    episode_id: str
    session_id: str
    evidence: Any  # rplat.slots.Evidence


def _plain(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_plain(x) for x in (sorted(v) if isinstance(v, (set, frozenset)) else v)]
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)  # never silently a number
    return v


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(_plain(obj), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def judge_digest(rec: Any) -> str:
    """What a validation is bound to on the record: adapter, kind and config."""
    return _digest({"adapter": rec.adapter, "kind": rec.kind, "config": rec.config})


def adapter_digest(cls: type) -> str:
    """The digest of the source file the adapter class lives in, so a change to its code voids a validation."""
    try:
        path = inspect.getsourcefile(cls)
        if path is None:
            raise TypeError("no source file")
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except (OSError, TypeError) as e:
        raise ValidationRefused(f"the code of judge adapter {getattr(cls, 'ADAPTER_NAME', cls)!r} cannot be read "
                                f"to hash it: {e}") from None


def adapter_for(rec: Any) -> Any:
    """The judge adapter a ``Judge`` record names, built with its config. Refused (``ValidationRefused``) when the
    adapter is unknown, its kind is not the record's, or its config does not build."""
    from rplat import slots

    if not isinstance(rec.adapter, str) or not rec.adapter:
        raise ValidationRefused(f"judge {rec.id} names no adapter")
    try:
        cls = slots.get("judge", rec.adapter)
    except KeyError:
        raise ValidationRefused(f"judge {rec.id} names adapter {rec.adapter!r}, which is not a judge adapter") from None
    if cls.KIND != rec.kind:
        raise ValidationRefused(f"judge {rec.id} says kind {rec.kind!r}, its adapter {rec.adapter!r} is "
                                f"{cls.KIND!r}")
    try:
        return cls(**dict(rec.config))
    except Exception as e:  # noqa: BLE001 (a config that does not build is a refusal, named)
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} refuses its config: "
                                f"{type(e).__name__}: {e}") from None


# ---------------------------------------------------------------- evidence


def evidence_from_index(idx: Any, session_ids: Sequence[str], workspace_id: str, *, meta: Any = None) -> list[Item]:
    """One item per episode of each session, in session then episode order. A session not in the index, in another
    workspace, or not sealed is refused by name, and so is an episode with more than one end. With ``meta`` the
    task's success rule is added (``success_criteria``) when the episode names its task."""
    from rplat.schema import Task
    from rplat.slots import Evidence

    if not session_ids:
        raise ValidationRefused("name at least one session to validate on")
    labels: dict[str, dict[str, Any]] = {}
    for row in sorted(idx.rows("label"), key=lambda r: r["time_ns"]):
        if row["key"] == "outcome" and row.get("member_id"):  # a person's call; the system's own has no member
            labels[row["episode_id"]] = row
    items: list[Item] = []
    seen: set[str] = set()
    for sid in session_ids:
        if sid in seen:
            continue
        seen.add(sid)
        try:
            ses = idx.session(sid)
        except KeyError:
            raise ValidationRefused(f"no session {sid} in the index") from None
        if ses.workspace_id != workspace_id:
            raise ValidationRefused(f"session {sid} is in workspace {ses.workspace_id}, the judge is in "
                                    f"{workspace_id}")
        if ses.sealed is not True:
            raise ValidationRefused(f"session {sid} is not sealed: its file may be incomplete")
        ends: dict[str, list[Mapping[str, Any]]] = {}
        for e in idx.events(sid, type="episode_end"):
            ends.setdefault(e.episode_id or e.data.get("episode_id"), []).append(e.data)
        alerts: dict[str, set[str]] = {}
        for e in idx.events(sid, type="monitor_alert"):
            if e.episode_id and isinstance(e.data.get("monitor"), str):
                alerts.setdefault(e.episode_id, set()).add(e.data["monitor"])
        eps = sorted(idx.episodes(sid), key=lambda e: e.index)
        if not eps:
            raise ValidationRefused(f"session {sid} has no episodes")
        for ep in eps:
            got = ends.get(ep.id, [])
            if len(got) > 1:
                raise ValidationRefused(f"episode {ep.id} has {len(got)} ends in session {sid}: ambiguous")
            facts: dict[str, Any] = {}
            ev = got[0].get("outcome_evidence") if got else None
            if isinstance(ev, Mapping):
                facts.update(_plain(ev))
            facts["end_reason"] = ep.end_reason
            facts["alerts"] = sorted(alerts.get(ep.id, set()))
            lab = labels.get(ep.id)
            if lab is not None:
                facts["human_label"], facts["labeler"] = lab["value"], lab["member_id"]
            if meta is not None and ep.task_id:
                task = meta.try_get(Task, ep.task_id)
                if task is not None:
                    facts["success_criteria"] = task.success_criteria
            items.append(Item(ep.id, sid, Evidence(ep.id, _task_key(ep, meta), facts)))
    return items


def _task_key(ep: Any, meta: Any) -> str:
    from rplat.schema import Task

    if meta is not None and ep.task_id:
        task = meta.try_get(Task, ep.task_id)
        if task is not None:
            return task.key
    return ep.task_id or "unknown_task"


# ---------------------------------------------------------------- measuring agreement


@dataclass(frozen=True)
class ValidationReport:
    judge_id: str
    adapter: str
    kind: str
    config_digest: str
    adapter_digest: str
    reference: str
    reference_kind: str
    reference_digest: str
    session_ids: tuple[str, ...]
    session_digests: Mapping[str, str]
    evidence_digest: str
    n_items: int
    n_scored: int  # the reference called it
    n_agree: int
    n_judge_unknown: int  # the judge could not call it (counted as a disagreement)
    n_reference_unknown: int  # left out
    agreement: float | None
    interval: tuple[float, float]
    level: float
    min_agreement: float
    per_class: Mapping[str, Mapping[str, int]]
    disagreements: tuple[Mapping[str, str], ...]
    passed: bool
    reasons: tuple[str, ...]
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {k: _plain(getattr(self, k)) for k in self.__dataclass_fields__}

    @property
    def digest(self) -> str:
        return _digest(self.to_dict())

    def text(self) -> str:
        lo, hi = self.interval
        agree = "n/a" if self.agreement is None else f"{self.agreement:.3f}"
        lines = [f"judge {self.judge_id} ({self.adapter}, {self.kind}) against {self.reference} "
                 f"({self.reference_kind}) on {len(self.session_ids)} session(s), {self.n_items} episodes",
                 f"  agrees on {self.n_agree} of {self.n_scored} the reference called; agreement {agree}, "
                 f"{self.level:.0%} interval [{lo:.3f}, {hi:.3f}]; needs {self.min_agreement:g}",
                 f"  judge could not call {self.n_judge_unknown} (counted as disagreements); reference could not "
                 f"call {self.n_reference_unknown} (left out)"]
        for cls in ("success", "failure"):
            c = self.per_class.get(cls, {"n": 0, "agree": 0})
            lines.append(f"  on {cls}: agrees {c['agree']} of {c['n']}")
        for d in self.disagreements:
            lines.append(f"  disagrees on {d['episode_id']}: judge {d['judge']}, reference {d['reference']}")
        lines.append("VALIDATED: its verdicts now count" if self.passed else
                     "NOT VALIDATED: " + "; ".join(self.reasons))
        return "\n".join(lines)


def measure(judge: Any, reference: Any, items: Sequence[Item], *, min_agreement: float = DEFAULT_MIN_AGREEMENT,
            level: float = DEFAULT_LEVEL) -> dict[str, Any]:
    """Run both over the items and count. Pure: returns the numbers, the pass decision and its reasons."""
    from dataclasses import replace

    from rplat.eval.stats import wilson

    for name, v in (("min_agreement", min_agreement), ("level", level)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < 1:
            raise ValidationRefused(f"{name} must be a number strictly between 0 and 1, got {v!r}")
    n_scored = n_agree = n_judge_unknown = n_ref_unknown = 0
    per = {"success": {"n": 0, "agree": 0}, "failure": {"n": 0, "agree": 0}}
    disagree: list[dict[str, str]] = []
    for it in items:
        try:
            ref = reference.judge(it.evidence).outcome
        except Exception:  # noqa: BLE001 (a reference that cannot call it leaves the episode out, counted)
            ref = "unknown"
        if ref not in ("success", "failure"):
            n_ref_unknown += 1
            continue
        hidden = {k: v for k, v in it.evidence.facts.items() if k not in REFERENCE_ONLY_FACTS}
        try:
            got = judge.judge(replace(it.evidence, facts=hidden)).outcome
        except Exception as e:  # noqa: BLE001 (a judge that raises gave no verdict: a disagreement, named)
            got = f"error {type(e).__name__}"
        n_scored += 1
        per[ref]["n"] += 1
        if got == ref:
            n_agree += 1
            per[ref]["agree"] += 1
        else:
            if got not in ("success", "failure"):
                n_judge_unknown += 1
            disagree.append({"episode_id": it.episode_id, "judge": got, "reference": ref})
    lo, hi = wilson(n_agree, n_scored, level)
    reasons = []
    if n_scored == 0:
        reasons.append("the reference called no episode")
    else:
        missing = [c for c in ("success", "failure") if per[c]["n"] == 0]
        if missing:
            reasons.append(f"the reference saw no {missing[0]}: a judge is not validated on one outcome")
        if lo < min_agreement:
            reasons.append(f"the agreement interval's lower end {lo:.3f} is under {min_agreement:g}")
        for c in ("success", "failure"):
            n, k = per[c]["n"], per[c]["agree"]
            if n and k / n < min_agreement:
                reasons.append(f"on {c} episodes it agrees {k} of {n} ({k / n:.3f}), under {min_agreement:g}")
    return {"n_items": len(items), "n_scored": n_scored, "n_agree": n_agree, "n_judge_unknown": n_judge_unknown,
            "n_reference_unknown": n_ref_unknown, "agreement": n_agree / n_scored if n_scored else None,
            "interval": (lo, hi), "level": float(level), "min_agreement": float(min_agreement), "per_class": per,
            "disagreements": tuple(disagree[:SHOWN_DISAGREEMENTS]), "passed": not reasons,
            "reasons": tuple(reasons)}


def validate(rec: Any, reference_name: str, items: Sequence[Item], *, session_digests: Mapping[str, str],
             min_agreement: float = DEFAULT_MIN_AGREEMENT, level: float = DEFAULT_LEVEL) -> ValidationReport:
    """Validate the judge ``rec`` (a ``Judge`` record) against the reference adapter ``reference_name`` on
    ``items``. Refused when the reference is not a reference kind, or is the judge itself."""
    from rplat import slots

    judge = adapter_for(rec)
    try:
        ref_cls = slots.get("judge", reference_name)
    except KeyError:
        raise ValidationRefused(f"no judge adapter {reference_name!r} to validate against") from None
    if ref_cls.KIND not in REFERENCE_KINDS:
        raise ValidationRefused(f"{reference_name} is a {ref_cls.KIND} judge; a reference is "
                                f"{' or '.join(sorted(REFERENCE_KINDS))}")
    if ref_cls.ADAPTER_NAME == rec.adapter:
        raise ValidationRefused(f"judge {rec.id} is the reference itself ({reference_name})")
    reference = ref_cls()
    sids = tuple(dict.fromkeys(it.session_id for it in items))
    if set(sids) != set(session_digests):
        raise ValidationRefused("the session digests do not name exactly the sessions validated on")
    ev = _digest([[it.episode_id, it.session_id, it.evidence.task, it.evidence.facts] for it in items])
    got = measure(judge, reference, items, min_agreement=min_agreement, level=level)
    return ValidationReport(judge_id=rec.id, adapter=rec.adapter, kind=rec.kind, config_digest=judge_digest(rec),
                            adapter_digest=adapter_digest(type(judge)), reference=reference_name,
                            reference_kind=ref_cls.KIND, reference_digest=adapter_digest(ref_cls), session_ids=sids,
                            session_digests=dict(session_digests), evidence_digest=ev, **got)


def sessions_scored_by(meta: Any, idx: Any, judge_id: str) -> dict[str, list[str]]:
    """Session id -> the trials in it that a plan judged by ``judge_id`` scored."""
    from rplat.schema import Trial, TrialPlan

    out: dict[str, list[str]] = {}
    for plan in meta.all(TrialPlan):
        if plan.judge_id != judge_id:
            continue
        for t in meta.find(Trial, plan_id=plan.id):
            if t.episode_id is None:
                continue
            try:
                sid = idx.episode(t.episode_id).session_id
            except KeyError:
                continue  # not in the index: so in no session validation can read either
            out.setdefault(sid, []).append(t.id)
    return out


def record(meta: Any, rec_version: tuple[Any, int | None], report: ValidationReport) -> tuple[Any, Any, str]:
    """Set the judge's standing from the report in one write: the whole report, with its digest, goes into the
    record's ``validation_evidence`` and ``validated`` is set from it (a failed validation clears it). The write lands
    only if nobody changed the record since it was read (``rec_version`` from ``get_versioned``; ``StaleVersion``
    otherwise, and nothing is written). A version of None is a judge not stored yet: it is stored with its report,
    so a judge made for a validation that is then refused leaves no record (``StaleVersion`` if one with its id
    appeared meanwhile). After it lands, a ``judge_validation`` event logs the report for history; the record, not
    the event, is what ``standing`` reads, so a failed log write leaves the standing whole and is returned as a
    problem. Returns (judge record, event or None, problem or "")."""
    from rplat.schema import Event, Judge
    from rplat.store.integrity import StaleVersion

    rec, version = rec_version
    if rec.id != report.judge_id:
        raise ValidationRefused(f"report is for {report.judge_id}, not {rec.id}")
    if judge_digest(rec) != report.config_digest:
        raise ValidationRefused(f"judge {rec.id} is not the judge the report measured (its config differs)")
    data = {**report.to_dict(), "digest": report.digest}
    new = Judge.model_validate({**rec.model_dump(), "validated": report.passed,
                                "validation_evidence": json.dumps(data, sort_keys=True, separators=(",", ":"))})
    if version is None:
        if meta.try_get(Judge, rec.id) is not None:
            raise StaleVersion(f"judge {rec.id} was stored by someone else while it was being validated")
        saved = meta.put(new)
    else:
        saved = meta.put_expecting(new, version)
    try:
        event = meta.put(Event(workspace_id=rec.workspace_id, type=EVENT, data=data,
                               severity="info" if report.passed else "warn"))
    except Exception as e:  # noqa: BLE001 (the standing landed; the history line did not, named)
        return saved, None, f"the validation landed but its history event was not written: {type(e).__name__}: {e}"
    return saved, event, ""


def parse_evidence(text: Any) -> dict[str, Any] | None:
    """The report a judge's ``validation_evidence`` holds, when it is one whose digest matches it, else None."""
    if not isinstance(text, str) or not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    stated = data.pop("digest", None)
    if not isinstance(stated, str) or _digest(data) != stated:
        return None
    return {**data, "digest": stated}


# ---------------------------------------------------------------- does a judge count?


@dataclass(frozen=True)
class JudgeStanding:
    """Whether a judge's verdicts count for a set of trials, and why. Built by ``standing``; a comparison takes it."""

    judge_id: str
    counts: bool
    reason: str
    basis: str = ""  # reference | validated
    validation_digest: str | None = None  # the digest of the report it stands on
    validation_sessions: frozenset[str] = frozenset()
    trial_ids: frozenset[str] = frozenset()  # the trials whose sessions were checked

    def to_dict(self) -> dict[str, Any]:
        return {"judge_id": self.judge_id, "counts": self.counts, "reason": self.reason, "basis": self.basis,
                "validation_digest": self.validation_digest,
                "validation_sessions": sorted(self.validation_sessions)}


def _no(judge_id: str, why: str) -> JudgeStanding:
    return JudgeStanding(judge_id, False, why)


def standing(meta: Any, idx: Any, judge_id: str, trials: Iterable[Any] = ()) -> JudgeStanding:
    """Does judge ``judge_id`` count for ``trials``? Never raises for a judge that does not: the standing says why."""
    from rplat.schema import Judge

    trials = list(trials)
    rec = meta.try_get(Judge, judge_id)
    if rec is None:
        return _no(judge_id, f"no judge record {judge_id}")
    if any(t.workspace_id != rec.workspace_id for t in trials):
        return _no(judge_id, f"judge {judge_id} is in another workspace than the trials")
    try:
        judge = adapter_for(rec)
    except ValidationRefused as e:
        return _no(judge_id, str(e))
    ids = frozenset(t.id for t in trials)
    if rec.kind in REFERENCE_KINDS:
        return JudgeStanding(judge_id, True, f"a {rec.kind} judge is a reference", "reference", trial_ids=ids)
    if rec.validated is not True:
        return _no(judge_id, f"judge {judge_id} ({rec.adapter}) is not validated against a reference (human "
                             f"labels or sim truth): run `rplat judge validate {judge_id} --session ...`")
    data = parse_evidence(rec.validation_evidence)
    if data is None:
        return _no(judge_id, f"judge {judge_id} says validated but holds no validation report that matches its "
                             "digest")
    eid = data["digest"][:16]
    if data.get("judge_id") != rec.id or data.get("passed") is not True:
        return _no(judge_id, f"the validation report judge {judge_id} holds is not a passed validation of it")
    if data.get("config_digest") != judge_digest(rec):
        return _no(judge_id, f"judge {judge_id}'s adapter or config changed since it was validated")
    try:
        if data.get("adapter_digest") != adapter_digest(type(judge)):
            return _no(judge_id, f"the code of adapter {rec.adapter} changed since judge {judge_id} was validated")
        from rplat import slots

        ref = data.get("reference")
        if data.get("reference_digest") != adapter_digest(slots.get("judge", ref)):
            return _no(judge_id, f"the code of reference {ref} changed since judge {judge_id} was validated")
    except (ValidationRefused, KeyError) as e:
        return _no(judge_id, f"judge {judge_id}'s validation cannot be checked: {e}")
    vsess = frozenset(data.get("session_ids") or ())
    clash: dict[str, list[int]] = {}
    for t in trials:
        if t.success is None:
            continue
        if t.episode_id is None:
            return _no(judge_id, f"trial {t.index} was judged but names no episode: its session cannot be shown "
                                 "to be apart from the validation sessions")
        try:
            sid = idx.episode(t.episode_id).session_id
        except KeyError:
            return _no(judge_id, f"trial {t.index}'s episode {t.episode_id} is not in the index: its session "
                                 "cannot be shown to be apart from the validation sessions")
        if sid in vsess:
            clash.setdefault(sid, []).append(t.index)
    if clash:
        sid, idxs = sorted(clash.items())[0]
        return _no(judge_id, f"validation and scoring must use separate sessions: session {sid} validated judge "
                             f"{judge_id} and holds scored trials {idxs[:5]}")
    return JudgeStanding(judge_id, True, f"validated (report sha256:{eid})", "validated", data["digest"], vsess, ids)
