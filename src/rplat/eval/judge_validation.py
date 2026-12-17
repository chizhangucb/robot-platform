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
  reference's own facts (``REFERENCE_ONLY_FACTS``). The reference sees only its own truth (its adapter's
  ``TRUTH_FACTS``: sim truth the physics' positions, never the station's ``in_tray`` flag a judge reads), so whether
  it can call an episode never depends on what the judge was shown. An episode the reference cannot call is left out
  and counted; one the judge cannot call (or raises on) counts as a disagreement. An episode listed twice is refused.
- It passes when the reference saw both outcomes, the lower end of the Wilson interval of the agreement is at least
  ``min_agreement``, and on each outcome the judge agrees at least that often. The bar has a floor
  (``MIN_AGREEMENT_FLOOR`` 0.9 at ``LEVEL_FLOOR`` 0.95): a lower bar is refused, and ``standing`` checks the stored
  report against the floor again. The whole report, with its digest, is written into the judge record
  (``validation_evidence``) in one conditional write, then logged as a ``judge_validation`` event for history.
- ``standing`` is what a comparison asks: does this judge count for these trials? A judge counts when it is a
  reference, or its stored validation passed at the floor or above, still matches its record (adapter, config, the
  adapter's code and the reference's code, by digest) and none of the trials it scored ran in a session it was
  ever validated on: every session of every validation of it, the stored report's, the earlier ones it carries
  (``earlier_session_ids``) and every ``judge_validation`` event's. Validation refuses, the other way round
  (``record``), sessions holding trials or episode outcomes this judge already scored.
- Separation holds per judge, not per judge record (C09 round 2). Two judge records are the same judge when they name
  the same adapter, kind and config (``judge_digest``, over the adapter's normalized config: ``{}``, the defaults
  spelled out and ``2`` for ``2.0`` are one config; the record id, name and adapter code version do not matter): a
  judge recreated with the same settings, or one whose config was once the same, inherits every session the others
  were validated on and every session they scored (``same_judge``). A record's own history always counts, whatever
  its config was then.
- A judge's verdict on an episode is recorded with ``record_verdict``: a ``judge_verdict`` event in the meta store
  (bound to the judge's config and adapter code digests at that time), then the outcome and ``judge_id`` labels in
  the index at one time. ``rplat.eval.provenance`` reads them back: a verdict counts only as the judge it names, and
  only while that judge still has the config and adapter code that made it.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["REFERENCE_KINDS", "REFERENCE_ONLY_FACTS", "EVENT", "MIN_AGREEMENT_FLOOR", "LEVEL_FLOOR",
           "ValidationRefused", "Item", "ValidationReport", "JudgeStanding", "adapter_for", "judge_digest",
           "adapter_digest", "evidence_from_index", "measure", "validate", "record", "standing",
           "sessions_scored_by", "validation_sessions", "validation_sessions_by", "parse_evidence", "truth_facts",
           "same_judge", "record_verdict", "normalized_config"]

REFERENCE_KINDS = frozenset({"ground_truth", "person"})
#: facts only a reference may read: a person's label and the station's own verdict
REFERENCE_ONLY_FACTS = ("human_label", "labeler", "outcome")
EVENT = "judge_validation"
DEFAULT_MIN_AGREEMENT = 0.9
DEFAULT_LEVEL = 0.95
#: the lowest bar a validation may pass at, and that ``standing`` accepts in a stored report: a judge validated at
#: 0.5 is not one validated at 0.9 (C09 round 1). A stricter bar is allowed.
MIN_AGREEMENT_FLOOR = 0.9
LEVEL_FLOOR = 0.95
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


def _canon(v: Any) -> Any:
    """``v`` with every number a float and no negative zero: 2, 2.0 and -0.0 against 0 are one value."""
    if isinstance(v, Mapping):
        return {str(k): _canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) + 0.0
    return v


def normalized_config(rec: Any, judge: Any = None) -> dict[str, Any]:
    """The judge adapter's own statement of the config ``rec`` builds it with: its full parameter set, defaults
    filled in, numbers in one type. ``judge`` is the adapter ``adapter_for(rec)`` built, when the caller has it.
    Refused (``ValidationRefused``) when the config does not build, the adapter states no normalized config, or the
    record names a key the adapter does not have (an unknown key is refused, never ignored)."""
    judge = adapter_for(rec) if judge is None else judge
    fn = getattr(judge, "normalized_config", None)
    if not callable(fn):
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} states no normalized config, so which "
                                "judge it is cannot be told")
    try:
        got = fn()
    except Exception as e:  # noqa: BLE001 (a config the adapter cannot state is a refusal, named)
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} cannot state its config: "
                                f"{type(e).__name__}: {e}") from None
    if not isinstance(got, Mapping):
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} states its config as "
                                f"{type(got).__name__}, not a mapping")
    unknown = sorted(str(k) for k in rec.config if str(k) not in got)
    if unknown:
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} has no setting {', '.join(unknown)}: an "
                                "unknown key is refused, never ignored")
    return _canon(got)


def judge_digest(rec: Any) -> str:
    """What a validation is bound to on the record: adapter, kind and the adapter's normalized config
    (``normalized_config``), so equal configs written differently ({} and the defaults spelled out, 2 and 2.0) are
    one judge. Refused (``ValidationRefused``) for a record whose config does not build."""
    return _digest({"adapter": rec.adapter, "kind": rec.kind, "config": normalized_config(rec)})


def _digest_or_none(rec: Any) -> str | None:
    """``judge_digest``, or None for a record whose config does not build: it is no judge, so the same as none."""
    try:
        return judge_digest(rec)
    except ValidationRefused:
        return None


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
        judge = cls(**dict(rec.config))
    except Exception as e:  # noqa: BLE001 (a config that does not build is a refusal, named)
        raise ValidationRefused(f"judge {rec.id}: adapter {rec.adapter!r} refuses its config: "
                                f"{type(e).__name__}: {e}") from None
    normalized_config(rec, judge)  # an unknown key, or a config it cannot state, is refused here, at config time
    return judge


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


def truth_facts(reference: Any) -> tuple[str, ...]:
    """The facts a reference decides from (its adapter's ``TRUTH_FACTS``). Refused when it names none."""
    got = getattr(reference, "TRUTH_FACTS", None)
    if not isinstance(got, (tuple, frozenset)) or not got or not all(isinstance(k, str) and k for k in got):
        raise ValidationRefused(f"reference {getattr(reference, 'ADAPTER_NAME', reference)!r} names no TRUTH_FACTS: "
                                "the facts it decides from must be stated, so it never sees what the judge sees")
    return tuple(got)


def _check_bar(min_agreement: Any, level: Any) -> None:
    for name, v, floor in (("min_agreement", min_agreement, MIN_AGREEMENT_FLOOR), ("level", level, LEVEL_FLOOR)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v < 1:
            raise ValidationRefused(f"{name} must be a number strictly between 0 and 1, got {v!r}")
        if v < floor:
            raise ValidationRefused(f"{name} {v:g} is under the floor {floor:g}: a judge validated at a lower bar "
                                    "would count the same as one validated at the floor")


def measure(judge: Any, reference: Any, items: Sequence[Item], *, min_agreement: float = DEFAULT_MIN_AGREEMENT,
            level: float = DEFAULT_LEVEL) -> dict[str, Any]:
    """Run both over the items and count. Pure: returns the numbers, the pass decision and its reasons.

    The reference sees only its own truth (``truth_facts``), the judge everything but the reference-only facts. An
    episode listed twice is refused: it would count twice."""
    from dataclasses import replace

    from rplat.eval.stats import wilson

    _check_bar(min_agreement, level)
    own = truth_facts(reference)
    seen: set[str] = set()
    for it in items:
        if it.episode_id in seen:
            raise ValidationRefused(f"episode {it.episode_id} is listed twice: each episode counts once")
        seen.add(it.episode_id)
    n_scored = n_agree = n_judge_unknown = n_ref_unknown = 0
    per = {"success": {"n": 0, "agree": 0}, "failure": {"n": 0, "agree": 0}}
    disagree: list[dict[str, str]] = []
    for it in items:
        truth = {k: v for k, v in it.evidence.facts.items() if k in own}
        try:
            ref = reference.judge(replace(it.evidence, facts=truth)).outcome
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
    truth_facts(ref_cls)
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
    """Session id -> what ``judge_id`` scored in it: trials that name it (their own ``judge_id``, or their plan's)
    and episodes the index holds an outcome of it for (a ``judge_id`` label), by id."""
    from rplat.schema import Trial, TrialPlan

    out: dict[str, list[str]] = {}
    trials = {t.id: t for t in meta.find(Trial, judge_id=judge_id)}
    for plan in meta.all(TrialPlan):
        if plan.judge_id == judge_id:
            trials.update((t.id, t) for t in meta.find(Trial, plan_id=plan.id))
    for t in trials.values():
        if t.episode_id is None:
            continue
        try:
            sid = idx.episode(t.episode_id).session_id
        except KeyError:
            continue  # not in the index: so in no session validation can read either
        out.setdefault(sid, []).append(t.id)
    for row in idx.rows("label"):
        if row.get("key") == "judge_id" and row.get("value") == judge_id and row.get("session_id"):
            got = out.setdefault(row["session_id"], [])
            if row.get("episode_id") and row["episode_id"] not in got:
                got.append(row["episode_id"])
    return out


def _loose(text: Any) -> dict[str, Any]:
    """The JSON a ``validation_evidence`` holds, whether or not its digest matches: for reading sessions only, where a
    tampered report may only add sessions, never remove them."""
    if not isinstance(text, str) or not text.startswith("{"):
        return {}
    try:
        data = json.loads(text)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _sessions_of(data: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for key in ("session_ids", "earlier_session_ids"):
        got = data.get(key)
        if isinstance(got, (list, tuple)):
            out.update(s for s in got if isinstance(s, str) and s)
    return out


def same_judge(meta: Any, rec: Any) -> frozenset[str]:
    """The ids of every judge record that is the same judge as ``rec``: itself, every record whose adapter, kind
    and config are the same now (``judge_digest``), and every record whose stored report or ``judge_validation`` event
    was made with that config. Read from every workspace: a judge is the same wherever it is stored."""
    from rplat.schema import Event, Judge

    me = judge_digest(rec)
    out = {rec.id}
    for j in meta.all(Judge):
        if _digest_or_none(j) == me or _loose(j.validation_evidence).get("config_digest") == me:
            out.add(j.id)
    for e in meta.find(Event, type=EVENT):
        d = e.data if isinstance(e.data, Mapping) else {}
        if d.get("config_digest") == me and isinstance(d.get("judge_id"), str):
            out.add(d["judge_id"])
    return frozenset(out)


def validation_sessions_by(meta: Any, rec: Any) -> dict[str, frozenset[str]]:
    """Session id -> the judges (``rec`` or the same judge, ``same_judge``) validated on it, passed or not: each
    one's stored report, the earlier sessions it carries and every ``judge_validation`` event of it or made with
    ``rec``'s config. A session read only adds: never fewer (a report whose digest does not match still adds its
    sessions)."""
    from rplat.schema import Event, Judge

    me, ids = judge_digest(rec), same_judge(meta, rec)
    out: dict[str, set[str]] = {}

    def add(sessions: set[str], jid: str) -> None:
        for sid in sessions:
            out.setdefault(sid, set()).add(jid)

    for jid in sorted(ids):
        j = rec if jid == rec.id else meta.try_get(Judge, jid)
        if j is not None:
            add(_sessions_of(_loose(j.validation_evidence)), jid)
    for e in meta.find(Event, type=EVENT):
        d = e.data if isinstance(e.data, Mapping) else {}
        jid = d.get("judge_id")
        if isinstance(jid, str) and (jid in ids or d.get("config_digest") == me):
            add(_sessions_of(d), jid)
    return {k: frozenset(v) for k, v in out.items()}


def validation_sessions(meta: Any, rec: Any) -> frozenset[str]:
    """Every session judge ``rec``, or any record that is the same judge, was ever validated on
    (``validation_sessions_by``)."""
    return frozenset(validation_sessions_by(meta, rec))


def record_verdict(meta: Any, idx: Any, rec: Any, episode_id: str, outcome: str, *,
                   time_ns: int | None = None) -> Any:
    """Record judge ``rec``'s verdict ``outcome`` on episode ``episode_id``: first a ``judge_verdict`` event in the
    meta store, bound to the judge's config and adapter code digests now, then the outcome and ``judge_id`` labels in
    the index at the same time, under its lock. A reader trusts a judge's label only with this record behind it
    (``rplat.eval.provenance``); an event whose labels did not land is never read. Recording counts nothing: whether
    the verdict counts is the judge's standing when a comparison asks. Refused (``ValidationRefused``) for an
    outcome other than success or failure, a judge that does not build, or an episode in another workspace."""
    import time

    from rplat.eval.provenance import VERDICT_EVENT, verdict_event_id
    from rplat.schema import Event

    if outcome not in ("success", "failure"):
        raise ValidationRefused(f"a verdict is success or failure, not {outcome!r}")
    judge = adapter_for(rec)
    digests = {"config_digest": judge_digest(rec), "adapter_digest": adapter_digest(type(judge))}
    with idx.locked():
        try:
            ep = idx.episode(episode_id)
        except KeyError:
            raise ValidationRefused(f"no episode {episode_id} in the index") from None
        if ep.workspace_id != rec.workspace_id:
            raise ValidationRefused(f"episode {episode_id} is in workspace {ep.workspace_id}, judge {rec.id} in "
                                    f"{rec.workspace_id}")
        t = time.time_ns() if time_ns is None else int(time_ns)
        ev = meta.put(Event(id=verdict_event_id(episode_id, outcome, rec.id, t), workspace_id=rec.workspace_id,
                            type=VERDICT_EVENT, episode_id=episode_id,
                            data={"judge_id": rec.id, "episode_id": episode_id, "outcome": outcome, "time_ns": t,
                                  **digests}))
        idx.add_label(episode_id, "outcome", outcome, time_ns=t)
        idx.add_label(episode_id, "judge_id", rec.id, time_ns=t)
    return ev


def record(meta: Any, rec_version: tuple[Any, int | None], report: ValidationReport, *,
           index: Any) -> tuple[Any, Any, str]:
    """Set the judge's standing from the report in one write: the whole report, with its digest, goes into the
    record's ``validation_evidence`` and ``validated`` is set from it (a failed validation clears it). The write lands
    only if nobody changed the record since it was read (``rec_version`` from ``get_versioned``; ``StaleVersion``
    otherwise, and nothing is written). A version of None is a judge not stored yet: it is stored with its report,
    so a judge made for a validation that is then refused leaves no record (``StaleVersion`` if one with its id
    appeared meanwhile).

    Refused (``ValidationRefused``, nothing written) when a session it was validated on holds anything this judge
    scored (``sessions_scored_by`` over ``index``). The stored report carries every session of the judge's earlier
    validations (``earlier_session_ids``), so a new validation never forgets them. After it lands, a
    ``judge_validation`` event logs the report for history; a failed log write leaves the standing whole and is
    returned as a problem. Returns (judge record, event or None, problem or "")."""
    from rplat.schema import Event, Judge

    rec, version = rec_version
    if rec.id != report.judge_id:
        raise ValidationRefused(f"report is for {report.judge_id}, not {rec.id}")
    if judge_digest(rec) != report.config_digest:
        raise ValidationRefused(f"judge {rec.id} is not the judge the report measured (its config differs)")
    if index is None:
        raise ValidationRefused("no index to show the validation sessions hold nothing this judge scored")
    scored: dict[str, dict[str, list[str]]] = {}  # session -> judge -> what it scored there
    for jid in sorted(same_judge(meta, rec)):
        for sid, got in sessions_scored_by(meta, index, jid).items():
            scored.setdefault(sid, {})[jid] = got
    clash = [s for s in report.session_ids if s in scored]
    if clash:
        by = scored[clash[0]]
        jid = rec.id if rec.id in by else sorted(by)[0]
        same = "" if jid == rec.id else f" (judge {jid}, the same judge as {rec.id}: adapter {rec.adapter}, same config)"
        raise ValidationRefused(f"validation and scoring must use separate sessions: session {clash[0]} holds "
                                f"trials or outcomes judge {jid} scored{same} ({', '.join(by[jid][:3])})")
    earlier = sorted(validation_sessions(meta, rec) - set(report.session_ids))
    body = {**report.to_dict(), "earlier_session_ids": earlier}
    data = {**body, "digest": _digest(body)}
    new = Judge.model_validate({**rec.model_dump(), "validated": report.passed,
                                "validation_evidence": json.dumps(data, sort_keys=True, separators=(",", ":"))})
    if version is None:  # one conditional insert: refused (StaleVersion) if any writer stored this id meanwhile
        saved = meta.put_if_unmoved(new, {(new.record_kind(), new.id): None})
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
    """Whether a judge's verdicts count for a set of trials, and why. Built by ``standing``; ``compare`` builds one
    per judge that scored its trials."""

    judge_id: str
    counts: bool
    reason: str
    basis: str = ""  # reference | validated
    validation_digest: str | None = None  # the digest of the report it stands on
    validation_sessions: frozenset[str] = frozenset()  # every session it was ever validated on
    trial_ids: frozenset[str] = frozenset()  # the trials whose sessions were checked
    min_agreement: float | None = None  # the bar its report passed at
    level: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"judge_id": self.judge_id, "counts": self.counts, "reason": self.reason, "basis": self.basis,
                "validation_digest": self.validation_digest,
                "validation_sessions": sorted(self.validation_sessions), "min_agreement": self.min_agreement,
                "level": self.level}


def _no(judge_id: str, why: str) -> JudgeStanding:
    return JudgeStanding(judge_id, False, why)


def _bar_problem(data: Mapping[str, Any]) -> str | None:
    """Why a stored report does not clear the floor, or its own bar, by its own numbers (None when it does)."""
    ma, level, interval, per = data.get("min_agreement"), data.get("level"), data.get("interval"), data.get("per_class")
    for name, v, floor in (("min_agreement", ma, MIN_AGREEMENT_FLOOR), ("level", level, LEVEL_FLOOR)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return f"its report states no {name}"
        if v < floor:
            return f"it was validated at {name} {v:g}, under the floor {floor:g}"
    if (not isinstance(interval, (list, tuple)) or len(interval) != 2
            or not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in interval)):
        return "its report states no agreement interval"
    if interval[0] < ma:
        return f"its report's interval lower end {interval[0]:.3f} is under its bar {ma:g}"
    if not isinstance(per, Mapping):
        return "its report states no per-outcome agreement"
    for c in ("success", "failure"):
        got = per.get(c)
        n, k = (got.get("n"), got.get("agree")) if isinstance(got, Mapping) else (None, None)
        if not (isinstance(n, int) and isinstance(k, int)) or n <= 0 or k / n < ma:
            return f"its report's agreement on {c} episodes does not reach its bar {ma:g}"
    return None


def standing(meta: Any, idx: Any, judge_id: str, trials: Iterable[Any] = ()) -> JudgeStanding:
    """Does judge ``judge_id`` count for ``trials``? Never raises for a judge that does not: the standing says why.
    ``idx`` (the index) shows which session each judged trial ran in; None means a validated judge with judged
    trials does not count (its sessions cannot be shown apart)."""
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
    bar = _bar_problem(data)
    if bar is not None:
        return _no(judge_id, f"judge {judge_id}'s validation does not clear the bar: {bar}")
    try:
        if data.get("adapter_digest") != adapter_digest(type(judge)):
            return _no(judge_id, f"the code of adapter {rec.adapter} changed since judge {judge_id} was validated")
        from rplat import slots

        ref = data.get("reference")
        if data.get("reference_digest") != adapter_digest(slots.get("judge", ref)):
            return _no(judge_id, f"the code of reference {ref} changed since judge {judge_id} was validated")
    except (ValidationRefused, KeyError) as e:
        return _no(judge_id, f"judge {judge_id}'s validation cannot be checked: {e}")
    by_sess = validation_sessions_by(meta, rec)
    vsess = frozenset(by_sess)
    clash: dict[str, list[int]] = {}
    for t in trials:
        if t.success is None:
            continue
        if idx is None:
            return _no(judge_id, f"trial {t.index} was judged but no index was given: its session cannot be shown "
                                 "to be apart from the validation sessions")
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
        others = sorted(by_sess[sid] - {judge_id})
        who = f"judge {judge_id}" if not others else \
            f"judge {', '.join(others)}, the same judge as {judge_id} (adapter {rec.adapter}, same config),"
        return _no(judge_id, f"validation and scoring must use separate sessions: session {sid} validated {who} "
                             f"and holds trials {idxs[:5]} judge {judge_id} scored")
    ma, level = float(data["min_agreement"]), float(data["level"])
    return JudgeStanding(judge_id, True, f"validated at agreement {ma:g}, level {level:g} (report sha256:{eid})",
                         "validated", data["digest"], vsess, ids, ma, level)
