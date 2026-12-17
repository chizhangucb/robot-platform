"""Who recorded an episode's outcome, read from the index and its records (C09 round 2).

A trial's outcome counts only from the record of it. ``compare`` decides which judge scored a trial from here, never
from what the trial says (``rplat.eval.compare.check_judges``). Data shape: one ``Source`` per episode.

``outcome_sources`` reads, for each episode, the outcome the index holds now and who recorded it:

- ``judge``: the latest outcome label is a judge's verdict, written by ``judge_validation.record_verdict``: an
  outcome label and a ``judge_id`` label at the same time, and behind them a ``judge_verdict`` event in the meta store
  naming the episode, the outcome, the judge and the time, bound to the judge's config and adapter code then. A
  verdict whose judge has since changed (config or adapter code) was made by another judge config and is refused. A judge
  named on the episode whose verdict is not the latest outcome, or has no verdict record, is refused: whose call the
  outcome is cannot be told.
- ``person``: the latest outcome label names a person (``member_id``) and no judge was named on the episode.
- ``simulator``: the station's own outcome. Either no label decided it and the episode's file recorded it (the
  ``outcome_evidence`` of its ``episode_end``), or the latest outcome label names nobody, no judge was ever named on
  the episode, and it agrees with the file's outcome when the file has one (``rplat run`` records none in the file:
  its label, written by the station after indexing, is then the only record).
- ``none``: refused, with ``problem`` naming why (not in the index, no recorded outcome, an ambiguous record, an
  unnamed label that contradicts the file).

A trial with no episode has no outcome in the index. One kind of it has a record all the same: a planner that gave
no plan the cell would run (C06). That trial failed the task, and the cell records the refusal before it stores the
trial (``record_refusal``): a ``planner_refusal`` event in the meta store whose id is derived from the plan and the
trial index, naming the trial, the planner config and the outcome ``failure``. ``refusal_problem`` reads it back for
one trial. A refusal is only ever a failure: a trial that says success, or one with no such record, is refused, and a
recorded refusal binds its trial (``refusal_recorded``): pointed since at an episode or a judge, or left unjudged, it
is refused, never counted another way or left out (ADR 0021).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

__all__ = ["Source", "outcome_sources", "VERDICT_EVENT", "verdict_event_id", "REFUSAL_EVENT", "refusal_event_id",
           "planner_trial_id", "record_refusal", "refusal_problem", "refusal_recorded"]

VERDICT_EVENT = "judge_verdict"
REFUSAL_EVENT = "planner_refusal"
OUTCOMES = ("success", "failure")


@dataclass(frozen=True)
class Source:
    """Who recorded one episode's outcome now."""

    episode_id: str
    session_id: str | None
    outcome: str | None  # success | failure, when the record gives one
    kind: str  # judge | person | simulator | none
    who: str | None = None  # the judge id (judge) or member id (person)
    problem: str = ""  # kind none: why it cannot count
    workspace_id: str | None = None  # the episode's, from the index

    def text(self) -> str:
        if self.kind == "judge":
            return f"judge {self.who}"
        if self.kind == "person":
            return f"person {self.who}"
        if self.kind == "simulator":
            return "the simulator's own record"
        return "no record"


def verdict_event_id(episode_id: str, outcome: str, judge_id: str, time_ns: int) -> str:
    """The id of the meta store's record of one judge verdict, derived from what it records, so a reader finds it
    from the label row alone (as ``rplat.data.index.license_decision_event`` does for licences)."""
    from rplat.schema.ids import derived_id

    return derived_id("ev", VERDICT_EVENT, episode_id, outcome, judge_id, str(time_ns))


def planner_trial_id(plan_id: str, index: int) -> str:
    """The id of the trial at ``index`` of plan ``plan_id``, derived, so its refusal record can name it before it is
    stored."""
    from rplat.schema.ids import derived_id

    return derived_id("tr", plan_id, str(index))


def refusal_event_id(plan_id: str, index: int) -> str:
    """The id of the meta store's record of a planner refusing trial ``index`` of plan ``plan_id``: one per planned
    trial, found from the trial alone."""
    from rplat.schema.ids import derived_id

    return derived_id("ev", REFUSAL_EVENT, plan_id, str(index))


def record_refusal(meta: Any, plan: Any, spec: Any, reason: str) -> Any:
    """Record that the planner of planned trial ``spec`` of ``plan`` gave no plan the cell would run: a failure of
    that trial, before its ``Trial`` is stored. Written once (a second record for the same trial is refused,
    ``StaleVersion``). Refused (``ValueError``) for a trial that runs no planner config or a blank reason."""
    from rplat.schema import Event

    if spec.planner_config_id is None:
        raise ValueError(f"trial {spec.index} of plan {plan.id} runs no planner config: only a planner refuses a plan")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("a planner refusal needs its reason")
    ev = Event(id=refusal_event_id(plan.id, spec.index), workspace_id=plan.workspace_id, type=REFUSAL_EVENT,
               station_id=spec.station_id, severity="warn",
               data={"plan_id": plan.id, "index": spec.index, "trial_id": planner_trial_id(plan.id, spec.index),
                     "planner_config_id": spec.planner_config_id, "outcome": "failure", "reason": reason})
    return meta.put_if_unmoved(ev, {("event", ev.id): None})


def refusal_recorded(meta: Any, trial: Any) -> bool:
    """Whether a planner refusal is recorded at ``trial``'s plan and index. A recorded refusal binds the trial: it is
    a failure with no episode and no judge, whatever the trial says since (``rplat.eval.compare.check_judges``)."""
    from rplat.schema import Event

    ev = meta.try_get(Event, refusal_event_id(trial.plan_id, trial.index))
    return ev is not None and ev.type == REFUSAL_EVENT


def refusal_problem(meta: Any, trial: Any) -> str | None:
    """Why judged ``trial`` (no episode, no judge) is not a recorded planner refusal (None when it is: a failure,
    from the cell's record)."""
    from rplat.schema import Event

    if meta is None:
        return "no meta store was given to read a planner refusal record"
    if trial.planner_config_id is None:
        return "it runs no planner config, and only a planner's refusal is recorded without an episode"
    ev = meta.try_get(Event, refusal_event_id(trial.plan_id, trial.index))
    d = ev.data if ev is not None and isinstance(ev.data, Mapping) else None
    if ev is None or ev.type != REFUSAL_EVENT or d is None:
        return "no planner refusal is recorded for it"
    if ev.workspace_id != trial.workspace_id or d.get("plan_id") != trial.plan_id or type(d.get("index")) is not int \
            or d.get("index") != trial.index \
            or d.get("trial_id") != trial.id or d.get("planner_config_id") != trial.planner_config_id \
            or d.get("outcome") != "failure":
        return f"the planner refusal record {ev.id} is not of this trial and planner config"
    if trial.success is not False:
        return "it says success, and a planner's refusal is a failure"
    return None


def _file_outcomes(rows: Iterable[Mapping[str, Any]], want: set[str]) -> dict[str, list[Any]]:
    """Episode id -> the outcome each of its ``episode_end`` events recorded (None when it recorded none)."""
    from rplat.schema import Event

    out: dict[str, list[Any]] = {}
    for r in rows:
        if r.get("type") != "episode_end":
            continue
        e = Event.model_validate_json(r["record_json"])
        ep = e.episode_id or (e.data.get("episode_id") if isinstance(e.data, Mapping) else None)
        if ep not in want:
            continue
        ev = e.data.get("outcome_evidence") if isinstance(e.data, Mapping) else None
        got = ev.get("outcome") if isinstance(ev, Mapping) else None
        out.setdefault(ep, []).append(got if got in OUTCOMES else None)
    return out


class _Judges:
    """Each judge's current config and adapter code digests, read once."""

    def __init__(self, meta: Any):
        self.meta = meta
        self.got: dict[str, tuple[str, str] | str] = {}

    def digests(self, judge_id: str) -> tuple[str, str] | str:
        """(config digest, adapter digest), or why they cannot be read."""
        if judge_id in self.got:
            return self.got[judge_id]
        from rplat.eval import judge_validation as jv
        from rplat.schema import Judge

        rec = self.meta.try_get(Judge, judge_id) if self.meta is not None else None
        if rec is None:
            got: tuple[str, str] | str = f"judge {judge_id} is not stored" if self.meta is not None else \
                "no meta store was given to read its verdict record"
        else:
            try:
                got = (jv.judge_digest(rec), jv.adapter_digest(type(jv.adapter_for(rec))))
            except jv.ValidationRefused as e:
                got = str(e)
        self.got[judge_id] = got
        return got


def _judge_verdict(meta: Any, judges: _Judges, ep: str, row: Mapping[str, Any], judge_id: str) -> str | None:
    """Why ``row`` (an outcome label) is not judge ``judge_id``'s recorded verdict as that judge is now (None when it
    is)."""
    from rplat.schema import Event

    if meta is None:
        return f"episode {ep}'s outcome names judge {judge_id}, and no meta store was given to read its verdict record"
    ev = meta.try_get(Event, verdict_event_id(ep, row["value"], judge_id, row["time_ns"]))
    d = ev.data if ev is not None and isinstance(ev.data, Mapping) else None
    if ev is None or ev.type != VERDICT_EVENT or d is None or d.get("judge_id") != judge_id \
            or d.get("episode_id") != ep or d.get("outcome") != row["value"] or d.get("time_ns") != row["time_ns"]:
        return (f"episode {ep}'s outcome names judge {judge_id}, and the store holds no verdict record of it "
                "(written past record_verdict): whose call it is cannot be shown")
    now = judges.digests(judge_id)
    if isinstance(now, str):
        return f"episode {ep}'s outcome is judge {judge_id}'s verdict, and that judge cannot be checked: {now}"
    if (d.get("config_digest"), d.get("adapter_digest")) != now:
        return (f"episode {ep}'s outcome is judge {judge_id}'s verdict, and judge {judge_id} does not count for it: "
                "its config or adapter code changed since it made it, so another judge config made it")
    return None


def outcome_sources(idx: Any, meta: Any, episode_ids: Iterable[str]) -> dict[str, Source]:
    """Episode id -> ``Source`` for each of ``episode_ids``, read from one index generation."""
    want = set(episode_ids)
    snap = idx.snapshot(("episode", "label", "event"))
    rows = {r["episode_id"]: r for r in snap["episode"] if r["episode_id"] in want}
    labels: dict[str, list[Mapping[str, Any]]] = {}
    for pos, r in sorted(enumerate(snap["label"]), key=lambda x: (x[1]["time_ns"], x[0])):
        if r["episode_id"] in want and r["key"] in ("outcome", "judge_id"):
            labels.setdefault(r["episode_id"], []).append({**r, "pos": pos})
    files = _file_outcomes(snap["event"], want)
    judges = _Judges(meta)
    out: dict[str, Source] = {}
    for ep in want:
        row = rows.get(ep)
        if row is None:
            out[ep] = Source(ep, None, None, "none", problem=f"episode {ep} is not in the index: who recorded its "
                                                            "outcome cannot be read")
            continue
        src = _source(meta, judges, ep, row["session_id"], labels.get(ep, []), files.get(ep, []))
        out[ep] = replace(src, workspace_id=row["workspace_id"])
    return out


def _source(meta: Any, judges: _Judges, ep: str, sid: str, rows: list[Mapping[str, Any]],
            ends: list[Any]) -> Source:
    def no(why: str, outcome: str | None = None) -> Source:
        return Source(ep, sid, outcome, "none", problem=why)

    if len(ends) > 1:
        return no(f"episode {ep} has {len(ends)} ends in its file: which outcome it recorded is ambiguous")
    file_out = ends[0] if ends else None
    outs = [r for r in rows if r["key"] == "outcome"]
    named = [r for r in rows if r["key"] == "judge_id"]
    last = outs[-1] if outs else None
    if last is None:
        if named:
            return no(f"episode {ep} names judge {named[-1]['value']} with no outcome of that judge's own: whose "
                      "call its outcome is cannot be shown")
        if file_out is None:
            return no(f"episode {ep} has no recorded outcome: its file recorded none and no label gives one")
        return Source(ep, sid, file_out, "simulator")
    if last["value"] not in OUTCOMES:
        return no(f"episode {ep}'s latest outcome label is {last['value']!r}, not a decided outcome",
                  last["value"])
    if named:
        # the latest outcome must be a judge's recorded verdict, named in a judge_id row written with it
        after = [r for r in named if r["pos"] > last["pos"]]
        if not after:
            who = ", ".join(sorted({r["value"] for r in named}))
            return no(f"episode {ep}'s latest outcome label names no judge, and judge(s) {who} were named on it "
                      "before: whose call it is cannot be shown", last["value"])
        if len({r["value"] for r in after}) != 1:
            who = ", ".join(sorted({r["value"] for r in after}))
            return no(f"episode {ep}'s latest outcome names more than one judge ({who}): whose call it is cannot "
                      "be shown", last["value"])
        jid = after[0]["value"]
        if any(r["time_ns"] != last["time_ns"] for r in after):
            return no(f"episode {ep}'s outcome names judge {jid}, and no verdict record of it backs the outcome (its "
                      "labels were not written together by record_verdict): whose call it is cannot be shown",
                      last["value"])
        why = _judge_verdict(meta, judges, ep, last, jid)
        if why is not None:
            return no(why, last["value"])
        return Source(ep, sid, last["value"], "judge", jid)
    if last.get("member_id"):
        return Source(ep, sid, last["value"], "person", last["member_id"])
    if file_out is not None and last["value"] != file_out:
        return no(f"episode {ep}'s outcome label {last['value']} names no judge and no person, and its file "
                  f"recorded {file_out}: the label has no record behind it", last["value"])
    return Source(ep, sid, last["value"], "simulator")
