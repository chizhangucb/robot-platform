"""The acceptance report: one document that signs off a station, or says by name why it does not.

``build_report`` reads what the station runs and why, runs the regression suite on it now, and gathers every number
from a stored record. ``write_report`` records the report and then writes the document. A station is **accepted**
only when every check below passes; any check that fails, or cannot be made, is a named reason and the report says
``not accepted``. Nothing defaults to passing.

Checks, in order:

1. ``station``: the station is enrolled in the workspace (one record by that name) and has a current snapshot.
2. ``promoted``: its promotion history names a runnable default checkpoint (A11 ``History.runnable``).
3. ``confirmed``: the newest ``promote`` row of that checkpoint names a comparison that confirms it
   (``candidate_better``, not exploratory, interval above zero) and that comparison reproduces from its stored plan
   and trials with its decision resting on every judged pair. A starting point or a restore with no such row is not
   confirmed.
4. ``no_regression``: no regression check recorded the checkpoint regressed on this station.
5. ``verifies_here``: the checkpoint passes A10's start verification for this station and host now.
6. ``regression_suite``: the suite (``rplat.eval.regression``) ran on the checkpoint now and passed, and its recorded
   verdict reads back from its stored trials.
7. ``lineage``: every number traces back through stored records (below). A number that does not is left out of the
   report and named here.

**Every number links to lineage.** Each number names the stored record it was read from (``source_id``):
``rplat lineage <source_id>`` opens the chain. Before the report is written every number's chain is walked: every
record it names must be stored in the workspace and the chain must reach the kinds its source needs (a comparison or
a regression verdict: station snapshot, dataset revision, checkpoint and trial plan; a checkpoint: snapshot, revision
and checkpoint; a twin: the twin and its station). A number whose chain falls short is dropped and named.

**The twin** is shown when the station has one: its level from the scene and gates as they are now (the ``Twin``
record must agree), and, when its contact gate passed on a calibration, that fit's held-out residual and tolerance,
read from the saved fit (``sysid.json``, its sha256 recorded). The twin informs; it never decides acceptance.

Data shape: the report is an ``Event`` of type ``acceptance_report`` naming the station, snapshot, checkpoint,
promotion, comparison, regression verdict and twin, with every number, every check, the verdict and the sha256 of
both files. The document is ``<home>/reports/acceptance/<station id>/<event id>.md`` with a ``.json`` beside it.
The event is written first and the files are renamed into place after, so a document is never visible before its
record; a document that could not be put in place is recorded as not written (``written`` false) and the command
says so.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVENT = "acceptance_report"
CHECKS = ("station", "promoted", "confirmed", "no_regression", "verifies_here", "regression_suite", "lineage")
FOUR = frozenset({"station_snapshot", "dataset_revision", "checkpoint", "trial_plan"})
_PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")  # a station name used as one folder name, never a path
SHOWN = FOUR | {"twin", "station"}  # the kinds of a chain the document lists (``lineage`` in the JSON has all)
#: what a number's chain must reach, by the id prefix of the record it was read from
NEEDS: dict[str, frozenset[str]] = {
    "cmp": FOUR, "ev": FOUR, "ck": frozenset({"station_snapshot", "dataset_revision", "checkpoint"}),
    "ds": frozenset({"station_snapshot", "dataset_revision"}), "tw": frozenset({"twin", "station"}),
}


class AcceptanceRefused(ValueError):
    """No report: the station cannot be named or the request does not check. Nothing was run or recorded."""


class ReportNotWritten(RuntimeError):
    """The report was recorded but its document could not be put in place. ``report`` holds what was recorded."""

    def __init__(self, report: "AcceptanceReport", why: str):
        self.report = report
        super().__init__(f"acceptance report {report.report_id} is recorded but its document was not written: {why}")


@dataclass
class Check:
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


@dataclass
class AcceptanceReport:
    station: str
    workspace_id: str
    station_id: str | None = None
    snapshot_id: str | None = None
    checkpoint_id: str | None = None
    promotion_id: str | None = None
    comparison_id: str | None = None
    regression_event_id: str | None = None
    regression: dict[str, Any] | None = None
    twin: dict[str, Any] | None = None
    numbers: list[Any] = field(default_factory=list)  # ``rplat.improve.round.Number``
    lineage: dict[str, list[str]] = field(default_factory=dict)  # source id -> kinds its chain reaches
    checks: list[Check] = field(default_factory=list)
    report_id: str | None = None
    created_at: str = ""
    files: dict[str, dict[str, str]] = field(default_factory=dict)  # "md"/"json" -> path, sha256
    written: bool = False

    @property
    def accepted(self) -> bool:
        names = [c.name for c in self.checks]
        return names == list(CHECKS) and all(c.ok for c in self.checks)

    @property
    def verdict(self) -> str:
        return "accepted" if self.accepted else "not accepted"

    @property
    def reasons(self) -> list[str]:
        out = [f"{c.name}: {c.detail}" for c in self.checks if not c.ok]
        done = {c.name for c in self.checks}
        out += [f"{n}: not checked (an earlier check failed)" for n in CHECKS if n not in done]
        return out

    def check(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {"report_id": self.report_id, "station": self.station, "workspace_id": self.workspace_id,
                "station_id": self.station_id, "snapshot_id": self.snapshot_id, "checkpoint_id": self.checkpoint_id,
                "promotion_id": self.promotion_id, "comparison_id": self.comparison_id,
                "regression_event_id": self.regression_event_id, "regression": self.regression, "twin": self.twin,
                "verdict": self.verdict, "accepted": self.accepted, "reasons": self.reasons,
                "checks": [c.to_dict() for c in self.checks], "numbers": [n.to_dict() for n in self.numbers],
                "lineage": {k: list(v) for k, v in self.lineage.items()}, "created_at": self.created_at,
                "files": self.files, "written": self.written}

    def render(self) -> str:
        """The document, in Markdown: every number with the record it was read from and the command that opens its
        lineage."""
        lines = [f"# Acceptance report: station {self.station}", "",
                 f"- Verdict: **{self.verdict.upper()}**",
                 f"- Report: `{self.report_id}` ({self.created_at})",
                 f"- Workspace: `{self.workspace_id}`",
                 f"- Station: `{self.station_id}`, snapshot `{self.snapshot_id}`",
                 f"- Checkpoint: `{self.checkpoint_id}`"
                 + (f", promotion row `{self.promotion_id}`" if self.promotion_id else "")
                 + (f", on comparison `{self.comparison_id}`" if self.comparison_id else ", no comparison"), ""]
        if not self.accepted:
            lines += ["## Why not accepted", "", *[f"- {r}" for r in self.reasons], ""]
        lines += ["## Checks", "", "| check | result | detail |", "| --- | --- | --- |"]
        lines += [f"| {c.name} | {'pass' if c.ok else 'FAIL'} | {_cell(c.detail)} |" for c in self.checks]
        lines += ["", "## Numbers", "", "Every number is read from the stored record it names. "
                  "`rplat lineage <record>` opens its chain back to snapshot, dataset revision, checkpoint and plan.", "",
                  "| number | value | record | its chain reaches |", "| --- | --- | --- | --- |"]
        for n in self.numbers:
            shown = sorted(set(self.lineage.get(n.source_id, [])) & SHOWN)
            lines.append(f"| {n.name} | {_fmt(n.value)} | `{n.source_id}` | {', '.join(shown)} |")
        if self.regression:
            r = self.regression
            lines += ["", "## Regression suite", "",
                      f"- Suite `{r['suite']['name']}` (sha256 {r['suite_digest'][:12]}): {r['planned']} cases from seed "
                      f"{r['suite']['first_seed']}, {r['suite']['episode_s']:g} s each, bar {r['suite']['min_success']:g} "
                      f"on the {r['ci_level']:.0%} lower bound",
                      f"- Plan `{r['plan_id']}`, verdict `{r['verdict']}` (`{self.regression_event_id}`)"]
            lines += [f"- {x}" for x in r.get("reasons") or []]
        lines += ["", "## Twin", ""]
        if not self.twin:
            lines.append("- This station has no twin.")
        else:
            t = self.twin
            lines.append(f"- Twin `{t.get('twin_id')}`: level {t.get('level') or 'none'}, gates passed "
                         f"{', '.join(t.get('gates_passed') or []) or 'none'}")
            if t.get("residual"):
                rs = t["residual"]
                lines.append(f"- Calibration `{rs['run_id']}`: held-out residual {rs['heldout_rms_m']:.4g} m "
                             f"(tolerance {rs['tolerance_m']:.4g} m), saved fit sha256 {rs['sysid_sha256'][:12]}")
            lines += [f"- {x}" for x in t.get("notes") or []]
        lines += ["", f"`rplat lineage {self.report_id}` opens every record this report names.", ""]
        return "\n".join(lines)


def _cell(text: str) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _fmt(v: float) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------- gathering


def _station(meta: Any, name: str, workspace_id: str) -> tuple[Any, str | None]:
    from rplat.schema import Station

    found = [s for s in meta.find(Station, name=name) if s.workspace_id == workspace_id]
    if len(found) != 1:
        return None, (f"station {name!r} is not enrolled in workspace {workspace_id}" if not found else
                      f"{len(found)} stations are named {name!r} in workspace {workspace_id}")
    return found[0], None


def _promoting_row(h: Any, checkpoint_id: str) -> Any:
    """The newest ``promote`` row of ``checkpoint_id`` that names a comparison, or None."""
    for row in reversed(h.rows):
        if row.action == "promote" and row.checkpoint_id == checkpoint_id and row.comparison_id:
            return row
    return None


def comparison_numbers(c: Any) -> list[Any]:
    from rplat.improve.round import Number

    return [Number("compare.pairs", c.n_candidate, c.id), Number("compare.p_baseline", c.p_baseline, c.id),
            Number("compare.p_candidate", c.p_candidate, c.id),
            Number("compare.difference", c.p_candidate - c.p_baseline, c.id),
            Number("compare.ci_level", c.ci_level, c.id), Number("compare.ci_low", c.ci_diff[0], c.id),
            Number("compare.ci_high", c.ci_diff[1], c.id), Number("compare.p_value", c.p_value, c.id)]


def trace(meta: Any, workspace_id: str, numbers: Sequence[Any]) -> tuple[list[Any], dict[str, list[str]], list[str]]:
    """Walk every number's chain. Returns ``(numbers that trace, source id -> kinds reached, problems)``: a number
    whose source is not stored here, whose chain names a record that is not stored, or whose chain does not reach the
    kinds its source needs (``NEEDS``) is left out and named. A value that is not a finite number is left out too."""
    from rplat.store.lineage import lineage
    from rplat.store.scope import scoped

    store = scoped(meta, workspace_id)
    kept, reached, problems = [], {}, []
    walked: dict[str, tuple[list[str], str | None]] = {}
    for n in numbers:
        v = n.value
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            problems.append(f"{n.name} is not a finite number ({v!r})")
            continue
        src = n.source_id
        if src not in walked:
            need = NEEDS.get(src.split("_", 1)[0]) if isinstance(src, str) else None
            try:
                nodes = lineage(store, src)
            except (KeyError, ValueError, TypeError) as e:
                walked[src] = ([], f"its record {src} is not stored in workspace {workspace_id} ({e})")
            else:
                kinds = sorted({x.kind for x in nodes})
                gone = [f"{x.kind} {x.id} (via {x.via})" for x in nodes if not x.found]
                why = None
                if need is None:
                    why = f"{src} is not a kind of record a reported number may come from"
                elif gone:
                    why = f"its chain names records that are not stored: {', '.join(gone[:3])}"
                elif not need <= set(kinds):
                    why = f"its chain from {src} does not reach {', '.join(sorted(need - set(kinds)))}"
                walked[src] = (kinds, why)
        kinds, why = walked[src]
        if why is not None:
            problems.append(f"{n.name}: {why}")
            continue
        kept.append(n)
        reached[src] = kinds
    return kept, reached, problems


def twin_section(platform: Any, station: Any, workspace_id: str) -> tuple[dict[str, Any] | None, list[Any]]:
    """The station's twin as it is now, and its residual numbers (source: the ``Twin`` record). None when the station
    has no twin record. Anything that does not check is a note and shows no number."""
    from rplat.improve.round import Number
    from rplat.schema import Twin

    recs = [t for t in platform.meta.find(Twin, station_id=station.id) if t.workspace_id == workspace_id]
    if not recs:
        return None, []
    if len(recs) > 1:
        return {"twin_id": None, "level": None, "notes": [f"{len(recs)} twin records name this station: not shown"]}, []
    rec = recs[0]
    out: dict[str, Any] = {"twin_id": rec.id, "level": None, "gates_passed": [], "notes": []}
    if not isinstance(station.name, str) or not _PLAIN.fullmatch(station.name):
        out["notes"].append(f"the name of station {station.id} is not a plain name: its twin folder is not read")
        return out, []
    folder = Path(platform.home) / "work" / "twins" / workspace_id / station.name
    try:
        from rplat.twin import fidelity as fid
        from rplat.twin.gates import TwinState
        from rplat.twin.scene import Scene

        scene, state = Scene.load(folder / "scene.yaml"), TwinState.load(folder / "gates.json")
        a = fid.assess(scene, state)
    except Exception as e:  # noqa: BLE001 (a twin that cannot be read is a note, never a number)
        out["notes"].append(f"the twin's scene or gates cannot be read: {type(e).__name__}: {' '.join(str(e).split())}")
        return out, []
    out.update(level=a.level, gates_passed=list(a.gates_passed), stale_gates=list(a.stale_gates),
               scene_digest=a.scene_digest)
    if (rec.fidelity_level, rec.scene_digest) != (a.level, a.scene_digest):
        out["notes"].append(f"the twin record says {rec.fidelity_level} on scene {str(rec.scene_digest)[:12]}, the "
                            f"scene and gates now give {a.level} on {a.scene_digest[:12]}: run `rplat twin status "
                            f"{station.name}`; no residual is shown")
        return out, []
    fit = folder / "sysid.json"
    if not fit.is_file():
        out["notes"].append("no calibration is saved: no residual to show")
        return out, []
    from rplat.twin import sysid

    try:
        raw = fit.read_bytes()  # read once: the bytes hashed are the bytes parsed
    except OSError as e:
        out["notes"].append(f"the saved calibration cannot be read: {type(e).__name__}: {' '.join(str(e).split())}")
        return out, []
    try:
        res = sysid.SysIdResult.from_json(raw.decode("utf-8"))
    except (sysid.SysIdError, ValueError, KeyError, TypeError) as e:
        out["notes"].append(f"the saved calibration does not read: {' '.join(str(e).split())}")
        return out, []
    source = state.source("contact")
    if "contact" not in a.gates_passed or source != f"sysid:{res.run_id}":
        out["notes"].append(f"the contact gate did not pass on the saved calibration {res.run_id} (its evidence: "
                            f"{source or 'none'}): no residual is shown")
        return out, []
    if not (res.usable and res.within_tolerance):
        out["notes"].append(f"the saved calibration {res.run_id} is not usable within its tolerance")
        return out, []
    out["residual"] = {"run_id": res.run_id, "heldout_rms_m": res.heldout_rms, "fit_rms_m": res.fit_rms,
                       "tolerance_m": res.tolerance, "sysid_sha256": hashlib.sha256(raw).hexdigest()}
    return out, [Number("twin.heldout_rms_m", float(res.heldout_rms), rec.id),
                 Number("twin.fit_rms_m", float(res.fit_rms), rec.id),
                 Number("twin.tolerance_m", float(res.tolerance), rec.id)]


def _still_so(meta: Any, rep: AcceptanceReport, st: Any, ck_id: str, workspace_id: str, history: Any,
              refused: type[Exception], say: Any) -> None:
    """The history is read again after the suite: a default that moved or a regression recorded while the suite ran
    fails the check it changes. The report is as of this read."""

    def fail(name: str, detail: str) -> None:
        i = next(i for i, c in enumerate(rep.checks) if c.name == name)
        rep.checks[i] = Check(name, False, detail)
        say(f"{name}: FAIL: {detail}")

    try:
        h = history(meta, workspace_id, st.id)
    except refused as e:
        fail("promoted", f"the promotion history cannot be read after the suite ran: {e}")
        return
    now, _ = h.runnable(st.name)
    if now != ck_id:
        fail("promoted", f"while the suite ran the station's default became {now or 'nothing runnable'} "
                         f"(it was {ck_id}): the suite does not speak for it")
    regs = h.regressions_of(ck_id)
    if regs:
        fail("no_regression", f"recorded regressed by {regs[-1].id} while the suite ran")


def build_report(platform: Any, *, station: str, workspace_id: str, wiring: Any, suite: Any, allow_fakes: bool,
                 progress: Any = None) -> AcceptanceReport:
    """Gather the report for ``station`` (a name): run the checks in order, running the regression suite on the
    station's default checkpoint. Not recorded: ``write_report`` records it. ``AcceptanceRefused`` before anything
    runs when the workspace or the suite does not check. An interrupt carries the report gathered so far as its
    ``acceptance_report`` attribute, so the caller can say what was recorded (the suite's verdict, say)."""
    box: list[AcceptanceReport] = []
    try:
        return _gather(platform, box, station=station, workspace_id=workspace_id, wiring=wiring, suite=suite,
                       allow_fakes=allow_fakes, progress=progress)
    except BaseException as e:
        if not isinstance(e, AcceptanceRefused):
            try:
                e.acceptance_report = box[0] if box else None  # type: ignore[attr-defined]
            except AttributeError:  # an exception type that takes no attributes: nothing to carry
                pass
        raise


def _gather(platform: Any, box: list, *, station: str, workspace_id: str, wiring: Any, suite: Any, allow_fakes: bool,
            progress: Any) -> AcceptanceReport:
    from rplat.eval.regression import RegressionRefused, check_recorded, run_suite
    from rplat.improve.checkpoint import CheckpointRefused
    from rplat.improve.promote import PromotionRefused, history, reconcile, verify_for_station
    from rplat.improve.round import _index, checkpoint_numbers, promotion_problem, rests_on_every_pair
    from rplat.schema import Checkpoint, Comparison, DatasetRevision
    from rplat.station import snapshot as snap

    from rplat.schema.ids import is_id

    if not is_id(workspace_id, "ws"):
        raise AcceptanceRefused(f"{workspace_id!r} is not a workspace id")
    say = progress or (lambda m: None)
    problems = suite.problems()
    if problems:
        raise AcceptanceRefused("the regression suite does not check: " + "; ".join(problems))
    meta = platform.meta
    rep = AcceptanceReport(station=station, workspace_id=workspace_id, created_at=_now())
    box.append(rep)
    numbers: list[Any] = []

    def done(name: str, ok: bool, detail: str) -> bool:
        rep.checks.append(Check(name, ok, detail))
        say(f"{name}: {'pass' if ok else 'FAIL'}: {detail}")
        return ok

    def finish() -> AcceptanceReport:
        if rep.station_id is not None:
            twin, tnums = twin_section(platform, st, workspace_id)
            rep.twin = twin
            numbers.extend(tnums)
        kept, reached, lost = trace(meta, workspace_id, numbers)
        rep.numbers, rep.lineage = kept, reached
        if len(rep.checks) == len(CHECKS) - 1:  # every earlier check ran: the lineage check is the last
            done("lineage", not lost, "; ".join(lost) if lost else
                 f"{len(kept)} numbers from {len(reached)} records, every chain complete")
        elif lost:
            rep.checks.append(Check("lineage", False, "; ".join(lost)))
        return rep

    st, why = _station(meta, station, workspace_id)
    if st is None:
        done("station", False, why)
        return finish()
    rep.station_id = st.id
    shot = snap.current_snapshot(meta, st)
    if shot is None:
        done("station", False, f"station {station} has no current snapshot")
        return finish()
    rep.snapshot_id = shot.id
    done("station", True, f"{st.id}, snapshot {shot.id}")
    try:
        reconcile(meta, st, workspace_id)  # a promotion cut short is finished from the history first, as at a start
        h = history(meta, workspace_id, st.id)
    except PromotionRefused as e:
        done("promoted", False, f"the promotion history cannot be read: {e}")
        return finish()
    ck_id, why = h.runnable(st.name)
    if ck_id is None:
        done("promoted", False, why or "no runnable default")
        return finish()
    rep.checkpoint_id = ck_id
    ck = meta.get(Checkpoint, ck_id)
    numbers.extend(checkpoint_numbers(ck))
    if ck.dataset_revision_id:
        rev = meta.try_get(DatasetRevision, ck.dataset_revision_id)
        if rev is not None:
            from rplat.improve.round import Number

            numbers.append(Number("revision.episodes", len(rev.episode_ids), rev.id))
    rep.promotion_id = h.current.id
    done("promoted", True, f"runs {ck_id} (history row {h.current.id}, {h.current.action})")
    row = _promoting_row(h, ck_id)
    if row is None:
        done("confirmed", False, f"no promotion of {ck_id} names a comparison: a starting point or a restore is not "
                                 "confirmed by a comparison on this station")
    else:
        rep.promotion_id, rep.comparison_id = row.id, row.comparison_id
        c = meta.try_get(Comparison, row.comparison_id)
        if c is None or c.workspace_id != workspace_id:
            done("confirmed", False, f"its promotion {row.id} names comparison {row.comparison_id}, which is not stored")
        else:
            numbers.extend(comparison_numbers(c))
            bad = promotion_problem(c) or rests_on_every_pair(meta, c, _index(platform))
            if bad is None and c.candidate_id != ck_id:
                bad = f"comparison {c.id} compares {c.candidate_id}, not {ck_id}"
            done("confirmed", bad is None, bad or f"{c.id}: {c.decision}, {c.ci_level:.0%} interval "
                                                  f"[{c.ci_diff[0]:+.3f}, {c.ci_diff[1]:+.3f}] over {c.n_candidate} pairs")
    regs = h.regressions_of(ck_id)
    done("no_regression", not regs, f"recorded regressed by {regs[-1].id}" if regs else
         f"no regression of {ck_id} is recorded on this station")
    try:
        verify_for_station(platform, ck_id, station=st, wiring=wiring, workspace_id=workspace_id,
                           allow_fakes=allow_fakes)
    except CheckpointRefused as e:
        done("verifies_here", False, str(e))
    else:
        done("verifies_here", True, "start verification passed for this station and host")
    try:
        res = run_suite(platform, suite, station=st, checkpoint_id=ck_id, wiring=wiring, workspace_id=workspace_id,
                        allow_fakes=allow_fakes)
    except RegressionRefused as e:
        done("regression_suite", False, f"refused: {e}")
        return finish()
    rep.regression_event_id = res.event_id
    rep.regression = res.to_dict()
    numbers.extend(res.numbers())
    try:
        back = check_recorded(meta, res.event_id, workspace_id)
    except Exception as e:  # noqa: BLE001 (a verdict that does not read back is no pass)
        done("regression_suite", False, f"the recorded verdict does not read back: {e}")
        return finish()
    v = back.verdict
    _still_so(meta, rep, st, ck_id, workspace_id, history, PromotionRefused, say)
    done("regression_suite", v.verdict == "pass",
         ("" if v.verdict == "pass" else f"{v.verdict}: ") + f"{v.successes} of {v.judged} judged ({v.planned} cases), {v.ci_level:.0%} interval "
         f"[{v.ci_low:.3f}, {v.ci_high:.3f}], bar {float(suite.min_success):g}"
         + (f"; {'; '.join(v.reasons)}" if v.reasons else ""))
    return finish()


# ---------------------------------------------------------------- recording


def report_dir(home: str | Path, station_id: str) -> Path:
    return Path(home) / "reports" / "acceptance" / station_id


PENDING = "not finished: the documents were being put in place when this was recorded"


def write_report(platform: Any, rep: AcceptanceReport) -> AcceptanceReport:
    """Record ``rep`` (an ``acceptance_report`` event) and put its documents in place, in three steps: the event is
    stored saying ``written`` false (pending), both documents are written and renamed into place, then the event is
    marked written. Until the mark is in the store the record says not written, so ``read_report`` refuses it by name
    whatever happens to the files (a kill can leave a document behind a record that says not written, never the
    other way). A failure or an interrupt before the mark lands takes the documents away and notes why. Once the mark
    is in the store nothing is undone: an interrupt after it re-raises and the record and the documents agree. A
    station that cannot be named has no id to file under: refused (``AcceptanceRefused``), nothing recorded.
    ``ReportNotWritten`` for an ``OSError`` before the mark (disk full, no rights)."""
    from rplat.schema import Event, new_id

    if rep.station_id is None:
        raise AcceptanceRefused(f"no report: {'; '.join(rep.reasons) or 'the station is not known'}")
    rep.report_id = rep.report_id or new_id("ev")
    folder = report_dir(platform.home, rep.station_id)
    md, js = folder / f"{rep.report_id}.md", folder / f"{rep.report_id}.json"
    tmp = {md: folder / f".{md.name}.{os.getpid()}.tmp", js: folder / f".{js.name}.{os.getpid()}.tmp"}
    rep.written = True  # what the documents say of themselves; the record says it only once they are in place
    body_md = rep.render().encode("utf-8")
    rep.files = {"md": {"path": str(md), "sha256": hashlib.sha256(body_md).hexdigest()}}
    body_js = json.dumps({k: v for k, v in rep.to_dict().items() if k != "files"}, indent=2, sort_keys=True,
                         allow_nan=False).encode("utf-8")
    rep.files["json"] = {"path": str(js), "sha256": hashlib.sha256(body_js).hexdigest()}
    data = {k: v for k, v in rep.to_dict().items() if k != "report_id"}
    rep.written = False
    platform.meta.put(Event(id=rep.report_id, workspace_id=rep.workspace_id, station_id=rep.station_id, type=EVENT,
                            severity="warn", data={**data, "written": False, "write_error": PENDING}))
    stage = "files"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for dst, body in ((md, body_md), (js, body_js)):
            with open(tmp[dst], "wb") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
        os.replace(tmp[js], js)
        os.replace(tmp[md], md)
        stage = "marking"
        platform.meta.update(Event, rep.report_id, severity="info" if rep.accepted else "warn",
                             data={**data, "written": True})
        stage = "marked"
        rep.written = True
    except BaseException as e:
        landed = stage == "marked" or (stage == "marking" and _says_written(platform, rep.report_id) is not False)
        if landed:  # the mark is in the store (or cannot be told): the documents stay, nothing is undone
            for p in tmp.values():
                p.unlink(missing_ok=True)
            rep.written = stage == "marked" or _says_written(platform, rep.report_id) is True
            if isinstance(e, OSError):
                raise ReportNotWritten(rep, f"whether report {rep.report_id} was marked written cannot be read: "
                                            f"{type(e).__name__}: {' '.join(str(e).split())}") from None
            raise
        rep.written = False
        why = f"{type(e).__name__}: {' '.join(str(e).split())}".rstrip(": ")
        for p in tmp.values():
            p.unlink(missing_ok=True)
        try:  # the record first, then the documents: a kill between leaves a record that says not written
            platform.meta.update(Event, rep.report_id, severity="warn",
                                 data={**data, "written": False, "write_error": why})
        except Exception as reset:  # the record still says pending, not written; the documents are left to it
            why = (f"{why}; then noting it on the record failed ({type(reset).__name__}: "
                   f"{' '.join(str(reset).split())}): the record still says not written, the documents are left")
            if isinstance(e, Exception):
                raise ReportNotWritten(rep, why) from reset
            raise
        for p in (md, js):
            p.unlink(missing_ok=True)
        if isinstance(e, OSError):
            raise ReportNotWritten(rep, why) from None
        raise
    return rep


def _says_written(platform: Any, report_id: str) -> bool | None:
    """What the stored report event says of ``written`` now: True, False, or None when it cannot be read."""
    from rplat.schema import Event

    try:
        ev = platform.meta.try_get(Event, report_id)
    except Exception:  # noqa: BLE001 (unknown is not False: the caller then leaves the documents alone)
        return None
    return None if ev is None else ev.data.get("written") is True


def read_report(platform: Any, report_id: str) -> tuple[Any, bytes]:
    """The recorded report event and its document's bytes, checked: the event must say written, and the file's
    sha256 must be the one recorded. ``ValueError`` names what does not match."""
    from rplat.schema import Event

    ev = platform.meta.try_get(Event, report_id)
    if ev is None or ev.type != EVENT:
        raise ValueError(f"{report_id} is not a recorded acceptance report")
    d = dict(ev.data)
    if d.get("written") is not True:
        raise ValueError(f"{report_id}: its document was not written ({d.get('write_error')})")
    f = (d.get("files") or {}).get("md") or {}
    p = report_dir(platform.home, ev.station_id) / f"{report_id}.md"
    try:
        body = p.read_bytes()
    except OSError as e:
        raise ValueError(f"{p}: the recorded document cannot be read ({type(e).__name__})") from None
    if hashlib.sha256(body).hexdigest() != f.get("sha256"):
        raise ValueError(f"{p}: its bytes are not the ones recorded for {report_id}")
    return ev, body
