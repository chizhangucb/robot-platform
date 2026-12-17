"""`rplat judge`: validate a judge against a reference, and list judges with whether their verdicts count.

  rplat judge validate rule --against sim_truth --session ses_...
  rplat judge validate jdg_... --session ses_a --session ses_b      # against human labels (the default)
  rplat judge list

``<judge>`` is a judge record id (``jdg_...``) or a judge adapter name; an adapter name uses the workspace's judge
record for that adapter with no config, made on first use and stored only with its first validation report. Exit 0: validated. Exit 1: not validated, or refused
(a session already scored by this judge, a judge changed meanwhile, a bar under the floor of 0.9 agreement at 0.95
level). Exit 2: an unknown judge, reference or session. A judge never scores a session it was ever validated on, in
this validation or an earlier one.
"""
from __future__ import annotations

import typer

from rplat.cli import JsonOption, emit, wants_json


def _platform():
    from rplat.platform import Platform

    return Platform()


def _workspace(workspace: str | None) -> str:
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    return workspace or LOCAL_WORKSPACE_ID


def _resolve(meta, judge: str, ws: str, allow_fakes: bool):
    """``(record, row version)`` for the judge ``judge`` names. For an adapter name with no record yet, a new record
    with an id derived from the workspace and adapter, and version None: it is stored only with its validation
    report (``judge_validation.record``). Exits 2 naming what is wrong."""
    from rplat import slots
    from rplat.schema import Judge
    from rplat.schema.ids import derived_id

    if judge.startswith("jdg_"):
        rec = meta.try_get(Judge, judge)
        if rec is None:
            typer.echo(f"no judge {judge}", err=True)
            raise typer.Exit(2)
        if rec.workspace_id != ws:
            typer.echo(f"judge {judge} is in workspace {rec.workspace_id}, not {ws}", err=True)
            raise typer.Exit(2)
        name = rec.adapter
    else:
        name, rec = judge, None
    try:
        cls = slots.get("judge", name)
    except KeyError:
        typer.echo(f"no judge adapter {name!r}; judges: {', '.join(sorted(slots.adapters('judge')))}", err=True)
        raise typer.Exit(2) from None
    if slots.is_fake(cls) and not allow_fakes:
        typer.echo(f"judge {name} is a fake (tests only); pass --allow-fakes to validate it", err=True)
        raise typer.Exit(2)
    if rec is None:
        mine = [j for j in meta.find(Judge, workspace_id=ws) if j.adapter == name and not j.config]
        if len(mine) > 1:
            typer.echo(f"{len(mine)} judges use adapter {name} with no config: name one by id "
                       f"({', '.join(j.id for j in mine)})", err=True)
            raise typer.Exit(2)
        if not mine:
            return Judge(id=derived_id("jdg", ws, "judge-adapter-default", name), workspace_id=ws, name=name,
                         kind=cls.KIND, adapter=name), None
        rec = mine[0]
    return meta.get_versioned(Judge, rec.id)


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Judges: validate one against human labels or sim truth; list them.", no_args_is_help=True)

    @grp.command("validate")
    def validate_cmd(ctx: typer.Context,
                     judge: str = typer.Argument(..., help="Judge record id (jdg_...) or judge adapter name."),
                     session: list[str] = typer.Option(..., "--session", help="Session to validate on (repeat "
                                                       "for more). Never one this judge has scored trials in."),
                     against: str = typer.Option("human", "--against", help="Reference judge: human (a person's "
                                                 "labels) or sim_truth (the simulator's positions)."),
                     min_agreement: float = typer.Option(0.9, "--min-agreement", help="The agreement interval's "
                                                         "lower end must reach this, and so must each outcome's "
                                                         "agreement. At least 0.9 (the floor)."),
                     level: float = typer.Option(0.95, "--level", help="Confidence level of the interval. At "
                                                 "least 0.95 (the floor)."),
                     workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                     allow_fakes: bool = typer.Option(False, "--allow-fakes", help="Allow fake judges (tests only)."),
                     as_json: bool = JsonOption) -> None:
        """Validate a judge against a reference on recorded sessions. Its verdicts count only once this passes."""
        from rplat import slots
        from rplat.data.index import Index
        from rplat.eval import judge_validation as jv
        from rplat.store.integrity import StaleVersion

        platform = _platform()
        meta, ws = platform.meta, _workspace(workspace)
        idx = Index(platform.home / "index")
        try:
            ref_cls = slots.get("judge", against)
        except KeyError:
            typer.echo(f"no judge adapter {against!r} to validate against", err=True)
            raise typer.Exit(2) from None
        if slots.is_fake(ref_cls) and not allow_fakes:
            typer.echo(f"reference {against} is a fake (tests only); pass --allow-fakes", err=True)
            raise typer.Exit(2)
        sessions = list(dict.fromkeys(session))
        for sid in sessions:
            try:
                idx.session(sid)
            except KeyError:
                typer.echo(f"no session {sid} in the index {idx.root}", err=True)
                raise typer.Exit(2) from None
        rec, version = _resolve(meta, judge, ws, allow_fakes)
        scored = jv.sessions_scored_by(meta, idx, rec.id)  # before reading anything; ``record`` checks it again
        clash = [s for s in sessions if s in scored]
        if clash:
            typer.echo(f"refused: validation and scoring must use separate sessions: session {clash[0]} holds "
                       f"trials or outcomes judge {rec.id} scored ({', '.join(scored[clash[0]][:3])})", err=True)
            raise typer.Exit(1)
        try:
            items = jv.evidence_from_index(idx, sessions, rec.workspace_id, meta=meta)
            digests = {}
            for sid in sessions:
                raw = idx.session(sid).raw_sha256
                if not raw:
                    raise jv.ValidationRefused(f"session {sid} has no raw file digest: what was read cannot be "
                                               "hashed")
                digests[sid] = raw
            report = jv.validate(rec, against, items, session_digests=digests, min_agreement=min_agreement,
                                 level=level)
            saved, event, problem = jv.record(meta, (rec, version), report, index=idx)
        except jv.ValidationRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(1) from None
        except StaleVersion:
            typer.echo(f"refused: judge {rec.id} changed while it was being validated; nothing was written; run "
                       "it again", err=True)
            raise typer.Exit(1) from None
        if problem:
            typer.echo(problem, err=True)
        data = {**report.to_dict(), "judge": saved.model_dump(mode="json", exclude={"validation_evidence"}),
                "event_id": event.id if event is not None else None}
        emit(data, wants_json(ctx, as_json), report.text())
        if not report.passed:
            raise typer.Exit(1)

    @grp.command("list")
    def list_cmd(ctx: typer.Context,
                 workspace: str = typer.Option(None, "--workspace", help="Workspace id (default: the local one)."),
                 as_json: bool = JsonOption) -> None:
        """Judges in the workspace and whether their verdicts count."""
        from rplat.data.index import Index
        from rplat.eval.judge_validation import parse_evidence, standing
        from rplat.schema import Judge

        platform = _platform()
        meta, ws = platform.meta, _workspace(workspace)
        idx = Index(platform.home / "index")
        rows = []
        for j in sorted(meta.find(Judge, workspace_id=ws), key=lambda j: j.id):
            st = standing(meta, idx, j.id)
            rep = parse_evidence(j.validation_evidence) or {}
            rows.append({"id": j.id, "name": j.name, "kind": j.kind, "adapter": j.adapter, "counts": st.counts,
                         "why": st.reason, "agreement": rep.get("agreement"), "interval": rep.get("interval"),
                         "validated_on": rep.get("session_ids")})
        text = "\n".join(f"{r['id']}  {r['adapter']:<10} {r['kind']:<12} "
                         f"{'counts' if r['counts'] else 'does not count'}: {r['why']}" for r in rows) or "no judges"
        emit({"judges": rows}, wants_json(ctx, as_json), text)

    app.add_typer(grp, name="judge")
