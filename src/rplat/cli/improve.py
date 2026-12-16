"""Recipes, the ladder, preflight, the training queue, the cost ledger, the stage advisor and promotion.

  rplat ladder                                                    # the rungs and their bounds
  rplat recipe add rung1.yaml                                     # store a recipe version
  rplat preflight --recipe rung1.yaml --revision ds_...           # every check, and the cost estimate
  rplat queue run --recipe rung1.yaml --revision ds_... --member mem_...
  rplat ledger                                                    # spend against the cap
  rplat ledger approve ev_...                                     # a signed-in person's yes
  rplat ledger settle cost_... --amount 0 --reason "..." --member mem_...   # a stranded estimate, by hand
  rplat advise cmp_... --rung 1                                   # continue, climb or stop (a recommendation)
  rplat promote ck_... --station sim6 --member mem_...
  rplat promotion check --station sim6 --member mem_...           # regression check, restore on regression
  rplat promotion history --station sim6

Settings (cap, ask threshold, regression rule) are in ``<home>/improve.yaml`` unless ``--settings`` names another
file (see ``rplat.improve.ledger`` and ``rplat.improve.promote``). Exit codes: 0 done, 1 failed, 2 refused before
anything started, 3 waiting for a person's yes (queue) or regressed and restored (promotion check).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

SettingsOption = typer.Option(None, "--settings", help="Improve settings (YAML). Default: <home>/improve.yaml.")
WorkspaceOption = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")


def _platform() -> Any:
    from rplat.platform import Platform

    return Platform()


def _ws(workspace: str | None) -> str:
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    return workspace or LOCAL_WORKSPACE_ID


def _load() -> str:
    try:
        a, b, c = os.getloadavg()
        return f"load average {a:.2f} {b:.2f} {c:.2f}"
    except OSError:
        return "load average unknown"


def _refuse(msg: str, code: int = 2) -> None:
    typer.echo(f"refused: {msg}", err=True)
    raise typer.Exit(code)


def _recipe(path: Path) -> Any:
    from rplat.improve.recipe import RecipeConfig, RecipeRefused

    try:
        return RecipeConfig.load(path)
    except RecipeRefused as e:
        _refuse(str(e))


def _ledger_text(s: dict[str, Any]) -> str:
    st = s["settings"]
    lines = [f"ledger {s['workspace_id']}  ({st['source']})",
             f"  total cap {st['total_cap']} {st['currency']}  ask above {st['ask_above']} {st['currency']}"]
    for p in st["problems"]:
        lines.append(f"  settings problem (paid jobs refused): {p}")
    if not s["ok"]:
        lines += [f"  LEDGER REFUSED: {p}" for p in s["problems"]]
        return "\n".join(lines)
    lines.append(f"  spent {s['committed']} of {st['total_cap']} {st['currency']} (actuals {s['actuals']}, "
                 f"outstanding estimates {s['outstanding']}), remaining {s['remaining']}")
    for r in s["rows"]:
        link = f"against {r['against']}" if r["against"] else (f"approved {r['approval_id']}" if r["approval_id"]
                                                               else "")
        job = f"  job {r['training_job_id']}" if r["training_job_id"] else ""
        if r.get("settled"):
            job += f"  settled by hand by {r['settled'].get('by')}: {r['settled'].get('reason')}"
        lines.append(f"  #{r['seq']} {r['kind']:8} {r['amount']:>9} {r['currency']}  {r['id']}  {r['provider']}: "
                     f"{r['resource']}  {link}{job}".rstrip())
    if not s["rows"]:
        lines.append("  no jobs yet")
    return "\n".join(lines)


def spend_approver(p: Any) -> Any:
    """Who is signed in, as a spend ``Approver``: nobody (refused by name) without a login or a token."""
    from rplat.cli import login as login_cli
    from rplat.improve.ledger import NoSignedInMember, approver_for

    try:
        login = login_cli._login()
    except Exception as e:  # noqa: BLE001  no login (or a broken one): nobody can say yes
        return NoSignedInMember(" ".join(str(e).split()) or type(e).__name__)
    from rplat.api.auth import Access

    return approver_for(Access(p.meta, login), login_cli.saved_token())


def register(app: typer.Typer) -> None:
    @app.command("ladder")
    def ladder_cmd(ctx: typer.Context, as_json: bool = JsonOption) -> None:
        """The ladder of improvement methods, cheapest first: built rungs and their bounds, then planned ones."""
        from rplat.improve.ladder import PLANNED, RUNGS

        data = {"rungs": [r.to_dict() for r in RUNGS], "planned": [{"name": n, "pr": pr} for n, pr in PLANNED]}
        lines = [f"rung {r.number} {r.name}: {r.summary} (layers up to {r.max_hidden}, steps up to {r.max_steps}, "
                 f"cap up to {r.max_seconds:g} s)" for r in RUNGS]
        lines += [f"planned: {n} ({pr})" for n, pr in PLANNED]
        emit(data, wants_json(ctx, as_json), "\n".join(lines))

    rgrp = typer.Typer(help="Recipes as config: one YAML file per recipe, stored as versions.", no_args_is_help=True)

    @rgrp.command("add")
    def recipe_add(ctx: typer.Context, path: Path = typer.Argument(..., help="Recipe file (YAML)."),
                   workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Store RECIPE as a version (the same settings as the newest version reuse it)."""
        from rplat.improve.recipe import RecipeRefused, store_recipe

        cfg = _recipe(path)
        try:
            rec, made = store_recipe(_platform().meta, _ws(workspace), cfg)
        except RecipeRefused as e:
            _refuse(str(e))
        emit({"recipe_id": rec.id, "key": rec.key, "version": rec.version, "rung": rec.rung, "made": made},
             wants_json(ctx, as_json),
             f"{rec.id}  {rec.key} v{rec.version}  rung {cfg.rung.number} ({rec.rung})"
             + ("" if made else "  (same as the newest version: reused)"))

    @rgrp.command("list")
    def recipe_list(ctx: typer.Context, workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Every stored recipe version."""
        from rplat.schema import Recipe

        ws = _ws(workspace)
        recs = sorted((r for r in _platform().meta.find(Recipe) if r.workspace_id == ws),
                      key=lambda r: (r.key, r.version))
        emit([{"recipe_id": r.id, "key": r.key, "version": r.version, "rung": r.rung} for r in recs],
             wants_json(ctx, as_json),
             "\n".join(f"{r.id}  {r.key} v{r.version}  rung {r.rung}" for r in recs) or "no recipes")

    app.add_typer(rgrp, name="recipe")

    @app.command("preflight")
    def preflight_cmd(ctx: typer.Context, recipe: Path = typer.Option(..., "--recipe", help="Recipe file (YAML)."),
                      revision: str = typer.Option(..., "--revision", help="Dataset revision id (ds_...)."),
                      workspace: str = WorkspaceOption, settings: Path = SettingsOption,
                      as_json: bool = JsonOption) -> None:
        """Every check a job must pass before it is admitted, and its cost estimate. Exit 2 if any fails."""
        from rplat.improve.ledger import SpendPolicy
        from rplat.improve.preflight import preflight

        cfg = _recipe(recipe)
        p = _platform()
        pol = SpendPolicy.load(p.home, settings)
        pf = preflight(p, cfg, revision, workspace_id=_ws(workspace), currency=pol.currency)
        emit(pf.to_dict(), wants_json(ctx, as_json), ("preflight passed\n" if pf.ok else "preflight FAILED\n")
             + pf.text())
        if not pf.ok:
            raise typer.Exit(2)

    qgrp = typer.Typer(help="The training queue: preflight, the ledger, the job, its actual.", no_args_is_help=True)

    @qgrp.command("run")
    def queue_run(ctx: typer.Context, recipe: Path = typer.Option(..., "--recipe", help="Recipe file (YAML)."),
                  revision: str = typer.Option(..., "--revision", help="Dataset revision id (ds_...)."),
                  member: str = typer.Option(..., "--member", help="Member id of who asks for the job."),
                  request: str = typer.Option(None, "--request", help="The approved spend request (ev_...), for a "
                                              "job above the ask threshold."),
                  workspace: str = WorkspaceOption, settings: Path = SettingsOption,
                  as_json: bool = JsonOption) -> None:
        """Run a recipe as a job through preflight and the ledger (A10's training). Exit 3: waiting for a yes."""
        from rplat.improve.ledger import ApprovalNeeded, SpendPolicy
        from rplat.improve.queue import JobRefused, submit

        cfg = _recipe(recipe)
        p = _platform()
        load_before = os.getloadavg()
        try:
            res = submit(p, cfg, revision_id=revision, member_id=member, workspace_id=_ws(workspace),
                         policy=SpendPolicy.load(p.home, settings), request_id=request)
        except ApprovalNeeded as e:
            emit({"status": "waiting_approval", "request_id": e.request_id, "reasons": list(e.reasons)},
                 wants_json(ctx, as_json), f"waiting for a person's yes: {e}\n  rplat ledger approve {e.request_id}"
                 f"  (signed in), then run again with --request {e.request_id}")
            raise typer.Exit(3) from None
        except JobRefused as e:
            _refuse(str(e))
        load_after = os.getloadavg()
        data = res.to_dict() | {"load_before": list(load_before), "load_after": list(load_after)}
        secs = res.outcome.seconds if res.outcome else None
        text = "\n".join([
            f"{res.status}: recipe {cfg.key}"
            + (f" v{res.recipe.version}" if res.recipe else "") + f" rung {cfg.rung.number} ({cfg.rung.name})  "
            f"job {res.training_job_id}",
            f"  checkpoint {data['checkpoint_id']}" + (f" in {secs:.1f} s" if secs is not None else "")
            + f" (load average {load_before[0]:.2f} before, {load_after[0]:.2f} after)",
            f"  ledger: estimate {res.estimate.amount} ({res.estimate.id}), actual {res.actual.amount} "
            f"({res.actual.id}) {res.actual.currency}"] + ([f"  error: {res.error}"] if res.error else []))
        emit(data, wants_json(ctx, as_json), text)
        if res.status != "succeeded":
            raise typer.Exit(1)

    app.add_typer(qgrp, name="queue")

    lgrp = typer.Typer(help="The cost ledger: spend against the cap, and a person's yes above the ask threshold.",
                       invoke_without_command=True)

    @lgrp.callback()
    def ledger_show(ctx: typer.Context, workspace: str = WorkspaceOption, settings: Path = SettingsOption,
                    as_json: bool = JsonOption) -> None:
        """Spend against the cap: every estimate and actual, in order."""
        if ctx.invoked_subcommand is not None:
            return
        from rplat.improve.ledger import Ledger, SpendPolicy

        p = _platform()
        s = Ledger(p.meta, _ws(workspace), SpendPolicy.load(p.home, settings)).summary()
        emit(s, wants_json(ctx, as_json), _ledger_text(s))
        if not s["ok"]:
            raise typer.Exit(1)

    @lgrp.command("requests")
    def ledger_requests(ctx: typer.Context, workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Spend approval requests and whether each has a yes."""
        from rplat.improve.ledger import REQUEST_EVENT, approvals_of
        from rplat.schema import Event

        meta = _platform().meta
        ws = _ws(workspace)
        reqs = [e for e in meta.find(Event, type=REQUEST_EVENT) if e.workspace_id == ws]
        out = [{"request_id": e.id, **e.model_dump(mode="json")["data"], "approvals": [a.id for a in approvals_of(meta, e)]} for e in reqs]
        emit(out, wants_json(ctx, as_json), "\n".join(
            f"{d['request_id']}  {d['amount']} {d['currency']}  {d['provider']}: {d['resource']}  "
            + (f"approved {', '.join(d['approvals'])}" if d["approvals"] else "waiting") for d in out) or "none")

    @lgrp.command("approve")
    def ledger_approve(ctx: typer.Context, request: str = typer.Argument(..., help="Spend request id (ev_...)."),
                       as_json: bool = JsonOption) -> None:
        """Say yes to a job above the ask threshold. Needs a person signed in (rplat login) with the role that runs
        training in the request's workspace; an agent key is refused."""
        from rplat.improve.ledger import ApprovalRefused, approve
        from rplat.schema import Event

        p = _platform()
        req = p.meta.try_get(Event, request)
        if req is None:
            _refuse(f"no_such_request: no spend approval request {request}")
        approver = spend_approver(p)
        try:
            ev = approve(p.meta, approver, request, req.workspace_id)
        except ApprovalRefused as e:
            _refuse(str(e))
        emit({"approval_id": ev.id, **ev.model_dump(mode="json")["data"]}, wants_json(ctx, as_json),
             f"approved {request}: {ev.data['amount']} {ev.data['currency']} by member {ev.data['member_id']} "
             f"({ev.id})")

    @lgrp.command("settle")
    def ledger_settle(ctx: typer.Context, estimate: str = typer.Argument(..., help="Estimate row id (cost_...)."),
                      amount: str = typer.Option(..., "--amount", help="What the job cost, as plain money "
                                                 "(\"0.40\"). Anything but the estimate needs a person "
                                                 "signed in."),
                      reason: str = typer.Option(..., "--reason", help="Why it is settled by hand (recorded)."),
                      member: str = typer.Option(..., "--member", help="Member id of who settles it."),
                      workspace: str = WorkspaceOption, settings: Path = SettingsOption,
                      as_json: bool = JsonOption) -> None:
        """Settle a stranded estimate by hand (its job was killed before it recorded its actual): record its actual,
        named as settled by hand. An estimate of a compute run's attempt is closed with rplat jobs close."""
        from rplat.improve.ledger import ApprovalRefused, Ledger, SpendPolicy, SpendRefused

        p = _platform()
        try:
            row = Ledger(p.meta, _ws(workspace), SpendPolicy.load(p.home, settings)).settle(
                estimate, amount, reason=reason, member_id=member, approver=spend_approver(p))
        except (SpendRefused, ApprovalRefused) as e:
            _refuse(str(e))
        emit({"actual_id": row.id, "against": estimate, "amount": str(row.amount), "currency": row.currency,
              "recorded_by": row.recorded_by}, wants_json(ctx, as_json),
             f"settled {estimate} by hand: actual {row.amount} {row.currency} ({row.id}) by {row.recorded_by}")

    app.add_typer(lgrp, name="ledger")

    @app.command("advise")
    def advise_cmd(ctx: typer.Context, comparison: str = typer.Argument(..., help="Comparison id (cmp_...)."),
                   rung: str = typer.Option(..., "--rung", help="The rung the candidate was trained on."),
                   target: float = typer.Option(None, "--target", help="Success rate that is good enough to stop."),
                   as_json: bool = JsonOption) -> None:
        """Recommend continue, climb or stop from a stored comparison. Only a recommendation: nothing is started."""
        from rplat.data.index import Index
        from rplat.improve.advisor import AdviceRefused, advise_stored

        platform = _platform()
        try:
            a = advise_stored(platform.meta, comparison, rung_of_candidate=rung, target=target,
                              index=Index(platform.home / "index"))
        except AdviceRefused as e:
            _refuse(str(e))
        emit(a.to_dict(), wants_json(ctx, as_json),
             f"{a.verdict}  (rung {a.rung}" + (f", next rung {a.next_rung}" if a.next_rung else "") + ")\n"
             + "\n".join(f"  {r}" for r in a.reasons) + "\n  a recommendation only: nothing was started")

    def _station_args(station: str, config: Path | None) -> tuple[Any, bool]:
        from rplat.config import Config, ConfigError
        from rplat.station.discovery import load_wiring, require_allowed

        if station != "sim6":
            _refuse(f"unknown station {station!r}; known: sim6")
        try:
            cfg = Config.load(create_home=False)
            require_allowed("robot", "sim6", cfg.allow_fakes)
            wiring = load_wiring(config)
        except ConfigError as e:
            _refuse(str(e))
            raise
        if wiring.station != station:
            _refuse(f"the station config names station {wiring.station!r}, not {station!r}")
        return wiring, cfg.allow_fakes

    @app.command("promote")
    def promote_cmd(ctx: typer.Context, checkpoint: str = typer.Argument(..., help="Checkpoint id (ck_...)."),
                    station: str = typer.Option(..., "--station", help="Which station: sim6."),
                    member: str = typer.Option(..., "--member", help="Member id of who promotes."),
                    comparison: str = typer.Option(None, "--comparison", help="The comparison behind it (cmp_...)."),
                    config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                    workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Make CHECKPOINT the station's default, after A10's start verification for that station and host."""
        from rplat.improve.promote import PointerStale, PromotionRefused, promote

        wiring, allow = _station_args(station, config)
        try:
            rec = promote(_platform(), checkpoint, station=station, member_id=member, workspace_id=_ws(workspace),
                          comparison_id=comparison, wiring=wiring, allow_fakes=allow)
        except PromotionRefused as e:
            _refuse(str(e))
        except PointerStale as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1) from None
        emit(rec.model_dump(mode="json"), wants_json(ctx, as_json),
             f"{rec.id}  promote {rec.checkpoint_id} on {station}  baseline (last good) "
             f"{rec.previous_checkpoint_id}  by {rec.approved_by}")

    pgrp = typer.Typer(help="Promotion history and the regression check.", no_args_is_help=True)

    @pgrp.command("check")
    def promotion_check(ctx: typer.Context, station: str = typer.Option(..., "--station", help="Which station: sim6."),
                        member: str = typer.Option(..., "--member", help="Member id of who runs the check."),
                        config: Path = typer.Option(None, "--config", "-c", help="Station config (YAML)."),
                        settings: Path = SettingsOption, workspace: str = WorkspaceOption,
                        as_json: bool = JsonOption) -> None:
        """Compare the promoted checkpoint with its recorded baseline on the station; restore the baseline if it
        regressed. Exit 0 passed, 3 regressed and off the station (restored by this check or another, or the
        station moved on to a newer promotion that runs), 1 incomplete or restore refused, 2 refused."""
        import time

        from rplat.improve.promote import CheckRefused, PromotionRefused, RegressionRule, check_regression

        wiring, allow = _station_args(station, config)
        p = _platform()
        rule = RegressionRule.load(p.home, settings)
        load_before, t0 = _load(), time.perf_counter()
        try:
            res = check_regression(p, station=station, member_id=member, workspace_id=_ws(workspace), rule=rule,
                                   wiring=wiring, allow_fakes=allow)
        except (CheckRefused, PromotionRefused) as e:
            _refuse(str(e))
        secs, load_after = time.perf_counter() - t0, _load()
        d = res.to_dict() | {"seconds": round(secs, 3), "load_before": load_before, "load_after": load_after}
        lines = [f"regression check {res.status}: {res.checkpoint_id} against baseline {res.baseline_id}",
                 *[f"  {r}" for r in res.reasons],
                 f"  plan {res.plan_id}  comparison {d['comparison_id']}  check event {res.event.id}",
                 f"  {secs:.1f} s ({load_before} before, {load_after} after)"]
        if res.restored is not None:
            lines.append(f"  RESTORED {res.restored.checkpoint_id} as {res.restored.id} (logged {res.restore_event.id})")
        elif res.restored_by is not None:
            lines.append(f"  ALREADY RESTORED {res.restored_by.checkpoint_id} as {res.restored_by.id} by another check "
                         f"(logged {res.restore_event.id})")
        elif res.superseded_by is not None:
            lines.append(f"  SUPERSEDED: the station moved on to {res.superseded_by.id}, which runs "
                         f"{res.restore_event.data['station_checkpoint_id']}; nothing to restore (logged "
                         f"{res.restore_event.id})")
        elif res.restore_event is not None:
            lines.append(f"  RESTORE REFUSED (logged {res.restore_event.id})")
        emit(d, wants_json(ctx, as_json), "\n".join(lines))
        if res.status == "regressed":
            off = res.restored is not None or res.restored_by is not None or res.superseded_by is not None
            raise typer.Exit(3 if off else 1)
        if res.status != "passed":
            raise typer.Exit(1)

    @pgrp.command("history")
    def promotion_history(ctx: typer.Context, station: str = typer.Option(..., "--station", help="Which station."),
                          workspace: str = WorkspaceOption, as_json: bool = JsonOption) -> None:
        """Every promotion and restore on the station, the checks, and its default now."""
        from rplat.improve.promote import PromotionRefused, _station, history, station_default

        p = _platform()
        ws = _ws(workspace)
        try:
            st = _station(p.meta, station, ws)
            h = history(p.meta, ws, st.id)
        except PromotionRefused as e:
            _refuse(str(e))
        try:
            default: str | None = station_default(p.meta, ws, st.id)
            why = ""
        except PromotionRefused as e:
            default, why = None, str(e)
        rows = [{"seq": i, "id": r.id, "action": r.action, "checkpoint_id": r.checkpoint_id,
                 "previous_checkpoint_id": r.previous_checkpoint_id, "comparison_id": r.comparison_id,
                 "approved_by": r.approved_by, "good": h.is_good(i),
                 "checks": [{"id": e.id, "regressed": e.data.get("regressed"), "reasons": list(e.data["reasons"])}
                            for e in h.checks_of(r.id)]} for i, r in enumerate(h.rows)]
        lines = [f"station {station} ({st.id}) default {default or 'NONE: ' + why}"]
        for r in rows:
            checks = "; ".join(f"check {c['id']} regressed={c['regressed']}" for c in r["checks"])
            lines.append(f"  #{r['seq']} {r['action']:8} {r['checkpoint_id']}  baseline {r['previous_checkpoint_id']}"
                         f"  good={r['good']}" + (f"  {checks}" if checks else ""))
        emit({"station_id": st.id, "default": default, "rows": rows}, wants_json(ctx, as_json), "\n".join(lines))

    app.add_typer(pgrp, name="promotion")
