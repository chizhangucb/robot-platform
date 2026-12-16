"""Compute jobs on this machine, a rented GPU or an on-prem box, by config (``<home>/compute.yaml``).

  rplat jobs targets                                              # configured targets and whether each can run
  rplat jobs run --on gpu --name fit --max-seconds 600 --member mem_... -- python train.py
  rplat jobs resume job_... --member mem_...                      # a failed run, from its mirror
  rplat jobs list                                                 # state, cost so far, anything still running
  rplat jobs sweep [--on gpu] [--terminate]                       # leftovers: alert, and stop them
  rplat jobs close job_... --attempt 2 --amount 0.40 --reason "..." --member mem_...   # what nothing else ends

Every attempt goes through the cost ledger (``rplat ledger``): its maximum is admitted against the cap before it
starts, and its actual is recorded once the provider says it stopped. Exit codes: 0 done, 1 failed (or something
still bills, or a provider could not be checked, or a teardown could not be confirmed, or a charge cannot be told,
or a sweep found a problem it could not settle, or checkpoints were lost: not all mirrored before the machine was
stopped at its cap), 2 refused before anything started, 3 waiting for a person's yes.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import typer

from rplat.cli import JsonOption, emit, wants_json

ComputeOption = typer.Option(None, "--compute-settings", help="Compute targets (YAML). Default: <home>/compute.yaml.")
SpendOption = typer.Option(None, "--settings", help="Improve settings (YAML) with the spend cap. Default: "
                           "<home>/improve.yaml.")
WorkspaceOption = typer.Option(None, "--workspace", help="Workspace id (default: the local one).")
TeardownOption = typer.Option(30.0, "--teardown-s", help="How long to wait for the provider to say a stopped "
                              "resource stopped.")


def _platform() -> Any:
    from rplat.platform import Platform

    return Platform()


def _ws(workspace: str | None) -> str:
    from rplat.station.snapshot import LOCAL_WORKSPACE_ID

    return workspace or LOCAL_WORKSPACE_ID


def _refuse(msg: str, code: int = 2) -> None:
    typer.echo(f"refused: {msg}", err=True)
    raise typer.Exit(code)


def _env(pairs: list[str]) -> dict[str, str]:
    out = {}
    for p in pairs or []:
        k, sep, v = p.partition("=")
        if not sep or not k:
            _refuse(f"--env takes NAME=VALUE, got {p!r}")
        out[k] = v
    return out


def _load() -> str:
    try:
        a, b, c = os.getloadavg()
        return f"load average {a:.2f} {b:.2f} {c:.2f}"
    except OSError:
        return "load average unknown"


def _flags(r: Any) -> list[str]:
    """What still needs a person after a run, whatever its state says."""
    out = []
    if any(a.leftovers for a in r.attempts):
        out.append("LEFTOVER STILL BILLING")
    if any(a.teardown_unconfirmed for a in r.attempts):
        out.append("TEARDOWN UNCONFIRMED")
    if any(a.cost_unknown for a in r.attempts):
        out.append("COST UNKNOWN")
    if any(a.unmirrored for a in r.attempts):
        out.append("CHECKPOINTS LOST")
    return out


def _run_text(r: Any) -> str:
    flags = _flags(r)
    lines = [f"{r.state}{' BUT ' + ', '.join(flags) if flags else ''}: run {r.run_id}  ({r.reason})"]
    for a in r.attempts:
        lines.append(f"  attempt {a.number} {a.state}{' (dropped)' if a.dropped else ''}  job {a.job_id}  "
                     f"cost {a.cost_usd:.6f} USD  estimate {a.estimate_id}  actual {a.actual_id}"
                     + (f"  resumed from {len(a.resumed_from)} mirrored files" if a.resumed_from else "")
                     + (f"  LEFTOVER still billing: {a.leftovers}" if a.leftovers else "")
                     + (f"  TEARDOWN UNCONFIRMED: {a.teardown_unconfirmed}; estimate outstanding, alert raised"
                        if a.teardown_unconfirmed else "")
                     + (f"  COST UNKNOWN: {a.cost_unknown}; settle it with rplat jobs close {r.run_id} --attempt "
                        f"{a.number}" if a.cost_unknown else "")
                     + (f"  CHECKPOINTS LOST: {a.lost if a.lost is not None else 'which ones cannot be told'} "
                        f"({a.unmirrored}); machine stopped, alert raised" if a.unmirrored else ""))
        if a.detail:
            lines.append(f"    {a.detail}")
    lines.append(f"  mirrored: {', '.join(r.mirrored) or 'nothing'}")
    if r.expected is not None:
        lines.append(f"  expected cost {r.expected.usd} USD ({r.expected.detail})")
    if r.request_id:
        lines.append(f"  waiting for a yes: rplat ledger approve {r.request_id}, then rplat jobs resume {r.run_id} "
                     f"--request {r.request_id}")
    lines.append(f"  {_load()}")
    return "\n".join(lines)


def _finish(ctx: typer.Context, as_json: bool, res: Any) -> None:
    emit(res.to_dict() | {"load": _load()}, wants_json(ctx, as_json), _run_text(res))
    if res.state == "waiting_approval":
        raise typer.Exit(3)
    if res.state != "succeeded" or _flags(res):
        raise typer.Exit(1)


def _injector(drop_after_checkpoints: int | None, drop_after_s: float | None, leak: bool) -> Any:
    if drop_after_checkpoints is None and drop_after_s is None and not leak:
        return None

    def inject(adapter: Any, attempt: int) -> None:
        if attempt != 1:
            return
        if not adapter.has("fault_injection"):
            raise ValueError("this target's adapter does not take injected failures")
        if drop_after_checkpoints is not None or drop_after_s is not None:
            adapter.drop_next(after_s=drop_after_s, after_checkpoints=drop_after_checkpoints,
                              reason="injected from the command line")
        if leak:
            adapter.leak_next(ignored_terminates=1)
    return inject


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Compute jobs: by config, mirrored, resumed, tracked to termination.", no_args_is_help=True)

    @grp.command("targets")
    def targets_cmd(ctx: typer.Context, compute_settings: Path = ComputeOption, as_json: bool = JsonOption) -> None:
        """Every configured target, its adapter, and whether it can run here (or what it needs)."""
        from rplat import slots
        from rplat.improve.jobs import JobsRefused, load_targets

        p = _platform()
        try:
            ts = load_targets(p.home, compute_settings)
        except JobsRefused as e:
            _refuse(str(e))
        out = []
        for t in ts.values():
            cls = slots.adapters("compute")[t.adapter]
            ok, why = cls.available()
            out.append(t.to_dict() | {"available": ok, "needs": why, "paid": "paid" in cls.CAPABILITIES,
                                      "fake": bool(cls.__dict__.get("FAKE"))})
        emit(out, wants_json(ctx, as_json), "\n".join(
            f"{d['name']}: {d['adapter']}{' (paid)' if d['paid'] else ''}{' (fake)' if d['fake'] else ''}  "
            + ("ready" if d["available"] else f"unavailable: {d['needs']}") for d in out))

    @grp.command("run", context_settings={"allow_interspersed_args": False})
    def run_cmd(ctx: typer.Context,
                command: list[str] = typer.Argument(..., help="The command, after --."),
                on: str = typer.Option(..., "--on", help="Target name from compute.yaml (local without a file)."),
                name: str = typer.Option(..., "--name", help="What the job is, for people and for measured "
                                         "estimates."),
                max_seconds: float = typer.Option(..., "--max-seconds", help="Cap per attempt, in seconds."),
                member: str = typer.Option(..., "--member", help="Member id of who asks for the job."),
                gpu: str = typer.Option(None, "--gpu", help="Machine to rent, as the target names it."),
                attempts: int = typer.Option(3, "--attempts", help="Attempts allowed (a dropped one resumes)."),
                env: list[str] = typer.Option(None, "--env", help="NAME=VALUE for the job (repeatable)."),
                request: str = typer.Option(None, "--request", help="The approved spend request (ev_...)."),
                inject_drop_after_checkpoints: int = typer.Option(
                    None, "--inject-drop-after-checkpoints", help="Fault injection: lose attempt 1's machine once it "
                    "wrote this many checkpoints (adapters with fault_injection only)."),
                inject_drop_after_s: float = typer.Option(None, "--inject-drop-after-s",
                                                          help="Fault injection: lose attempt 1's machine after S s."),
                inject_leak: bool = typer.Option(False, "--inject-leak", help="Fault injection: attempt 1's machine "
                                                 "keeps billing after its job ends and ignores the first terminate "
                                                 "(the teardown asks again)."),
                workspace: str = WorkspaceOption, settings: Path = SpendOption,
                compute_settings: Path = ComputeOption, teardown_s: float = TeardownOption,
                as_json: bool = JsonOption) -> None:
        """Run COMMAND on a target as one run; a dropped attempt resumes from the mirror. Exit 3: waiting."""
        from rplat.improve.jobs import JobsRefused, run_job
        from rplat.improve.ledger import ApprovalNeeded, SpendPolicy

        p = _platform()
        try:
            res = run_job(p, target=on, name=name, command=command, max_seconds=max_seconds,
                          workspace_id=_ws(workspace),
                          member_id=member, gpu=gpu, env=_env(env), max_attempts=attempts,
                          policy=SpendPolicy.load(p.home, settings), request_id=request, settings=compute_settings,
                          before_attempt=_injector(inject_drop_after_checkpoints, inject_drop_after_s, inject_leak),
                          poll_s=0.05, mirror_every_s=0.2, teardown_s=teardown_s)
        except ApprovalNeeded as e:
            emit({"status": "waiting_approval", "request_id": e.request_id, "reasons": list(e.reasons)},
                 wants_json(ctx, as_json), f"waiting for a person's yes: {e}\n  rplat ledger approve {e.request_id}"
                 f"  (signed in), then run again with --request {e.request_id}")
            raise typer.Exit(3) from None
        except JobsRefused as e:
            _refuse(str(e))
        _finish(ctx, as_json, res)

    @grp.command("resume")
    def resume_cmd(ctx: typer.Context, run: str = typer.Argument(..., help="Run id (job_...)."),
                   member: str = typer.Option(..., "--member", help="Member id of who asks for the job."),
                   attempts: int = typer.Option(3, "--attempts", help="More attempts allowed."),
                   env: list[str] = typer.Option(None, "--env", help="NAME=VALUE again: values are never stored."),
                   request: str = typer.Option(None, "--request", help="The approved spend request (ev_...)."),
                   workspace: str = WorkspaceOption, settings: Path = SpendOption,
                   compute_settings: Path = ComputeOption, teardown_s: float = TeardownOption,
                   as_json: bool = JsonOption) -> None:
        """Continue a failed, cancelled or waiting run from its mirror, with the command it ran."""
        from rplat.improve.jobs import JobsRefused, journal, run_job
        from rplat.improve.ledger import ApprovalNeeded, SpendPolicy

        p = _platform()
        ws = _ws(workspace)
        h = journal(p.meta, ws, run).head
        if h is None:
            _refuse(f"no run {run} in workspace {ws}")
        given = _env(env)
        if sorted(given) != list(h.get("env_keys") or []):
            _refuse(f"run {run} ran with env {list(h.get('env_keys') or [])}; give the same names with --env")
        try:
            res = run_job(p, target=h["target"], name=h["name"], command=list(h["command"]),
                          max_seconds=float(h["max_seconds"]), workspace_id=ws, member_id=member, gpu=h.get("gpu"),
                          env=given, max_attempts=attempts, policy=SpendPolicy.load(p.home, settings),
                          request_id=request, settings=compute_settings, resume_run=run, poll_s=0.05,
                          mirror_every_s=0.2, teardown_s=teardown_s)
        except ApprovalNeeded as e:
            emit({"status": "waiting_approval", "request_id": e.request_id, "reasons": list(e.reasons)},
                 wants_json(ctx, as_json), f"waiting for a person's yes: {e}")
            raise typer.Exit(3) from None
        except JobsRefused as e:
            _refuse(str(e))
        _finish(ctx, as_json, res)

    def _sweep_all(p: Any, ws: str, only: str | None, terminate: bool, compute_settings: Path | None,
                   teardown_s: float = 30.0) -> list[Any]:
        from rplat.improve.jobs import JobsRefused, SweepReport, load_targets, sweep

        try:
            ts = load_targets(p.home, compute_settings)
        except JobsRefused as e:
            _refuse(str(e))
        if only is not None and only not in ts:
            _refuse(f"no target {only!r}; configured: {sorted(ts)}")
        reps = []
        for name in ([only] if only else sorted(ts)):
            try:
                reps.append(sweep(p, name, workspace_id=ws, terminate=terminate, settings=compute_settings,
                                  teardown_s=teardown_s))
            except JobsRefused as e:
                r = SweepReport(name)
                r.problems.append(str(e))
                reps.append(r)
        return reps

    @grp.command("list")
    def list_cmd(ctx: typer.Context, workspace: str = WorkspaceOption, compute_settings: Path = ComputeOption,
                 as_json: bool = JsonOption) -> None:
        """Every run: state, attempts and cost so far; then anything still running or billing, from each provider's
        own list. Exit 1 if a leftover still bills, a target could not be checked, or a sweep found a problem (a
        charge that cannot be told, an attempt it cannot end): each needs a person."""
        from rplat.improve.jobs import leftover_alerts, list_runs

        p = _platform()
        ws = _ws(workspace)
        reps = _sweep_all(p, ws, None, False, compute_settings)
        runs = list_runs(p, ws)
        alerts = [e.model_dump(mode="json") for e in leftover_alerts(p.meta, ws)]
        data = {"runs": runs, "providers": [r.to_dict() for r in reps], "alerts": alerts}
        lines = []
        for r in runs:
            lines.append(f"{r['run_id']}  {r['state']:16} {r['target']}/{r['adapter']}  {r['name']}  spent "
                         f"{r['spent']} USD" + (f" + at most {r['outstanding']} outstanding" if r["outstanding"] !=
                                                "0.00" else ""))
            for a in r["attempts"]:
                lines.append(f"    attempt {a['attempt']} {a['state']}{' (dropped)' if a['dropped'] else ''}  "
                             f"job {a['job_id']}  " + (f"actual {a['actual']}" if a["actual"] is not None else
                                                      (f"estimate {a['estimate']} (no actual yet)"
                                                       if a["estimate"] is not None else "no estimate"))
                             + ("  LEFTOVER" if a["leftover"] else "")
                             + (f"  closed by hand by {a['closed_by']}" if a.get("closed_by") else "")
                             + (f"  CHECKPOINTS LOST: {a['lost'] if a['lost'] is not None else 'which cannot be told'}"
                                if a["unmirrored"] else ""))
            for prob in r["problems"]:
                lines.append(f"    journal problem: {prob}")
        if not runs:
            lines.append("no runs")
        lines.append("still running:")
        any_running = False
        for rep in reps:
            for rid in rep.in_flight:
                lines.append(f"  {rep.target}: {rid} (a running job)")
                any_running = True
            for x in rep.elsewhere:
                lines.append(f"  {rep.target}: {x['resource']} belongs to target {x['target']} (run {x['run_id']})")
                any_running = True
            for x in rep.leftovers:
                res = x["resource"]
                lines.append(f"  {rep.target}: LEFTOVER {res['id']} {res['state']} at {res['usd_per_hour']} USD/h, "
                             f"{res['cost_usd']:.6f} USD so far ({x['why']}; run {x['run_id']})")
                any_running = True
            for prob in rep.problems:
                lines.append(f"  {rep.target}: cannot check: {prob}")
        unchecked = [rep.target for rep in reps if rep.unchecked]
        problems = any(rep.problems for rep in reps)
        if unchecked:
            lines.append(f"  unknown: {', '.join(unchecked)} could not be checked")
        elif problems:
            lines.append("  not settled: the problems above need a person (rplat jobs close)")
        elif not any_running:
            lines.append("  nothing")
        emit(data, wants_json(ctx, as_json), "\n".join(lines))
        if unchecked or problems or any(rep.billing_leftovers for rep in reps):
            raise typer.Exit(1)

    @grp.command("sweep")
    def sweep_cmd(ctx: typer.Context, on: str = typer.Option(None, "--on", help="One target (default: all)."),
                  terminate: bool = typer.Option(False, "--terminate", help="Stop every leftover found."),
                  workspace: str = WorkspaceOption, compute_settings: Path = ComputeOption,
                  teardown_s: float = TeardownOption, as_json: bool = JsonOption) -> None:
        """Find resources that bill with no running job (an alert each); with --terminate, stop them and record
        their actuals once the provider says they stopped. Exit 1 if anything still bills, a target could not be
        checked, or a problem was found that the sweep could not settle."""
        p = _platform()
        reps = _sweep_all(p, _ws(workspace), on, terminate, compute_settings, teardown_s)
        lines = []
        for rep in reps:
            lines.append(f"{rep.target}: {len(rep.leftovers)} leftover(s), {len(rep.in_flight)} running, "
                         f"terminated {rep.terminated or 'none'}, actuals recorded {rep.actuals or 'none'}"
                         + (f", runs ended {rep.ended}" if rep.ended else ""))
            lines += [f"  {x['resource']}: belongs to target {x['target']} (run {x['run_id']}), left alone"
                      for x in rep.elsewhere]
            lines += [f"  {x['resource']['id']}: {x['why']} (run {x['run_id']})" for x in rep.leftovers]
            lines += [f"  problem: {x}" for x in rep.problems]
        emit([r.to_dict() for r in reps], wants_json(ctx, as_json), "\n".join(lines) or "no targets")
        still = _sweep_all(p, _ws(workspace), on, False, compute_settings) if terminate else reps
        if any(r.billing_leftovers or r.unchecked or r.problems for r in still) or any(r.problems for r in reps):
            raise typer.Exit(1)

    @grp.command("close")
    def close_cmd(ctx: typer.Context, run: str = typer.Argument(..., help="Run id (job_...)."),
                  attempt: int = typer.Option(..., "--attempt", help="The attempt to close."),
                  amount: str = typer.Option(..., "--amount", help="What it cost, as plain money (\"0.40\"), in "
                                             "the ledger's currency. Anything but its estimate needs a person "
                                             "signed in."),
                  reason: str = typer.Option(..., "--reason", help="Why it is closed by hand (recorded)."),
                  member: str = typer.Option(..., "--member", help="Member id of who closes it."),
                  workspace: str = WorkspaceOption, settings: Path = SpendOption,
                  compute_settings: Path = ComputeOption, as_json: bool = JsonOption) -> None:
        """Close by hand an attempt nothing else ends (a submit whose outcome is unknown, a runner that died before
        naming its job or ran on another host, a charge the provider cannot tell): settle its estimate at AMOUNT,
        end it, and end the run once every attempt is settled. Refused while it may still run or bill."""
        from rplat.cli.improve import spend_approver
        from rplat.improve.jobs import JobsRefused, close_attempt
        from rplat.improve.ledger import ApprovalRefused, SpendPolicy

        p = _platform()
        try:
            res = close_attempt(p, workspace_id=_ws(workspace), run_id=run, attempt=attempt, amount=amount,
                                reason=reason, member_id=member, approver=spend_approver(p),
                                settings=compute_settings, policy=SpendPolicy.load(p.home, settings))
        except (JobsRefused, ApprovalRefused) as e:
            _refuse(str(e))
        d = res.to_dict()
        emit(d, wants_json(ctx, as_json), "\n".join([
            f"closed: run {run} attempt {attempt}"
            + (f"  actual {res.amount} ({res.actual_id})" if res.actual_id else "  (no estimate to settle)"),
            "  attempt end written" if res.attempt_end else "  attempt already had its end",
            f"  run ended {res.run_end['state']}" if res.run_end else "  run not ended (other attempts open, or it "
            "already has an end)"] + ([f"  note: {res.note}"] if res.note else [])))

    app.add_typer(grp, name="jobs")
