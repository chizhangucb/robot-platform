"""`rplat train` and `rplat checkpoint`: train a policy on a dataset revision, measure it on this host.

  rplat train --revision ds_... --recipe bc.yaml --member mem_...    # prints the checkpoint id
  rplat checkpoint latency ck_...                                    # before it may run on this host
  rplat checkpoint show ck_...
  rplat checkpoint gc [--apply]                                      # unreferenced artifacts: list, then delete

Training runs as a local job with a time cap (the recipe's ``max_seconds``). Exit 0 and the checkpoint id; exit 1
when the job ran and failed (its exit status is named and recorded on the training job, nothing is stored); exit 2
when training was refused before it started (revision, stats, rights, recipe). ``checkpoint gc`` exits 2 when it
refused to run (nothing deleted), 1 when a delete failed, else 0.
"""
from __future__ import annotations

from pathlib import Path

import typer

from rplat.cli import JsonOption, emit, wants_json


def _platform():
    from rplat.platform import Platform

    return Platform()


def _load() -> str:
    import os

    try:
        a, b, c = os.getloadavg()
        return f"load average {a:.2f} {b:.2f} {c:.2f}"
    except OSError:
        return "load average unknown"


def register(app: typer.Typer) -> None:
    @app.command("train")
    def train(ctx: typer.Context,
              revision: str = typer.Option(..., "--revision", help="Dataset revision id (ds_...) to train on."),
              recipe: Path = typer.Option(..., "--recipe", help="Training recipe (YAML), such as bc.yaml."),
              member: str = typer.Option(..., "--member", help="Member id of who asks for the training."),
              index: Path = typer.Option(None, "--index", help="Index directory (default: <home>/index)."),
              raw_dir: Path = typer.Option(None, "--raw-dir", help="Where the raw files are (default: <home>)."),
              as_json: bool = JsonOption) -> None:
        """Train RECIPE on a dataset revision as a local job; print the checkpoint id."""
        import os

        from rplat.data.index import Index
        from rplat.improve.checkpoint import (TrainingFailed, TrainingRefused, TrainRecipe, argument_problems,
                                              train_checkpoint)

        try:
            rc = TrainRecipe.load(recipe)
        except ValueError as e:
            typer.echo(f"recipe {recipe}: {e}", err=True)
            raise typer.Exit(2) from None
        # every argument before anything is read, exported or started
        bad = argument_problems(revision_id=revision, recipe=rc, member_id=member, raw_dir=raw_dir)
        if index is not None and not index.is_dir():
            bad.append(f"index {index} is not a directory")
        if bad:
            typer.echo(f"refused: {'; '.join(bad)}", err=True)
            raise typer.Exit(2)
        platform = _platform()
        load_before = os.getloadavg()
        try:
            out = train_checkpoint(platform, revision_id=revision, recipe=rc, member_id=member,
                                   index=Index(index) if index else None, raw_dir=raw_dir)
        except TrainingRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        except TrainingFailed as e:
            typer.echo(f"training failed (job {e.job_id}): {e}", err=True)
            raise typer.Exit(1) from None
        load_after = os.getloadavg()
        data = out.to_dict() | {"load_before": list(load_before), "load_after": list(load_after)}
        text = "\n".join([
            out.checkpoint.id,
            f"  trained {out.episodes} episodes, {out.frames} frames in {out.seconds:.1f} s "
            f"(load average {load_before[0]:.2f} before, {load_after[0]:.2f} after)",
            f"  loss {out.metrics.get('loss', float('nan')):.6f}  artifact {out.artifact_sha256[:16]}  "
            f"job {out.job.id}" + ("  (same as an earlier training: reused)" if out.reused else ""),
            "  next: rplat checkpoint latency " + out.checkpoint.id])
        emit(data, wants_json(ctx, as_json), text)

    grp = typer.Typer(help="Trained checkpoints: latency on this host, details, cleanup.", no_args_is_help=True)

    @grp.command("latency")
    def latency(ctx: typer.Context, checkpoint: str = typer.Argument(..., help="Checkpoint id (ck_...)."),
                calls: int = typer.Option(1000, "--calls", min=200, help="Timed inference calls."),
                as_json: bool = JsonOption) -> None:
        """Measure inference latency on this host and record it on the checkpoint. A checkpoint does not run on a
        host until it has a result there within half its control period. Exit 1 when it is over that budget."""
        from rplat.improve import latency as lat
        from rplat.improve.checkpoint import CheckpointRefused, open_checkpoint

        platform = _platform()
        try:
            op = open_checkpoint(platform.meta, platform.blob, checkpoint)
        except CheckpointRefused as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        ck = op.checkpoint
        res = lat.benchmark(op.policy, artifact_sha256=ck.execution.extra["artifact_sha256"], calls=calls)
        ck = lat.record(platform.meta, ck.id, res)
        rate = float(ck.execution.extra["rate_hz"])
        why = lat.latency_problem(ck, rate_hz=rate, host=res.host)
        budget = lat.BUDGET_FRACTION * 1000.0 / rate
        data = res.to_dict() | {"checkpoint_id": ck.id, "rate_hz": rate, "budget_ms": budget, "ok": why is None,
                                "problem": why}
        text = (f"{ck.id} on host {res.host}: inference p50 {res.p50_ms:.3f} ms, p99 {res.p99_ms:.3f} ms, max "
                f"{res.max_ms:.3f} ms over {res.calls} calls ({_load()}); budget {budget:.3f} ms at {rate:g} Hz: "
                + ("ok" if why is None else f"OVER: {why}"))
        emit(data, wants_json(ctx, as_json), text)
        if why is not None:
            raise typer.Exit(1)

    @grp.command("show")
    def show(ctx: typer.Context, checkpoint: str = typer.Argument(..., help="Checkpoint id (ck_...)."),
             as_json: bool = JsonOption) -> None:
        """The checkpoint record: lineage, execution settings, metrics."""
        from rplat.schema import Checkpoint

        try:
            ck = _platform().meta.get(Checkpoint, checkpoint)
        except KeyError:
            typer.echo(f"no checkpoint {checkpoint}", err=True)
            raise typer.Exit(2) from None
        d = ck.model_dump(mode="json")
        ex = d["execution"]
        lines = [f"{ck.id}  {ck.policy_adapter}  task {ck.task_id}",
                 f"  revision {ck.dataset_revision_id}  job {ck.training_job_id}  norm stats {ex['norm_stats_id']}",
                 f"  artifact {ck.artifact_key}",
                 f"  horizon {ex['horizon']}  steps per call {ex['steps_per_call']}  dt {ex['dt']:.6g} s"]
        lines += [f"  {k} {v:g}" for k, v in sorted(ck.metrics.items())]
        emit(d, wants_json(ctx, as_json), "\n".join(lines))

    @grp.command("gc")
    def gc(ctx: typer.Context,
           apply: bool = typer.Option(False, "--apply", help="Delete the unreferenced artifacts (default: list only)."),
           min_age_s: float = typer.Option(None, "--min-age-s", help="Keep artifacts younger than this "
                                           "(default: 3600)."),
           as_json: bool = JsonOption) -> None:
        """Checkpoint artifacts nothing references (a training that failed after its commit leaves one): listed, and
        deleted with --apply. A key any record names, a station has not synced, or that is too young stays. Refused
        when another home shares the blob directory, or who uses it is not known."""
        from rplat.improve.checkpoint import GC_MIN_AGE_S, collect_artifacts

        rep = collect_artifacts(_platform(), apply=apply, min_age_s=GC_MIN_AGE_S if min_age_s is None else min_age_s)
        if rep.refused:
            typer.echo(f"refused: {rep.refused}", err=True)
            raise typer.Exit(2)
        lines = [f"{'deleted' if apply else 'would delete'} {len(rep.deleted if apply else rep.deletable)} "
                 f"unreferenced artifact(s), kept {len(rep.kept)}"]
        lines += [f"  {'deleted' if apply else 'unreferenced'} {k}" for k in (rep.deleted if apply else rep.deletable)]
        lines += [f"  kept {k}: {why}" for k, why in sorted(rep.kept.items())]
        lines += [f"  {'deleted' if apply else 'stale'} partial write {k}"
                  for k in (rep.temp_deleted if apply else rep.stale_temp)]
        lines += [f"  FAILED {k}: {why}" for k, why in sorted(rep.failed.items())]
        if not apply and (rep.deletable or rep.stale_temp):
            lines.append("dry run: nothing deleted; run again with --apply to delete")
        emit(rep.to_dict(), wants_json(ctx, as_json), "\n".join(lines))
        if rep.failed:
            raise typer.Exit(1)

    app.add_typer(grp, name="checkpoint")
