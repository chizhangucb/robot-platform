"""`rplat eval`: compare two contenders under a frozen trial plan."""
from __future__ import annotations

import typer

from rplat.cli import JsonOption, emit, wants_json


def _platform():
    from rplat.platform import Platform

    return Platform()


def register(app: typer.Typer) -> None:
    grp = typer.Typer(help="Trial plans and comparisons.", no_args_is_help=True)

    @grp.command("compare")
    def compare_cmd(ctx: typer.Context, baseline: str = typer.Argument(..., help="Baseline checkpoint or planner config id."),
                    candidate: str = typer.Argument(..., help="Candidate checkpoint or planner config id."),
                    plan: str = typer.Option(..., "--plan", help="Trial plan id."), as_json: bool = JsonOption,
                    save: bool = typer.Option(False, "--save", help="Write the comparison record to the store.")) -> None:
        """The candidate minus the baseline under a plan, with its interval and decision."""
        from rplat.eval.compare import ResultError, compare
        from rplat.schema import Trial, TrialPlan

        meta = _platform().meta
        try:
            tp = meta.get(TrialPlan, plan)
        except KeyError:
            raise typer.BadParameter(f"no trial plan {plan}", param_hint="--plan") from None
        trials = meta.find(Trial, plan_id=plan)
        try:
            r = compare(tp, trials, baseline, candidate)
        except ResultError as e:
            typer.echo(f"refused: results break the plan: {e}", err=True)
            raise typer.Exit(1) from None
        except ValueError as e:
            typer.echo(f"refused: {e}", err=True)
            raise typer.Exit(2) from None
        c = r.comparison
        if save:
            meta.put(c)
        lo, hi = c.ci_diff
        lines = [
            f"{baseline} -> {candidate}  plan {plan}",
            f"pairs {r.pairs.n} of {r.pairs_planned} ({r.pairs_pending} pending), baseline {c.p_baseline:.3f}, "
            f"candidate {c.p_candidate:.3f}",
            f"difference {r.pairs.diff:+.3f}, {c.ci_level:.0%} interval [{lo:+.3f}, {hi:+.3f}], p {c.p_value:.4f}",
            f"decision: {c.decision}" + ("  (exploratory: " + "; ".join(r.exploratory_reasons) + ")" if c.exploratory else ""),
        ]
        for name, v in r.by_coverage.items():
            lines.append(f"  {name} coverage: {v['pairs']} pairs, difference {v['diff']:+.3f}")
        data = {"comparison": c.model_dump(mode="json"), "pairs": {"n11": r.pairs.n11, "n10": r.pairs.n10,
                "n01": r.pairs.n01, "n00": r.pairs.n00}, "pairs_planned": r.pairs_planned,
                "pairs_pending": r.pairs_pending, "difference": r.pairs.diff,
                "exploratory_reasons": list(r.exploratory_reasons), "by_coverage": r.by_coverage, "saved": save}
        emit(data, wants_json(ctx, as_json), "\n".join(lines))

    app.add_typer(grp, name="eval")
