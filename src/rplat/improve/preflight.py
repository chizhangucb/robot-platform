"""Preflight: what is checked before any job is admitted to the ledger or started.

Every check runs and is reported, passed or not, each with its reason (``Preflight.checks``):

- **recipe**: the recipe passes A10's recipe check and fits its rung (``rplat.improve.recipe``).
- **revision**: the dataset revision exists in the workspace and has training episodes (its train splits, or every episode when it has no splits, as A10 trains).
- **stats**: its newest norm stats are fresh for it (A03 ``verify_stats``).
- **audit**: the model-free loader audit passes (A03 ``audit_view``).
- **model**: the policy and trainer smoke-load: the policy adapter is created and reports itself unloaded (no silent
  fallback to random weights: a trained checkpoint never comes from an adapter that loaded nothing), the trainer
  accepts the recipe.
- **base**: a rung that starts from a base checkpoint (``needs_base``, C04: residual, distill) is given one, and it
  opens as a base for this revision (``rplat.improve.checkpoint.base_checkpoint``: verified, same workspace and
  task, every parent stored); any other rung is given none. Refused by name otherwise. ``train_checkpoint`` checks
  it again, with the rights and use of every episode it rests on, when the job runs.
- **access**: gated repositories and tokens. The built rungs use no remote model or dataset, so there is nothing to
  check; a recipe that names one is refused until its adapter (B02) checks it.
- **compute**: the compute adapter exists and runs on this machine.
- **estimate**: the cost, labelled with how it was made. Local compute is free (``0.00``, "no charge"); any other
  compute has no estimator yet (B14) and is refused, never guessed.

``train_checkpoint`` makes its own checks again when the job runs; preflight is there so a job that would fail at once
never reaches the ledger, and so the person asked for a yes sees the cost first.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rplat.improve.ledger import CURRENCY, Estimate

LOCAL_BASIS = "local compute on this machine: no charge"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class Preflight:
    checks: list[Check] = field(default_factory=list)
    estimate: Estimate | None = None

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks) and self.estimate is not None

    @property
    def problems(self) -> list[str]:
        out = [f"{c.name}: {c.detail}" for c in self.checks if not c.ok]
        if self.estimate is None and not out:
            out.append("estimate: no cost estimate was made")
        return out

    def add(self, name: str, ok: bool, detail: str) -> bool:
        self.checks.append(Check(name, ok, detail))
        return ok

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": [{"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks],
                "estimate": self.estimate.to_dict() if self.estimate else None, "problems": self.problems}

    def text(self) -> str:
        lines = [f"  {'ok  ' if c.ok else 'FAIL'} {c.name}: {c.detail}" for c in self.checks]
        if self.estimate is not None:
            e = self.estimate
            lines.append(f"  estimate {e.amount} {e.currency} ({e.provider}, {e.resource}; {e.basis})")
        return "\n".join(lines)


def estimate_for(recipe: Any, *, currency: str = CURRENCY) -> Estimate:
    """The cost of running ``recipe``. Local compute is free; any other compute is refused (B14 estimates it)."""
    if recipe.train.compute != "local":
        raise ValueError(f"compute {recipe.train.compute!r} has no cost estimator yet (B14): refused, never guessed")
    return Estimate(amount="0", currency=currency, provider="local",
                    resource=f"local job, rung {recipe.rung.number} {recipe.rung.name}, cap "
                             f"{recipe.train.max_seconds:g} s", basis=LOCAL_BASIS)


def _base_check(pf: Preflight, platform: Any, recipe: Any, rev: Any, base_checkpoint_id: Any) -> None:
    """The **base** check: a rung with ``needs_base`` is given a base that opens as one for ``rev``; any other rung
    is given none."""
    from rplat.improve.checkpoint import TrainingRefused, base_checkpoint
    from rplat.schema import is_id

    rung = f"rung {recipe.rung.number} ({recipe.rung.name}, trainer {recipe.train.trainer})"
    if not recipe.rung.needs_base:
        if base_checkpoint_id is not None:
            pf.add("base", False, f"{rung} trains from scratch: base checkpoint {base_checkpoint_id} would be ignored, "
                                  "so it is refused")
        else:
            pf.add("base", True, f"{rung} trains from scratch: no base checkpoint")
        return
    if base_checkpoint_id is None:
        pf.add("base", False, f"{rung} starts from a base checkpoint and none was given (a round passes the "
                              "station's promoted checkpoint)")
        return
    if not is_id(base_checkpoint_id, "ck"):
        pf.add("base", False, f"base checkpoint {base_checkpoint_id!r} is not a checkpoint id (ck_...)")
        return
    if rev is None:
        pf.add("base", False, f"base checkpoint {base_checkpoint_id} cannot be checked without a usable revision")
        return
    try:
        b = base_checkpoint(platform, base_checkpoint_id, rev)
    except TrainingRefused as e:
        pf.add("base", False, "; ".join(e.reasons))
        return
    except Exception as e:  # noqa: BLE001 - a check that cannot run is a failed check, named
        pf.add("base", False, f"base checkpoint {base_checkpoint_id} could not be checked: {type(e).__name__}: {e}")
        return
    pf.add("base", True, f"{rung} starts from {b.checkpoint.id} (artifact {b.sha[:12]}, {len(b.episodes)} episodes "
                         "under it), checked again with their rights and use when the job runs")


def preflight(platform: Any, recipe: Any, revision_id: Any, *, workspace_id: str | None = None, index: Any = None,
              currency: str = CURRENCY, base_checkpoint_id: str | None = None) -> Preflight:
    """Run every check for ``recipe`` (a ``RecipeConfig``) on revision ``revision_id``, starting from
    ``base_checkpoint_id`` for a rung that needs a base. Never raises for a failed check: the report names it."""
    from rplat import slots
    from rplat.data.index import Index
    from rplat.data.loader import audit_view
    from rplat.data.revision import Datasets, train_episode_ids
    from rplat.data.stats import StaleStats, stats_for, verify_stats
    from rplat.improve.recipe import RecipeConfig, RecipeRefused
    from rplat.schema import DatasetRevision, is_id

    pf = Preflight()
    if not isinstance(recipe, RecipeConfig):
        pf.add("recipe", False, f"{type(recipe).__name__} is not a recipe config (load it with RecipeConfig.load)")
        return pf
    try:
        RecipeConfig.from_dict(recipe.to_dict())
        pf.add("recipe", True, f"{recipe.key} on rung {recipe.rung.number} ({recipe.rung.name}), "
                               f"digest {recipe.train.digest()[:12]}")
    except RecipeRefused as e:
        pf.add("recipe", False, str(e))

    rev = None
    if not is_id(revision_id, "ds"):
        pf.add("revision", False, f"{revision_id!r} is not a dataset revision id (ds_...)")
    else:
        rev = platform.meta.try_get(DatasetRevision, revision_id)
        if rev is None or (workspace_id is not None and rev.workspace_id != workspace_id):
            pf.add("revision", False, f"no dataset revision {revision_id} in this workspace")
            rev = None
        elif not train_episode_ids(rev):
            pf.add("revision", False, f"revision {rev.id} has no training episodes")
            rev = None
        else:
            pf.add("revision", True, f"{rev.id}: {len(train_episode_ids(rev))} training episodes, digest "
                                     f"{rev.digest[:12]}")
    if rev is not None:
        try:
            ds = Datasets.from_platform(platform, index=index or Index(platform.home / "index"))
            ns = stats_for(ds, rev)
            if ns is None:
                pf.add("stats", False, f"revision {rev.id} has no norm stats: build it with a stats step")
            else:
                try:
                    verify_stats(ds, ns, rev)
                    pf.add("stats", True, f"norm stats {ns.id} are fresh for {rev.id}")
                except StaleStats as e:
                    pf.add("stats", False, f"norm stats {ns.id} are not fresh: {e}")
                rep = audit_view(ds, rev, stats=ns)
                if rep.ok:
                    pf.add("audit", True, "the loader audit passed")
                else:
                    pf.add("audit", False, "; ".join(f"{f.check}: {f.message}" for f in rep.findings[:5]))
        except Exception as e:  # noqa: BLE001 - a check that cannot run is a failed check, named
            pf.add("stats", False, f"could not be checked: {type(e).__name__}: {e}")

    # model: smoke-load the policy adapter and the trainer's recipe check, and refuse a silent fallback
    try:
        from rplat.improve.checkpoint import trainer_module

        check_recipe = trainer_module(recipe.train.trainer).check_recipe
        pol = slots.create("policy", recipe.train.policy)
        if not hasattr(pol, "artifact_sha256"):
            pf.add("model", False, f"policy {recipe.train.policy} cannot say whether it holds an artifact, so a "
                                   "silent fallback init could not be told from trained weights")
        elif pol.artifact_sha256 is not None:
            pf.add("model", False, f"policy {recipe.train.policy} reports an artifact before any was loaded")
        else:
            check_recipe(recipe.train.trainer_recipe())
            pf.add("model", True, f"policy {recipe.train.policy} created and reports no artifact (its untrained "
                                  "default can never pass a start check); trainer "
                                  f"{recipe.train.trainer} accepts the recipe; "
                                  + ("starts from a base checkpoint" if recipe.rung.needs_base
                                     else "trains from scratch (no base checkpoint)"))
    except Exception as e:  # noqa: BLE001
        pf.add("model", False, f"smoke load failed: {type(e).__name__}: {e}")
    _base_check(pf, platform, recipe, rev, base_checkpoint_id)
    pf.add("access", True, f"policy {recipe.train.policy} and trainer {recipe.train.trainer} use no remote model, "
                           "dataset or token: nothing gated to check")
    try:
        slots.adapters("compute")[recipe.train.compute]
        pf.add("compute", True, f"compute {recipe.train.compute} runs on this machine")
    except KeyError:
        pf.add("compute", False, f"no compute adapter {recipe.train.compute!r}")
    try:
        pf.estimate = estimate_for(recipe, currency=currency)
        pf.add("estimate", True, f"{pf.estimate.amount} {pf.estimate.currency}: {pf.estimate.basis}")
    except ValueError as e:
        pf.add("estimate", False, str(e))
    return pf
