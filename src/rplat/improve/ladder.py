"""The ladder: improvement methods ordered from cheapest to most involved. A rung is one step on it.

Rungs 1 to 6 are built. Every one trains A10's numpy ``bc_mlp`` policy on this machine, through
``rplat.improve.checkpoint.train_checkpoint`` (the one training path), at no cost:

- **rung 1, ``bc``**: behaviour cloning on the revision's episodes with a small network and a short run.
- **rung 2, ``bc_large``**: the same method with more capacity and a longer run.
- **rung 3, ``dagger_weighted``** (C04): bc where a person's corrections weigh most and the policy's mistakes before a
  takeover not at all.
- **rung 4, ``recap_lite``** (C04): bc weighted by each frame's advantage over a value baseline fit to outcomes.
- **rung 5, ``residual_rl``** (C04): a residual head over the station's promoted checkpoint, advantage weighted.
- **rung 6, ``distill``** (C04): a smaller student fit to the station's promoted checkpoint.

Each rung bounds what a recipe on it may ask for (network widths, steps, time cap), so a recipe says which rung it is
on and the rung refuses one that does not fit. A rung with ``needs_base`` starts from a base checkpoint, the
station's promoted one in a round (``train_checkpoint``'s ``base_checkpoint_id``); training refuses it without one.
The rungs still ``PLANNED`` are refused by name; the stage advisor recommends ``stop`` past the top built rung.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Rung:
    number: int
    name: str
    summary: str
    trainer: str
    policy: str
    compute: str
    max_hidden: int  # widest layer a recipe on this rung may ask for
    max_steps: int
    max_seconds: float
    default_recipe: Mapping[str, Any]
    needs_base: bool = False  # starts from a base checkpoint (residual's base, distill's teacher)

    def recipe_problems(self, d: Mapping[str, Any]) -> list[str]:
        """Where a (checked) training recipe dict does not fit this rung, each named."""
        out = []
        for k, want in (("trainer", self.trainer), ("policy", self.policy), ("compute", self.compute)):
            if d.get(k) != want:
                out.append(f"rung {self.number} ({self.name}) runs {k} {want}, the recipe asks for {d.get(k)!r}")
        tr = d.get("train") or {}
        for key in ("hidden", "value_hidden"):
            hidden = tr.get(key) or []
            if any(h > self.max_hidden for h in hidden):
                out.append(f"rung {self.number} ({self.name}) allows layers up to {self.max_hidden} wide, the recipe "
                           f"asks for {key} {list(hidden)}")
        for key in ("steps", "value_steps"):
            if tr.get(key, 0) > self.max_steps:
                out.append(f"rung {self.number} ({self.name}) allows up to {self.max_steps} training steps, the "
                           f"recipe asks for {key} {tr.get(key)}")
        if d.get("max_seconds", 0) > self.max_seconds:
            out.append(f"rung {self.number} ({self.name}) allows a time cap up to {self.max_seconds:g} s, the recipe "
                       f"asks for {d.get('max_seconds')}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "name": self.name, "summary": self.summary, "trainer": self.trainer,
                "policy": self.policy, "compute": self.compute, "max_hidden": self.max_hidden,
                "max_steps": self.max_steps, "max_seconds": self.max_seconds, "needs_base": self.needs_base,
                "default_recipe": dict(self.default_recipe)}


def _recipe(key: str, rung: int, name: str, max_seconds: int, steps: int, hidden: list[int], trainer: str = "bc",
            **extra: Any) -> dict[str, Any]:
    return {"key": key, "rung": rung, "name": name, "trainer": trainer, "policy": "bc_mlp", "compute": "local",
            "max_seconds": max_seconds, "execution": {"horizon": 10, "steps_per_call": 5},
            "train": {"seed": 0, "steps": steps, "batch_size": 256, "lr": 0.001, "hidden": hidden, **extra}}


_ADVANTAGE = {"gamma": 0.99, "beta": 0.3, "max_weight": 10.0, "value_hidden": [32], "value_steps": 500}


RUNGS: tuple[Rung, ...] = (
    Rung(1, "bc", "behaviour cloning, small network, short run, on this machine", "bc", "bc_mlp", "local",
         max_hidden=128, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("bc-sim6", 1, "bc sim6 ball into tray", 120, 3000, [128, 128])),
    Rung(2, "bc_large", "behaviour cloning, larger network, longer run, on this machine", "bc", "bc_mlp", "local",
         max_hidden=512, max_steps=50000, max_seconds=1800,
         default_recipe=_recipe("bc-large-sim6", 2, "bc large sim6 ball into tray", 600, 12000, [256, 256])),
    Rung(3, "dagger_weighted", "bc on aggregated data, corrections weighted up, mistakes before a takeover dropped",
         "dagger_weighted", "bc_mlp", "local", max_hidden=128, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("dagger-weighted-sim6", 3, "dagger weighted sim6 ball into tray", 180, 3000,
                                [128, 128], "dagger_weighted", correction_weight=4.0, policy_weight=0.5,
                                pre_takeover_steps=15)),
    Rung(4, "recap_lite", "bc weighted by advantage over a value baseline fit to episode outcomes",
         "recap_lite", "bc_mlp", "local", max_hidden=128, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("recap-lite-sim6", 4, "recap lite sim6 ball into tray", 180, 3000, [128, 128],
                                "recap_lite", **_ADVANTAGE)),
    Rung(5, "residual_rl", "a residual head over the promoted checkpoint, fit offline with advantage weights",
         "residual_rl", "bc_mlp", "local", max_hidden=128, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("residual-rl-sim6", 5, "residual rl sim6 ball into tray", 180, 3000, [64, 64],
                                "residual_rl", **_ADVANTAGE), needs_base=True),
    Rung(6, "distill", "a smaller student fit to the promoted checkpoint's chunks", "distill", "bc_mlp", "local",
         max_hidden=64, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("distill-sim6", 6, "distill sim6 ball into tray", 180, 3000, [64, 64], "distill",
                                teacher_weight=1.0), needs_base=True),
)

#: rungs named in the plan that are not built yet, with the PR that adds them
PLANNED: tuple[tuple[str, str], ...] = (("lerobot policies (ACT first)", "B02"),)


class UnknownRung(ValueError):
    pass


def rung(which: Any) -> Rung:
    """A built rung by number (1, "1") or name ("bc"). Anything else is refused by name."""
    for r in RUNGS:
        if (isinstance(which, int) and not isinstance(which, bool) and which == r.number) or \
                (isinstance(which, str) and which.strip() in (r.name, str(r.number))):
            return r
    planned = [n for n, _ in PLANNED]
    if isinstance(which, str) and which.strip() in planned:
        pr = dict(PLANNED)[which.strip()]
        raise UnknownRung(f"rung {which!r} is planned ({pr}) and not built yet; built: "
                          f"{[f'{r.number} {r.name}' for r in RUNGS]}")
    raise UnknownRung(f"no rung {which!r}; built: {[f'{r.number} {r.name}' for r in RUNGS]}")


def next_rung(r: Rung) -> Rung | None:
    """The built rung above ``r``, or None at the top of what is built."""
    return next((x for x in RUNGS if x.number == r.number + 1), None)
