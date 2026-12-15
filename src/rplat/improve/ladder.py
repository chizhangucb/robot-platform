"""The ladder: improvement methods ordered from cheapest to most involved. A rung is one step on it.

Rungs 1 and 2 are built. Both train A10's numpy behaviour cloning policy on this machine, through
``rplat.improve.checkpoint.train_checkpoint`` (the one training path), at no cost:

- **rung 1, ``bc``**: behaviour cloning on the revision's episodes with a small network and a short run.
- **rung 2, ``bc_large``**: the same method with more capacity and a longer run.

Each rung bounds what a recipe on it may ask for (network width, steps, time cap), so a recipe says which rung it is
on and the rung refuses one that does not fit. The upper rungs (``PLANNED``) arrive with B02 and C04; until then a
recipe naming one is refused by name, and the stage advisor recommends ``stop`` where it would climb past rung 2.

A fine-tune rung (start from the promoted checkpoint) needs ``train_checkpoint`` to take a parent checkpoint, which
it does not today; adding a second training path for it is ruled out, so rung 2 is the larger network instead.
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

    def recipe_problems(self, d: Mapping[str, Any]) -> list[str]:
        """Where a (checked) training recipe dict does not fit this rung, each named."""
        out = []
        for k, want in (("trainer", self.trainer), ("policy", self.policy), ("compute", self.compute)):
            if d.get(k) != want:
                out.append(f"rung {self.number} ({self.name}) runs {k} {want}, the recipe asks for {d.get(k)!r}")
        tr = d.get("train") or {}
        hidden = tr.get("hidden") or []
        if any(h > self.max_hidden for h in hidden):
            out.append(f"rung {self.number} ({self.name}) allows layers up to {self.max_hidden} wide, the recipe "
                       f"asks for {list(hidden)}")
        if tr.get("steps", 0) > self.max_steps:
            out.append(f"rung {self.number} ({self.name}) allows up to {self.max_steps} training steps, the recipe "
                       f"asks for {tr.get('steps')}")
        if d.get("max_seconds", 0) > self.max_seconds:
            out.append(f"rung {self.number} ({self.name}) allows a time cap up to {self.max_seconds:g} s, the recipe "
                       f"asks for {d.get('max_seconds')}")
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"number": self.number, "name": self.name, "summary": self.summary, "trainer": self.trainer,
                "policy": self.policy, "compute": self.compute, "max_hidden": self.max_hidden,
                "max_steps": self.max_steps, "max_seconds": self.max_seconds,
                "default_recipe": dict(self.default_recipe)}


def _recipe(key: str, rung: int, name: str, max_seconds: int, steps: int, hidden: list[int]) -> dict[str, Any]:
    return {"key": key, "rung": rung, "name": name, "trainer": "bc", "policy": "bc_mlp", "compute": "local",
            "max_seconds": max_seconds, "execution": {"horizon": 10, "steps_per_call": 5},
            "train": {"seed": 0, "steps": steps, "batch_size": 256, "lr": 0.001, "hidden": hidden}}


RUNGS: tuple[Rung, ...] = (
    Rung(1, "bc", "behaviour cloning, small network, short run, on this machine", "bc", "bc_mlp", "local",
         max_hidden=128, max_steps=5000, max_seconds=300,
         default_recipe=_recipe("bc-sim6", 1, "bc sim6 ball into tray", 120, 3000, [128, 128])),
    Rung(2, "bc_large", "behaviour cloning, larger network, longer run, on this machine", "bc", "bc_mlp", "local",
         max_hidden=512, max_steps=50000, max_seconds=1800,
         default_recipe=_recipe("bc-large-sim6", 2, "bc large sim6 ball into tray", 600, 12000, [256, 256])),
)

#: rungs named in the plan that are not built yet, in ladder order, with the PR that adds them
PLANNED: tuple[tuple[str, str], ...] = (
    ("lerobot policies (ACT first)", "B02"), ("dagger_weighted", "C04"), ("recap_lite", "C04"),
    ("residual_rl", "C04"), ("distill", "C04"),
)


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
