"""Builders for the export and retention tests: a world with labelled episodes and a revision of them."""
from __future__ import annotations

from dataset_helpers import EpSpec, World

ALL = ("lerobot", "gr00t", "rlds")


def allow(world: World, ids, formats=ALL, member: str | None = None) -> None:
    for i in ids:
        for f in formats:
            world.index.add_label(i, "allowed_export", f, member_id=member)
    world.ds.refresh()


def revision(world: World, specs, *, formats=ALL, sessions: int = 1):
    """``sessions`` sessions of ``specs``, every episode allowed to export as ``formats``, and one revision of
    them all (every episode trains). Returns (revision, captured episode ids)."""
    ids: list[str] = []
    for k in range(sessions):
        ids += world.add(list(specs), name=f"s{k}")
    allow(world, ids, formats)
    done = world.revise([{"step": "curate"}])
    return done.revision, ids


def pattern_specs(n: int = 2, **kw) -> list[EpSpec]:
    """Episodes where steps 0 to 9 are a policy's and the rest a person's, so the intervention flag has both."""
    return [EpSpec(lead=4, move=20, trail=4, control={i: "policy" for i in range(10)}, **kw) for _ in range(n)]
