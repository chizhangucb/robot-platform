"""Sites: the physical places that hold stations, and stations grouped by them.

A site is found by name in its workspace, or made with an id derived from the workspace and name, so two creates
naming the same site share one record. Two sites with one name in a workspace is ambiguous and refused.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from rplat.schema import Site, Station, derived_id

__all__ = ["default_names", "assign", "site_ids", "ensure_sites", "by_site"]


def default_names(count: int) -> list[str]:
    """``site-1`` to ``site-<count>``."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"the number of sites is a whole number >= 1, got {count!r}")
    return [f"site-{i}" for i in range(1, count + 1)]


def assign(n: int, sites: int) -> list[int]:
    """Which site (0-based) each of ``n`` stations goes to: contiguous blocks, sizes differing by at most one, the
    larger blocks first. Ten over two: five and five; ten over three: four, three, three."""
    if not 1 <= sites <= n:
        raise ValueError(f"{sites} sites for {n} stations: need 1 <= sites <= stations")
    base, extra = divmod(n, sites)
    out: list[int] = []
    for s in range(sites):
        out += [s] * (base + (1 if s < extra else 0))
    return out


def site_ids(meta: Any, workspace_id: str, names: Sequence[str]) -> list[str]:
    """The id each named site has, or will have once made, without writing anything. Two sites with one name in
    the workspace is ambiguous and refused."""
    from rplat.fleet.template import FleetRefused

    out, bad = [], []
    for name in names:
        found = [s for s in meta.find(Site, name=name) if s.workspace_id == workspace_id]
        if len(found) > 1:
            bad.append(f"{len(found)} sites are named {name!r} in workspace {workspace_id}")
        sid = found[0].id if found else derived_id("site", workspace_id, name)
        held = meta.try_get(Site, sid)
        if not found and held is not None:
            bad.append(f"site {sid} that {name!r} would be is stored under the name {held.name!r}")
        out.append(sid)
    if bad:
        raise FleetRefused(bad)
    return out


def ensure_sites(meta: Any, workspace_id: str, names: Sequence[str]) -> list[Site]:
    """The sites called ``names`` in this workspace, in that order, each made if missing. Call it under the index
    lock where two creates can come at once."""
    from rplat.fleet.template import _insert

    return [meta.try_get(Site, sid) or _insert(meta, Site(id=sid, workspace_id=workspace_id, name=name))
            for sid, name in zip(site_ids(meta, workspace_id, names), names)]


def by_site(stations: Iterable[Station], sites: Iterable[Site]) -> dict[str | None, list[Station]]:
    """Stations grouped by site id, in name order; ``None`` holds stations with no site."""
    known = {s.id for s in sites}
    out: dict[str | None, list[Station]] = {}
    for st in sorted(stations, key=lambda s: s.name):
        out.setdefault(st.site_id if st.site_id in known else None, []).append(st)
    return out
