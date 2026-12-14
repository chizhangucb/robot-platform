"""Builders for the export and retention tests: a world with labelled episodes and a revision of them."""
from __future__ import annotations

from dataset_helpers import EpSpec, World

ALL = ("lerobot", "gr00t", "rlds")


def admin_of(meta, workspace_id: str) -> str:
    """A real Admin of ``workspace_id`` in ``meta``: the workspace, a live person member and its admin role, the
    records A13 makes for a home (``Access.ensure_home``). Made once per workspace; returns the member id. A licence
    decision is recorded through it and checked by the index against these records (ADR 0016)."""
    from rplat.schema import Member, Role, Workspace
    from rplat.schema.ids import derived_id

    mem = derived_id("mem", workspace_id, "test-admin")
    if meta.try_get(Member, mem) is None:
        if meta.try_get(Workspace, workspace_id) is None:
            meta.put(Workspace(id=workspace_id, workspace_id=workspace_id, name="test workspace"))
        meta.put(Member(id=mem, workspace_id=workspace_id, kind="person", display_name="admin@example.com",
                        login_subject="test-admin"))
        meta.put(Role(id=derived_id("role", mem, "admin"), workspace_id=workspace_id, member_id=mem, name="admin",
                      granted_by=mem))
    return mem


def decide_license(index, meta, episode_id: str, license: str) -> None:
    """Record a licence decision the way a person does: by an Admin of the episode's workspace."""
    ws = index.episode(episode_id).workspace_id
    index.add_label(episode_id, "license", license, member_id=admin_of(meta, ws), meta=meta)


def side_door_license(index, episode_id: str, value: str, member_id: str | None = None,
                      time_ns: int | None = None) -> None:
    """A ``license`` row written straight into the index's label table, past ``add_label`` and its checks: what an
    older writer, a hand edit or a bug could leave. Readers must not trust it more than its marks allow."""
    import time

    with index._locked():
        snap = index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == episode_id)
        index._commit({"label": [*snap["label"], {"workspace_id": row["workspace_id"], "session_id": row["session_id"],
                                                   "episode_id": episode_id, "key": "license", "value": value,
                                                   "member_id": member_id,
                                                   "time_ns": time.time_ns() if time_ns is None else time_ns}]})


def allow(world: World, ids, formats=ALL, member: str | None = None, license: str | None = "internal") -> None:
    for i in ids:
        if license:
            decide_license(world.index, world.platform.meta, i, license)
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
    """Episodes where steps 0 to 9 are the policy's and from step 10 a person has taken over (phase correcting), so
    the intervention flag has both. Commanded is applied plus 0.01, so the two actions always differ."""
    return [EpSpec(lead=4, move=20, trail=4, control={i: "policy" for i in range(10)},
                   phases={i: "correcting" for i in range(10, 28)}, **kw) for _ in range(n)]
