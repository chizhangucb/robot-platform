"""Builders for the export and retention tests: a world with labelled episodes and a revision of them."""

from __future__ import annotations

from pathlib import Path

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
        meta.put(
            Member(
                id=mem,
                workspace_id=workspace_id,
                kind="person",
                display_name="admin@example.com",
                login_subject="test-admin",
            )
        )
        meta.put(
            Role(
                id=derived_id("role", mem, "admin"),
                workspace_id=workspace_id,
                member_id=mem,
                name="admin",
                granted_by=mem,
            )
        )
    return mem


def decide_license(index, meta, episode_id: str, license: str) -> None:
    """Record a licence decision the way a person does: by an Admin of the episode's workspace."""
    ws = index.episode(episode_id).workspace_id
    index.add_label(episode_id, "license", license, member_id=admin_of(meta, ws), meta=meta)


def grant_export(index, meta, episode_id: str, fmt: str) -> None:
    """Allow ``fmt`` the way a person does: by an Admin of the episode's workspace, through every check of
    ``Index.decide_export`` (the licence must be decided first)."""
    ws = index.episode(episode_id).workspace_id
    index.decide_export([episode_id], fmt, allow=True, member_id=admin_of(meta, ws), meta=meta)


def admin_grant(index, episode_id: str, fmt: str, tmp_path, license: str | None = None):
    """``add_label(..., "allowed_export", ...)`` by an Admin of the episode's workspace, in the member store of the
    home that holds the index (``<home>/meta.db``, made when missing: a decision is recorded in the index's own home
    store, R2 round 1), after deciding ``license`` there, when given: so that what the grant is refused for, if
    anything, is the episode's rights and not who decides. Returns the store. ``tmp_path`` is unused, kept for the
    callers."""
    from rplat.platform import Platform

    meta = Platform.ephemeral(Path(index.root).resolve().parent).meta
    ws = index.episode(episode_id).workspace_id
    if license:
        index.add_label(episode_id, "license", license, member_id=admin_of(meta, ws), meta=meta)
    index.add_label(episode_id, "allowed_export", fmt, member_id=admin_of(meta, ws), meta=meta)
    return meta


def side_door_grant(index, episode_id: str, fmt: str, member_id: str | None = None, time_ns: int | None = None) -> None:
    """An ``allowed_export`` row written straight into the index's label table, past every check: what main's
    ``add_label`` wrote before R2 (no member, no role, no rights check), an older writer or a hand edit. A test of how
    readers treat such a row uses this; nothing in rplat writes one now."""
    import time

    with index._locked():
        snap = index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == episode_id)
        index._commit(
            {
                "label": [
                    *snap["label"],
                    {
                        "workspace_id": row["workspace_id"],
                        "session_id": row["session_id"],
                        "episode_id": episode_id,
                        "key": "allowed_export",
                        "value": fmt,
                        "member_id": member_id,
                        "time_ns": time.time_ns() if time_ns is None else time_ns,
                    },
                ]
            }
        )


def side_door_license(
    index, episode_id: str, value: str, member_id: str | None = None, time_ns: int | None = None
) -> None:
    """A ``license`` row written straight into the index's label table, past ``add_label`` and its checks: what an
    older writer, a hand edit or a bug could leave. Readers must not trust it more than its marks allow."""
    import time

    with index._locked():
        snap = index.snapshot(("episode", "label"))
        row = next(r for r in snap["episode"] if r["episode_id"] == episode_id)
        index._commit(
            {
                "label": [
                    *snap["label"],
                    {
                        "workspace_id": row["workspace_id"],
                        "session_id": row["session_id"],
                        "episode_id": episode_id,
                        "key": "license",
                        "value": value,
                        "member_id": member_id,
                        "time_ns": time.time_ns() if time_ns is None else time_ns,
                    },
                ]
            }
        )


def allow(world: World, ids, formats=ALL, license: str | None = "internal") -> None:
    """Decide ``license`` and grant ``formats`` for each episode as an Admin does. With no licence the grant is
    refused by the checked path, so it is written past the checks (``side_door_grant``), as main's ``add_label``
    did before R2: what such a row reads as is what the test is about."""
    for i in ids:
        if license:
            decide_license(world.index, world.platform.meta, i, license)
        for f in formats:
            if license:
                grant_export(world.index, world.platform.meta, i, f)
            else:
                side_door_grant(world.index, i, f)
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
    return [
        EpSpec(
            lead=4,
            move=20,
            trail=4,
            control={i: "policy" for i in range(10)},
            phases={i: "correcting" for i in range(10, 28)},
            **kw,
        )
        for _ in range(n)
    ]
