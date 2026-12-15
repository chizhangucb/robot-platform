"""The local owner: who decides an episode's licence on a plain local home when nobody is signed in (ADR 0016).

A plain local home (the default config: sqlite meta under ``<home>``, no sync, nobody signed in) keeps its data in
``ws_000000000000000a`` and has no member records, so under ADR 0016 nobody could ever decide a licence there. Its
owner counts as its Admin: one person member, the local owner, with the Admin role in that workspace and nowhere
else. It uses A13's own records (``Workspace``, ``Member``, ``Role``); there is no second role system.

- **Who.** The member id is ``derived_id("mem", "local", <home id>)``. The home id is random, minted once and kept in
  the meta store (a ``local_home`` event at a fixed id), so it is stable across runs and index rebuilds and holds no
  user name, path or address. The member's login subject is ``local:<home id>``, which no login service issues.
- **When.** Only with nobody signed in (no ``RPLAT_TOKEN``, no ``<home>/login.json``), only for an episode in
  ``ws_000000000000000a``, only through the home's own index and its own sqlite meta store, with no sync configured.
  Signed in, the signed-in member and their roles decide, as before. Anything unclear (a ``login.json`` that cannot
  be read, an index or store that is not the home's) is refused by name.
- **How it is made.** On first use, under the index writer lock, like ``Access.ensure_home``: only records that do
  not exist yet are created, so two first uses make one member.
"""
from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any, Mapping

from rplat.station.snapshot import LOCAL_WORKSPACE_ID

LOCAL_SUBJECT_PREFIX = "local:"
HOME_EVENT = "local_home"  # meta event type: the home id of this plain local home
LOCAL_OWNER_NAME = "local owner"


class LocalOwnerRefused(PermissionError):
    """The local owner does not apply here; the message says why."""


def home_event_id() -> str:
    from rplat.schema.ids import derived_id

    return derived_id("ev", HOME_EVENT, LOCAL_WORKSPACE_ID)


def local_owner_id(home_id: str) -> str:
    from rplat.schema.ids import derived_id

    return derived_id("mem", "local", home_id)


def is_local_owner(member: Any) -> bool:
    subject = getattr(member, "login_subject", None)
    return isinstance(subject, str) and subject.startswith(LOCAL_SUBJECT_PREFIX)


def signed_in(home: Path, env: Mapping[str, str] | None = None) -> str | None:
    """How the caller is signed in, or None. ``RPLAT_TOKEN`` counts when it is not blank; ``<home>/login.json``
    counts whenever it exists, readable or not (a file that cannot be read is not proof of being signed out)."""
    env = os.environ if env is None else env
    if (env.get("RPLAT_TOKEN") or "").strip():
        return "RPLAT_TOKEN"
    if (Path(home) / "login.json").exists():
        return "login.json"
    return None


def plain_local_home(index_root: Path, meta: Any) -> tuple[Path, Any]:
    """``(home, meta store)`` when ``index_root`` is the index of a plain local home and ``meta`` (None: the home's
    own) is its store. Raises ``LocalOwnerRefused`` naming what is not plain or not the home's."""
    from rplat.config import Config, ConfigError

    try:
        cfg = Config.load(create_home=False)
    except ConfigError as e:
        raise LocalOwnerRefused(f"the local owner needs a readable config: {e}") from None
    home = Path(cfg.home)
    if cfg.sync is not None:
        raise LocalOwnerRefused(f"this home syncs to {cfg.sync.adapter}: a shared or hosted store is never the "
                                "local owner's")
    if cfg.meta is None or cfg.meta.adapter != "sqlite":
        raise LocalOwnerRefused(f"meta store {cfg.meta.adapter if cfg.meta else None!r} is not a plain local home's "
                                "(sqlite): the local owner covers only a plain local home")
    want_db = Path(cfg.resolve(cfg.meta, "meta").config.get("path", "")).expanduser()
    if want_db.resolve() != (home / "meta.db").resolve():
        raise LocalOwnerRefused(f"meta store {want_db} is not the home's own {home / 'meta.db'}")
    if Path(index_root).resolve() != (home / "index").resolve():
        raise LocalOwnerRefused(f"index {index_root} is not the local home's index ({home / 'index'})")
    if meta is None:
        from rplat.platform import Platform

        meta = Platform(cfg).meta
    else:
        got = getattr(meta, "path", None)
        if not isinstance(got, str) or got == ":memory:" or Path(got).resolve() != want_db.resolve():
            raise LocalOwnerRefused("the member store given is not the local home's own sqlite store")
    return home, meta


def ensure_local_owner(meta: Any) -> str:
    """The local owner's member id, made on first use. The caller holds the index writer lock: the home id is
    minted under it, so two first uses make one member. Only records that do not exist yet are created."""
    from rplat.schema import Event, Member, Role, Workspace

    ev = meta.try_get(Event, home_event_id())
    if ev is None:
        _put_once(meta, Event(id=home_event_id(), workspace_id=LOCAL_WORKSPACE_ID, type=HOME_EVENT,
                              data={"home_id": secrets.token_hex(10)}))
        ev = meta.get(Event, home_event_id())
    home_id = ev.data.get("home_id") if ev.type == HOME_EVENT and isinstance(ev.data, Mapping) else None
    if not isinstance(home_id, str) or not home_id:
        raise LocalOwnerRefused(f"the local home record {ev.id} holds no home id: cannot tell who the local owner is")
    mem_id = local_owner_id(home_id)
    _put_once(meta, Workspace(id=LOCAL_WORKSPACE_ID, workspace_id=LOCAL_WORKSPACE_ID, name="local workspace"))
    _put_once(meta, Member(id=mem_id, workspace_id=LOCAL_WORKSPACE_ID, kind="person", display_name=LOCAL_OWNER_NAME,
                           login_subject=f"{LOCAL_SUBJECT_PREFIX}{home_id}"))
    from rplat.schema.ids import derived_id

    _put_once(meta, Role(id=derived_id("role", mem_id, "admin"), workspace_id=LOCAL_WORKSPACE_ID, member_id=mem_id,
                         name="admin", granted_by=mem_id))
    return mem_id


def _put_once(meta: Any, record: Any) -> None:
    if meta.try_get(type(record), record.id) is None:
        meta.put(record)


def current_decider(index_root: Path, workspace_id: str, meta: Any) -> tuple[str, Any]:
    """``(member id, meta store)`` of the local owner deciding for ``workspace_id``, made on first use. Refused
    (``LocalOwnerRefused``) when anyone is signed in, for any other workspace, or when this is not a plain local
    home's own index and store. The caller holds the index writer lock."""
    if workspace_id != LOCAL_WORKSPACE_ID:
        raise LocalOwnerRefused(f"workspace {workspace_id} is not the plain local workspace {LOCAL_WORKSPACE_ID}: the "
                                "local owner decides nothing there; name the deciding member")
    home, meta = plain_local_home(index_root, meta)
    how = signed_in(home)
    if how:
        raise LocalOwnerRefused(f"signed in ({how}): the signed-in member decides, not the local owner; name the "
                                "member (rplat data license does)")
    return ensure_local_owner(meta), meta


UPGRADE_EVENT = "local_licence_upgrade"  # meta event: the one upgrade of licence rows older writers left


def upgrade_event_id() -> str:
    from rplat.schema.ids import derived_id

    return derived_id("ev", UPGRADE_EVENT, LOCAL_WORKSPACE_ID)


def upgrade_older_licence_rows(index: Any, meta: Any = None) -> str | None:
    """Once per plain local home: the ``license`` rows an older writer (before ADR 0016's decision records) left in
    ``ws_000000000000000a`` count as decided by the local owner, the only person there. Each such row that names a
    clear licence, on an episode whose own rights carry neither ``license_unknown`` nor ``license_conflict``, gets
    its ``license_decided`` record as the local owner and names the local owner as its member. Rows in any other
    workspace, rows already recorded, and unclear values are left as they are.

    Runs under the index writer lock and records that it ran (a ``local_licence_upgrade`` event at a fixed id, with
    the member each covered row named before), so it covers only rows written before it first ran: a row written
    past ``add_label`` later is still no decision. Idempotent: a run that dies part way is finished by the next
    (the records it wrote have ids derived from their content). Does nothing on a home that is not plain local, or
    while someone is signed in. Returns the one line it printed, None when it did nothing."""
    import sys

    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN, clean_license, license_decision_event, \
        license_row_recorded
    from rplat.schema import Episode, Event

    try:
        home, meta = plain_local_home(index.root, meta)
    except LocalOwnerRefused:
        return None
    if signed_in(home) or meta.try_get(Event, upgrade_event_id()) is not None:
        return None
    with index._locked():
        if meta.try_get(Event, upgrade_event_id()) is not None:
            return None
        snap = index.snapshot(("episode", "label"))
        base = {r["episode_id"]: Episode.model_validate_json(r["record_json"]) for r in snap["episode"]}
        owner: str | None = None
        covered: list[dict[str, Any]] = []
        labels = []
        for row in snap["label"]:
            ep = base.get(row["episode_id"])
            if (row["key"] == "license" and row["workspace_id"] == LOCAL_WORKSPACE_ID and ep is not None
                    and ep.workspace_id == LOCAL_WORKSPACE_ID and clean_license(row["value"]) is not None
                    and not {LICENSE_UNKNOWN, LICENSE_CONFLICT} & set(ep.rights.restrictions)
                    and not license_row_recorded(meta, LOCAL_WORKSPACE_ID, row)):
                owner = owner or ensure_local_owner(meta)
                meta.put(license_decision_event(LOCAL_WORKSPACE_ID, ep.id, row["value"], owner, row["time_ns"]))
                covered.append({"episode_id": ep.id, "time_ns": row["time_ns"], "license": row["value"],
                                "was_member_id": row["member_id"]})
                row = {**row, "member_id": owner}
            labels.append(row)
        if covered:
            index._commit({"label": labels})
        meta.put(Event(id=upgrade_event_id(), workspace_id=LOCAL_WORKSPACE_ID, type=UPGRADE_EVENT,
                       data={"rows": len(covered), "member_id": owner, "covered": covered}))
    if not covered:
        return None
    line = (f"local owner upgrade: {len(covered)} licence row(s) written before decision records were kept, in "
            f"{LOCAL_WORKSPACE_ID}, now recorded as decided by the local owner {owner}")
    print(line, file=sys.stderr)
    return line
