"""The local owner: who decides an episode's licence on a plain local home when nobody is signed in (ADR 0016).

A plain local home (the default config: sqlite meta under ``<home>``, no sync, nobody signed in) keeps its data in
``ws_000000000000000a`` and has no member records, so under ADR 0016 nobody could ever decide a licence there. Its
owner counts as its Admin: one person member, the local owner, with the Admin role in that workspace and nowhere
else. It uses A13's own records (``Workspace``, ``Member``, ``Role``); there is no second role system.

- **Who.** The member id is ``derived_id("mem", "local", <home id>)``. The home id is random, minted once and kept in
  the meta store (a ``local_home`` event at a fixed id), so it is stable across runs and index rebuilds and holds no
  user name, path or address. The member's login subject is ``local:<home id>``, which no login service issues.
- **When.** Judged against the home that holds the data (the parent of the episode's index), never the process's
  ``RPLAT_HOME`` or cwd alone: only for an episode in ``ws_000000000000000a``, only through that home's own index and
  its own sqlite meta store, with no sync and a config that describes that home, and only with no login state of any
  kind (``login_state``: ``RPLAT_TOKEN`` set at all, or a ``login.json`` in any form). Signed in, the signed-in
  member and their roles decide, as before. Anything unclear (login state that cannot be used, a config for another
  home, an index or store that is not the home's) is refused by name.
- **Who picks.** Only the system. A caller that names the local owner is refused (``rplat.data.index``).
- **How it is made.** On first use, under the index writer lock, like ``Access.ensure_home``: only records that do
  not exist yet are created, so two first uses make one member.
"""
from __future__ import annotations

import json
import os
import secrets
import stat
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


LOGIN_FILE = "login.json"  # rplat.cli.login.TOKEN_FILE
SIGNED_IN = ("RPLAT_TOKEN", LOGIN_FILE)  # login state that is a usable sign-in; anything else login_state names is unclear


def login_state(home: Path, env: Mapping[str, str] | None = None) -> str | None:
    """Every login state there is for ``home``, named, or None when there is none at all. The one reader of login
    state for the local owner (deciding and the upgrade alike).

    ``RPLAT_TOKEN`` counts when it is set at all, even blank. ``<home>/login.json`` counts in any form, checked with
    lstat: a file, a symlink (dangling, looping or not), a directory, unreadable, empty or malformed. A path that
    cannot be checked counts too. ``"RPLAT_TOKEN"`` and ``"login.json"`` (a regular file holding a token) are a
    usable sign-in; every other value names login state that is unclear, which never means signed out."""
    env = os.environ if env is None else env
    if "RPLAT_TOKEN" in env:
        return "RPLAT_TOKEN" if (env["RPLAT_TOKEN"] or "").strip() else "RPLAT_TOKEN, set but blank"
    p = Path(home) / LOGIN_FILE
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"{LOGIN_FILE}, cannot be checked ({type(e).__name__})"
    if stat.S_ISLNK(st.st_mode):
        try:
            os.stat(p)
        except OSError:
            return f"{LOGIN_FILE}, a dangling symlink"
        return f"{LOGIN_FILE}, a symlink"
    if not stat.S_ISREG(st.st_mode):
        return f"{LOGIN_FILE}, not a regular file"
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as e:
        return f"{LOGIN_FILE}, cannot be read ({type(e).__name__})"
    if not text.strip():
        return f"{LOGIN_FILE}, empty"
    try:
        doc = json.loads(text)
    except ValueError:
        return f"{LOGIN_FILE}, malformed"
    token = doc.get("token") if isinstance(doc, dict) else None
    if not isinstance(token, str) or not token.strip():
        return f"{LOGIN_FILE}, holds no token"
    return LOGIN_FILE


def plain_local_home(index_root: Path, meta: Any) -> tuple[Path, Any]:
    """``(home, meta store)`` of the home that holds the data, when it is a plain local home: ``index_root`` is
    ``<home>/index``, the config (the only source of sync and store settings) describes that same home, has no sync
    and keeps meta in ``<home>/meta.db``, and ``meta`` (None: the home's own) is that store. Raises
    ``LocalOwnerRefused`` naming what is not plain or not the home's."""
    from rplat.config import Config, ConfigError

    index_root = Path(index_root)
    if index_root.name != "index":
        raise LocalOwnerRefused(f"index {index_root} is not a home's index (<home>/index): the local owner covers only "
                                "a plain local home's own index")
    home = index_root.parent  # the home that holds the data
    try:
        cfg = Config.load(create_home=False)
    except ConfigError as e:
        raise LocalOwnerRefused(f"the local owner needs a readable config: {e}") from None
    if Path(cfg.home).resolve() != home.resolve():
        raise LocalOwnerRefused(f"the data is in home {home}, but the config is for home {cfg.home}: the local owner "
                                "is judged by the home that holds the data, and this config does not describe it")
    if cfg.sync is not None:
        raise LocalOwnerRefused(f"this home syncs to {cfg.sync.adapter}: a shared or hosted store is never the "
                                "local owner's")
    if cfg.meta is None or cfg.meta.adapter != "sqlite":
        raise LocalOwnerRefused(f"meta store {cfg.meta.adapter if cfg.meta else None!r} is not a plain local home's "
                                "(sqlite): the local owner covers only a plain local home")
    want_db = Path(cfg.resolve(cfg.meta, "meta").config.get("path", "")).expanduser()
    if want_db.resolve() != (home / "meta.db").resolve():
        raise LocalOwnerRefused(f"meta store {want_db} is not the home's own {home / 'meta.db'}")
    if meta is None:
        from rplat.platform import Platform

        meta = Platform(cfg).meta
    else:
        got = getattr(meta, "path", None)
        if not isinstance(got, str) or got == ":memory:" or Path(got).resolve() != want_db.resolve():
            raise LocalOwnerRefused("the member store given is not the local home's own sqlite store")
    return home, meta


def local_owner_home(index_root: Path, meta: Any) -> tuple[Path, Any]:
    """``(home, meta store)`` when every condition for the local owner holds for the home that holds the data,
    except the workspace (``current_decider`` checks it): a plain local home (``plain_local_home``) with no login
    state at all (``login_state``). Raises ``LocalOwnerRefused`` naming the first that does not hold."""
    home, meta = plain_local_home(index_root, meta)
    how = login_state(home)
    if how in SIGNED_IN:
        raise LocalOwnerRefused(f"signed in ({how}): the signed-in member decides, not the local owner, who decides "
                                "only when nobody is signed in; name the member (rplat data license does)")
    if how:
        raise LocalOwnerRefused(f"login state at {home} is unclear ({how}): it never means nobody is signed in, so "
                                "the local owner does not decide; fix it with rplat login, or remove it with rplat "
                                "logout")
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
    _, meta = local_owner_home(index_root, meta)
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
    (the records it wrote have ids derived from their content). Does nothing unless every local-owner condition holds
    (``local_owner_home``), checked before and again under the lock. Returns the one line it printed, None when it did nothing."""
    import sys

    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN, clean_license, license_decision_event, \
        license_row_recorded
    from rplat.schema import Episode, Event

    try:
        _, meta = local_owner_home(index.root, meta)
    except LocalOwnerRefused:
        return None
    if meta.try_get(Event, upgrade_event_id()) is not None:
        return None
    with index._locked():
        try:  # checked again under the lock: login state that appeared since stops it
            _, meta = local_owner_home(index.root, meta)
        except LocalOwnerRefused:
            return None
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
