"""The local owner: who decides an episode's licence on a plain local home when nobody is signed in (ADR 0016).

A plain local home (the default config: sqlite meta under ``<home>``, no sync, nobody signed in) keeps its data in
``ws_000000000000000a`` and has no member records, so under ADR 0016 nobody could ever decide a licence there. Its
owner counts as its Admin: one person member, the local owner, with the Admin role in that workspace and nowhere
else. It uses A13's own records (``Workspace``, ``Member``, ``Role``); there is no second role system.

- **Who.** The member id is ``derived_id("mem", "local", <home id>)``. The home id is random, minted once and kept in
  the meta store (a ``local_home`` event at a fixed id), so it is stable across runs and index rebuilds and holds no
  user name, path or address. The member's login subject is ``local:<home id>``, which no login service issues.
- **When.** Judged against the home that holds the data (the real parent of the episode's index, links followed:
  an index that links to another home's is refused, CHI-1009), never the process's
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

import errno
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


def is_local_subject(subject: Any) -> bool:
    """Whether ``subject`` is a local owner's login subject (``local:<home id>``, which no login service issues)."""
    return isinstance(subject, str) and subject.startswith(LOCAL_SUBJECT_PREFIX)


def is_local_owner(member: Any) -> bool:
    return is_local_subject(getattr(member, "login_subject", None))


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
        except FileNotFoundError:
            return f"{LOGIN_FILE}, a dangling symlink"
        except OSError as e:
            if e.errno == errno.ELOOP:
                return f"{LOGIN_FILE}, a symlink loop"
            return f"{LOGIN_FILE}, a symlink that cannot be followed ({type(e).__name__})"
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


def home_problem(home: Path, index_root: Path | None = None) -> str | None:
    """Why this process cannot use ``home`` as it is, named, or None: the home folder, its index folder (or
    ``index_root``) and its ``meta.db``, each where it exists, must be readable and writable. Checked before the
    stores are opened, so an unreadable home is refused by name, not met as a sqlite or OS traceback (CHI-1011).
    The stores still fail closed on their own if this changes after the check."""
    home = Path(home)
    rwx = os.R_OK | os.W_OK | os.X_OK
    for p, mode, what, kind in ((home, rwx, "folder", stat.S_ISDIR),
                                (Path(index_root) if index_root else home / "index", rwx, "index", stat.S_ISDIR),
                                (home / "meta.db", os.R_OK | os.W_OK, "meta store", stat.S_ISREG)):
        try:
            st = os.stat(p)
        except FileNotFoundError:
            continue
        except OSError as e:
            return f"its {what} {p} cannot be checked ({type(e).__name__}: {e.strerror or e})"
        if not kind(st.st_mode):  # a meta.db that is a folder, an index that is a file: not a store (CHI-1011)
            return f"its {what} {p} is not a {'folder' if kind is stat.S_ISDIR else 'file'}"
        if not os.access(p, mode):
            return f"its {what} {p} cannot be read and written by this user"
    return None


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
    try:  # the real path, links followed: an alias of another home's index is that home's data (CHI-1009)
        real, named_home = index_root.resolve(strict=True), index_root.parent.resolve(strict=True)
    except (OSError, RuntimeError) as e:
        raise LocalOwnerRefused(f"index {index_root} cannot be resolved to a real path ({type(e).__name__}): the local "
                                "owner is judged by the home that really holds the data") from None
    if real.name != "index" or real.parent != named_home:
        raise LocalOwnerRefused(f"index {index_root} is a link to {real}, not the index of the home it sits in "
                                f"({named_home}): the local owner covers only a plain local home's own index")
    home = real.parent  # the home that holds the data
    why = home_problem(home, real)
    if why:
        raise LocalOwnerRefused(f"home {home} cannot be used: {why}")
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
    if (home / "meta.db").resolve().parent != home:  # a link to another home's store is that home's (CHI-1009)
        raise LocalOwnerRefused(f"meta store {home / 'meta.db'} is a link to {(home / 'meta.db').resolve()}, outside "
                                f"the home {home}: the local owner covers only a plain local home's own store")
    try:  # a hard link is the other home's store under this home's name: the same file, so the same refusal
        links = os.stat(home / "meta.db").st_nlink
    except FileNotFoundError:
        links = 1
    except OSError as e:
        raise LocalOwnerRefused(f"meta store {home / 'meta.db'} cannot be checked ({type(e).__name__})") from None
    if links != 1:
        raise LocalOwnerRefused(f"meta store {home / 'meta.db'} has {links} hard links: it may be another home's store, "
                                "and the local owner covers only a plain local home's own store")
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
    home, meta = local_owner_home(index_root, meta)
    mem_id = ensure_local_owner(meta)
    how = login_state(home)  # again, after the store writes: a sign-in that landed meanwhile is not signed out
    if how:
        raise LocalOwnerRefused(f"login state at {home} changed while the local owner was being checked ({how}): "
                                "nothing was decided; run the command again")
    return mem_id, meta


UPGRADE_EVENT = "local_licence_upgrade"  # meta event: the one upgrade of licence rows older writers left
UPGRADE_PLAN_EVENT = "local_licence_upgrade_plan"  # meta event: what that upgrade covers, written before anything else
SKIP_REASONS = {  # why a licence row with no decision record is left as it is, in the order they are checked
    "other_workspace": "in another workspace",
    "not_captured": "not captured here (imported or derived)",
    "marked": "on an episode whose rights are unknown or in conflict",
    "unclear": "naming no clear licence",
    "no_episode": "on no episode in the index",
}


class UpgradeRefused(LocalOwnerRefused):
    """The upgrade met a record of its own with different content: it never overwrites one."""


def upgrade_event_id() -> str:
    from rplat.schema.ids import derived_id

    return derived_id("ev", UPGRADE_EVENT, LOCAL_WORKSPACE_ID)


def upgrade_plan_id() -> str:
    from rplat.schema.ids import derived_id

    return derived_id("ev", UPGRADE_PLAN_EVENT, LOCAL_WORKSPACE_ID)


def _same(a: Any, b: Any) -> bool:
    return (a.type, a.workspace_id, getattr(a, "episode_id", None), _plain(a.data)) == \
        (b.type, b.workspace_id, getattr(b, "episode_id", None), _plain(b.data))


def _plain(x: Any) -> Any:
    """Event data as plain dicts and lists (the store hands back frozen ones)."""
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _put_same(meta: Any, record: Any) -> None:
    """Put-once for the upgrade's own events: absent, written; present with the same content, done; present with
    other content, ``UpgradeRefused`` by name. A rerun never rewrites one (a put cannot change ``created_at``)."""
    got = meta.try_get(type(record), record.id)
    if got is None:
        meta.put(record)
        got = meta.get(type(record), record.id)
    if not _same(got, record):
        raise UpgradeRefused(f"{got.type} record {record.id} already holds other content than this upgrade would "
                             "write: refused, nothing is overwritten")


def _plan(snap: Mapping[str, Any], meta: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """``(covered, skipped)``: the licence rows the upgrade covers, and how many it leaves by reason. Only data
    captured here in ``ws_000000000000000a``, with its own rights unmarked and a clear licence named, is covered; an
    imported, derived or any other episode never is. Captured here is read from the raw record, never from a claim:
    the episode's session has no ``source_import`` event (every import and every rollout or watch copy has one,
    whatever provenance it names), the episode derives from nothing, and its provenance is ``station_capture``
    (CHI-1011)."""
    from rplat.data.index import IMPORT_EVENT, LICENSE_CONFLICT, LICENSE_UNKNOWN, clean_license, license_row_recorded
    from rplat.data.rights import has_restriction
    from rplat.schema import Episode, Rights

    capture = Rights().provenance  # "station_capture": the default for data captured here
    base = {r["episode_id"]: Episode.model_validate_json(r["record_json"]) for r in snap["episode"]}
    imported: set[Any] = set()  # the session of every source_import event, by its column and by its own record
    for r in snap["event"]:
        try:
            rec = json.loads(r["record_json"] or "{}")
        except (TypeError, ValueError):
            rec = {}
        if r["type"] == IMPORT_EVENT or (isinstance(rec, dict) and rec.get("type") == IMPORT_EVENT):
            imported |= {r["session_id"], rec.get("session_id") if isinstance(rec, dict) else None}
    unattributed = None in imported  # an import event naming no session: no session can be called captured here
    covered: list[dict[str, Any]] = []
    skipped = dict.fromkeys(SKIP_REASONS, 0)
    for row in snap["label"]:
        if row["key"] != "license" or license_row_recorded(meta, row["workspace_id"], row):
            continue
        ep = base.get(row["episode_id"])
        why = ("no_episode" if ep is None
               else "other_workspace" if LOCAL_WORKSPACE_ID not in {row["workspace_id"], ep.workspace_id}
               or row["workspace_id"] != ep.workspace_id
               else "not_captured" if unattributed or ep.session_id in imported or ep.derived_from is not None
               or ep.rights.provenance != capture
               else "marked" if has_restriction(ep, LICENSE_UNKNOWN) or has_restriction(ep, LICENSE_CONFLICT)
               else "unclear" if clean_license(row["value"]) is None
               else None)
        if why:
            skipped[why] += 1
            continue
        covered.append({"episode_id": ep.id, "time_ns": row["time_ns"], "license": row["value"],
                        "was_member_id": row["member_id"]})
    return covered, {k: v for k, v in skipped.items() if v}


def upgrade_older_licence_rows(index: Any, meta: Any = None) -> str | None:
    """Once per plain local home: the ``license`` rows an older writer (before ADR 0016's decision records) left on
    data captured here in ``ws_000000000000000a`` count as decided by the local owner, the only person there. Each
    such row that names a clear licence, on a captured episode (no ``source_import`` event, ``_plan``) whose own rights
    carry neither ``license_unknown`` nor ``license_conflict``, gets its ``license_decided`` record as the local owner
    and names the local owner as its member. Imported, derived or any other data, rows in any other workspace, rows
    already recorded and unclear values are left as they are, counted by reason.

    Runs under the index writer lock. Resumable at any point: it first records its plan (a
    ``local_licence_upgrade_plan`` event: the rows it covers, the member each named before, what it skipped), then
    writes each decision record put-once, commits the index, and records that it ran (a ``local_licence_upgrade``
    event with the plan's content). A run that stops anywhere is finished by the next from the plan, to the same
    state as an uninterrupted run; a record already there with other content is refused by name (``UpgradeRefused``).
    It covers only rows written before it first planned: a row written past ``add_label`` later is still no decision.
    Does nothing unless every local-owner condition holds (``local_owner_home``), checked before and again under the
    lock. Returns the one line it printed, None when it did nothing."""
    import sys

    from rplat.data.index import license_decision_event
    from rplat.schema import Event

    try:
        _, meta = local_owner_home(index.root, meta)
    except LocalOwnerRefused:
        return None
    if meta.try_get(Event, upgrade_event_id()) is not None:
        return None
    with index._locked():
        try:  # checked again under the lock: login state that appeared since stops it
            home, meta = local_owner_home(index.root, meta)
        except LocalOwnerRefused:
            return None
        if meta.try_get(Event, upgrade_event_id()) is not None:
            return None
        snap = index.snapshot(("episode", "label", "event"))
        plan = meta.try_get(Event, upgrade_plan_id())
        if plan is None:
            covered, skipped = _plan(snap, meta)
            owner = ensure_local_owner(meta) if covered else None
            if login_state(home):  # a sign-in that landed during those writes: no plan, nothing decided
                return None
            _put_same(meta, Event(id=upgrade_plan_id(), workspace_id=LOCAL_WORKSPACE_ID, type=UPGRADE_PLAN_EVENT,
                                  data={"member_id": owner, "covered": covered, "skipped": skipped}))
            plan = meta.get(Event, upgrade_plan_id())
        data = _plain(plan.data)
        covered, skipped, owner = data.get("covered"), data.get("skipped"), data.get("member_id")
        if (plan.type != UPGRADE_PLAN_EVENT or not isinstance(covered, list) or not isinstance(skipped, dict)
                or (covered and (not isinstance(owner, str) or owner != ensure_local_owner(meta)))):
            raise UpgradeRefused(f"the upgrade plan {plan.id} is not one this upgrade can finish: refused")
        for c in covered:
            _put_same(meta, license_decision_event(LOCAL_WORKSPACE_ID, c["episode_id"], c["license"], owner,
                                                   c["time_ns"]))
        planned = {(c["episode_id"], c["time_ns"], c["license"]): c["was_member_id"] for c in covered}
        labels, changed = [], False
        for row in snap["label"]:
            key = (row["episode_id"], row["time_ns"], row["value"])
            if (row["key"] == "license" and row["workspace_id"] == LOCAL_WORKSPACE_ID and key in planned
                    and row["member_id"] == planned[key]):
                row, changed = {**row, "member_id": owner}, True
            labels.append(row)
        if changed:
            index._commit({"label": labels})
        _put_same(meta, Event(id=upgrade_event_id(), workspace_id=LOCAL_WORKSPACE_ID, type=UPGRADE_EVENT,
                              data={"rows": len(covered), **data}))
    if not covered and not skipped:
        return None
    left = sum(skipped.values())
    line = (f"local owner upgrade: {len(covered)} licence row(s) written before decision records were kept, on data "
            f"captured here in {LOCAL_WORKSPACE_ID}, "
            + (f"now recorded as decided by the local owner {owner}" if covered else "none recorded as decided")
            + f"; {left} skipped"
            + (": " + ", ".join(f"{n} {SKIP_REASONS[k]}" for k, n in skipped.items()) if left else ""))
    print(line, file=sys.stderr)
    return line
