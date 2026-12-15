"""Whether an episode's licence is decided: the one check every use of data runs, export and training alike.

ADR 0016: an episode whose licence is unknown or in conflict, or whose licence came from a ``license`` row with no
``license_decided`` record behind it, is used for nothing until a workspace Admin decides it. Export (C05) and
training (A03's ``TrainingView``, stats, the audit) both call ``version_problem`` on every stored copy of the
episode and of each source it derives from, so the rule lives here once.

- **Marks.** ``license_unknown`` or ``license_conflict`` in a copy's restrictions refuses, whatever licence sits
  beside them.
- **The index copy.** When a ``license`` row set its licence, that row must be a decision ``Index.add_label``
  recorded in the meta store.
- **Any other copy** (the meta store's, which a revision mirrors) is a copy and is never trusted for itself. A
  licence it names needs a ``license_decided`` record naming it for the captured episode it traces to (with the
  episode in the index, any such record, since the index copy is held to the latest decision; with no licence row,
  the claim the index read from raw also does). With no index, the latest record must name it. No index and no
  record, or two records tied at the latest time that disagree: refused by name.

Whether a licence is clear (``clean_license``, ``UNCLEAR_LICENSES``) and how a restriction label is read
(``restriction_key``, ``normal_restriction``) are defined here once too, for every reader (CHI-1030, ADR 0016).

A copy with no licence at all passes here (data captured here trains with none, as before B12); export refuses a
missing licence separately, with ``export_rights_problem``, which ``rplat data allow-export`` runs too before it
records a grant, so the grant and the export can never disagree on rights (CHI-1017).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from rplat.schema import Episode


#: Rights values that mean nobody decided (provenance, owner, consent, licence): not exportable.
UNKNOWN = frozenset({"unknown", "unspecified", "undecided"})

#: Licence values that name no licence: the one definition (CHI-1030). Every reader that asks whether a licence is
#: clear (the export and the grant, ``rplat data license``, ``add_label``, the index reading an import claim, the
#: LeRobot import, the local owner upgrade) asks ``clean_license``, which compares ``licence_key``.
UNCLEAR_LICENSES = UNKNOWN | frozenset({"", "other", "none", "unlicensed", "n/a", "na", "null"})


def _plain(value: str) -> str:
    """``value`` with Unicode width folded (NFKC: a full width letter is the letter) and invisible format
    characters (zero width space, byte order mark) dropped, so text that looks the same compares the same."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", value) if unicodedata.category(ch) != "Cf")


def _fold(value: str) -> str:
    return "".join(_plain(value).split()).casefold()


def licence_key(value: str) -> str:
    """What a licence value is compared by when asking whether it is clear: case, width, invisible characters and
    every space do not count (``" N / A "`` is ``n/a``)."""
    return _fold(value)


def clean_license(value: object) -> str | None:
    """The licence as stated (surrounding spaces dropped), or None when it is missing or names no licence: any
    spelling of a word in ``UNCLEAR_LICENSES`` (``other``, ``N/A``, `` None ``)."""
    if isinstance(value, str) and licence_key(value) not in UNCLEAR_LICENSES:
        return value.strip()
    return None


def restriction_key(value: str) -> str:
    """What a restriction label is matched by: case, width, invisible characters and every space do not count, so
    ``NO_EXPORT``, `` no_export`` and ``no_export : LeRobot`` are ``no_export`` and ``no_export:lerobot``."""
    return _fold(value)


def normal_restriction(value: str) -> str:
    """The form rplat writes a restriction in: lower case, width folded, invisible characters dropped, spaces
    around it and around ``:`` dropped, inner runs of spaces made one. ``restriction_key`` reads it the same."""
    return re.sub(r" ?: ?", ":", " ".join(_plain(value).split())).casefold()


def has_restriction(e: Episode, name: str) -> bool:
    """Whether the copy ``e`` carries restriction ``name`` in any spelling (``restriction_key``)."""
    return any(restriction_key(r) == name for r in e.rights.restrictions)


def _forbids_export(res: str, fmt: str) -> bool:
    """``no_export``, or ``no_export:<fmt>``. A ``no_export:`` naming no format is read as every format: unclear
    means refused."""
    key = restriction_key(res)
    return key in ("no_export", "no_export:", f"no_export:{restriction_key(fmt)}")


def marks_problem(e: Episode) -> str | None:
    """B12's marks (ADR 0016): a licence nobody has decided. They refuse whatever licence value sits beside them."""
    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN

    marks = [m for m in (LICENSE_UNKNOWN, LICENSE_CONFLICT) if has_restriction(e, m)]
    if marks:
        return (f"rights are unknown ({', '.join(marks)}: no workspace admin has decided the licence, "
                f"license is {e.rights.license!r})")
    return None


def export_rights_problem(e: Episode, fmt: str) -> str | None:
    """Why the rights of this copy ``e`` forbid exporting it as ``fmt``, or None: a mark (``marks_problem``), a
    licence that names no licence (``clean_license``: missing, blank, or any spelling of ``UNCLEAR_LICENSES``), an
    unknown provenance, owner or consent, or a ``no_export`` or ``no_export:<fmt>`` restriction in any case or
    spacing (``restriction_key``). The one rule the export checks on every copy and ``Index.decide_export`` checks
    before a grant (CHI-1017, CHI-1030)."""
    marked = marks_problem(e)
    if marked:
        return marked
    r = e.rights
    lic = r.license
    if clean_license(lic) is None:
        return f"rights are unknown (license is {lic!r})"
    for name in ("provenance", "owner", "consent"):
        v = getattr(r, name)
        if isinstance(v, str) and licence_key(v) in UNKNOWN:
            return f"rights are unknown ({name} is {v!r})"
    for res in r.restrictions:
        if _forbids_export(res, fmt):
            return f"rights restrict exports ({res})"
    return None


def _index_episode(ds: Any, episode_id: str) -> Episode | None:
    if ds.index is None:
        return None
    try:
        return ds.index.episode(episode_id)
    except KeyError:
        return None


def row_problem(ds: Any, e: Episode) -> str | None:
    """The index copy's licence, when a label row set it, must be a decision ``Index.add_label`` checked: the meta
    store holds its record. A row written past it, naming any member, is no decision."""
    from rplat.data.index import license_row_recorded

    row = ds.index.license_row(e.id) if ds.index is not None else None
    if row is None or license_row_recorded(ds.meta, e.workspace_id, row):
        return None
    return (f"rights are unknown (licence {row['value']!r} by {row['member_id']!r} has no recorded decision in "
            "the member store: a workspace admin decides it with rplat data license)")


def _recorded_decisions(ds: Any, workspace_id: str, episode_id: str) -> list[tuple[int, str]]:
    """``(time_ns, licence)`` of every ``license_decided`` record for ``episode_id`` whose id is the one its own
    content derives (``license_decision_event``): a record at any other id is not one ``add_label`` wrote."""
    from rplat.data.index import LICENSE_DECIDED, license_decision_event
    from rplat.schema import Event

    out = []
    for ev in ds.meta.find(Event, workspace_id=workspace_id, type=LICENSE_DECIDED, episode_id=episode_id):
        d = dict(ev.data) if isinstance(ev.data, Mapping) else {}
        lic, member, t = d.get("license"), d.get("member_id"), d.get("time_ns")
        if not (isinstance(lic, str) and isinstance(member, str) and type(t) is int and d.get("episode_id") == episode_id):
            continue
        try:
            want = license_decision_event(workspace_id, episode_id, lic, member, t)
        except ValueError:
            continue
        if want.id == ev.id and dict(want.data) == dict(d):
            out.append((t, lic.strip()))
    return out


def copy_problem(ds: Any, root_id: str, lic: str) -> str | None:
    """Why licence ``lic``, copied onto a version of captured episode ``root_id`` outside the index, has no decision
    behind it, or None. With the episode in the index: a ``license_decided`` record for ``lic`` (the index copy is
    checked for the latest decision on its own), or with no licence row at all, the claim the index read from raw.
    With no index: the latest ``license_decided`` record must name ``lic``."""
    lic = lic.strip()
    ep = _index_episode(ds, root_id)
    if ep is not None:
        if ds.index.license_row(root_id) is None and ep.rights.license is not None and ep.rights.license.strip() == lic:
            return None  # nobody decided: the claim read from raw, which the index copy carries too
        if any(v == lic for _, v in _recorded_decisions(ds, ep.workspace_id, root_id)):
            return None
        return (f"no recorded licence decision for captured episode {root_id} names {lic!r}, and it is not the "
                "licence its raw file claims")
    root = ds.meta.try_get(Episode, root_id)
    if root is None:
        return f"captured episode {root_id} is in no store: its licence decision cannot be read"
    found = _recorded_decisions(ds, root.workspace_id, root_id)
    if not found:
        return (f"no index to read captured episode {root_id}'s claim from and no recorded licence decision for it "
                "in the member store")
    latest = max(t for t, _ in found)
    values = {v for t, v in found if t == latest}
    if len(values) != 1:
        return (f"recorded licence decisions for captured episode {root_id} tie at time {latest} with different "
                f"licences {sorted(values)}: which one stands is unclear")
    if values != {lic}:
        return f"the latest recorded licence decision for captured episode {root_id} is {next(iter(values))!r}"
    return None


def version_problem(ds: Any, store: str, e: Episode) -> str | None:
    """Why this stored copy ``e`` (``store`` is index or meta) must not be used for its licence, or None."""
    from rplat.data.revision import root_of

    why = marks_problem(e)
    if why:
        return why
    if store == "index":
        return row_problem(ds, e)
    lic = e.rights.license
    if lic is None:
        return None
    try:
        root = root_of(ds, e.id)
    except (KeyError, ValueError) as err:
        return f"rights are unknown (licence {lic!r} copied in the {store} store: {err.args[0] if err.args else err})"
    why = copy_problem(ds, root, lic)
    if why:
        return (f"rights are unknown (licence {lic!r} copied in the {store} store has no decision behind it: {why}; "
                "a copied licence is never a decision by itself)")
    return None


def _versions(ds: Any, episode_id: str) -> list[tuple[str, Episode]]:
    """Every stored copy of an episode as the stores hold it now, nothing cached: index (with its labels), meta."""
    found: list[tuple[str, Episode]] = []
    e = _index_episode(ds, episode_id)
    if e is not None:
        found.append(("index", e))
    got = ds.meta.try_get(Episode, episode_id)
    if got is not None:
        found.append(("meta", got))
    if not found:
        raise KeyError(f"no episode {episode_id} in the index or the meta store")
    return found


def licence_problem(ds: Any, episode_id: str) -> str | None:
    """Why ``episode_id`` must not be used (trained on, read for stats) for its licence now, or None. Every copy of
    it and of every source it derives from, in the index and the meta store, read fresh: the first problem wins."""
    todo, seen = [episode_id], set()
    while todo:  # every copy's source is a source: the union of the derivation links of the index and the meta
        cur = todo.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        try:
            versions = _versions(ds, cur)
        except KeyError as err:
            return str(err.args[0])
        where = "" if cur == episode_id else f" (its source {cur})"
        for store, e in versions:
            why = version_problem(ds, store, e)
            if why:
                return f"episode {episode_id}{where}: {why} in the {store}"
        todo += sorted({e.derived_from for _, e in versions if e.derived_from is not None})
    return None
