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
  licence it names must be the decision that stands for the captured episode it traces to: the index's licence row
  when its record stands, else the latest ``license_decided`` records, all naming it (with no licence row, the claim
  the index read from raw also does). A superseded decision names nothing (R2, CHI-1067). No index and no record, or
  two records tied at the latest time that disagree: refused by name.

Whether a licence is clear (``clean_license``, ``UNCLEAR_LICENSES``) and how a restriction label is read
(``restriction_key``, ``normal_restriction``) are defined here once too, for every reader (CHI-1030, ADR 0016), all
compared by one key (``rights_key``: look-alike letters and punctuation do not count; CHI-1063). An unknown spelling
never allows an export.

The stores are read once per call (``RightsRead``, CHI-1008): a call over many episodes shares one read, and each
per-episode check makes its own, so nothing read is kept past the call that read it.

A recorded decision clears the marks wherever they are read: on the index copy (``Index`` lays the decision over the
row) and on any other copy whose licence a ``license_decided`` record names, in any spelling of the mark, so a copy an
older ``rplat data revise`` wrote with an odd-case mark beside a decided licence is not refused for it (CHI-1030). The
stored copy is never rewritten for it.

A copy with no licence at all passes here (data captured here trains with none, as before B12); export refuses a
missing licence separately. ``copy_export_checks`` is every rights check the export runs on one stored copy, and
``export_problem`` runs it on every copy of an episode and of each source it derives from that an export reads (the
index copy, and the meta store copy a revision holds): the export calls the first on each copy it reads and
``rplat data allow-export`` (``Index.decide_export``) calls the second before it records a grant, so the grant and
the export read the same copies with the same checks (CHI-1017, CHI-1030).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import Any

from rplat.schema import Episode


#: Rights values that mean nobody decided (provenance, owner, consent, licence): not exportable. The index refuses a
#: raw file that states one of these, in any spelling (``unknown_word``).
UNKNOWN = frozenset({"unknown", "unspecified", "undecided"})

#: Licence values that name no licence: the one definition (CHI-1030, CHI-1063). Every reader that asks whether a
#: licence is clear (the export and the grant, ``rplat data license``, ``add_label``, the index reading an import
#: claim, the LeRobot import, the local owner upgrade) asks ``clean_license``, which compares ``licence_key``. The
#: export refuses a provenance, owner or consent in this set too (``unclear_word``).
UNCLEAR_LICENSES = UNKNOWN | frozenset({
    "", "other", "none", "unlicensed", "n/a", "na", "null", "nil", "missing", "undefined",
    "tbd", "tba", "tbc", "todo", "pending",  # not decided yet
    "noassertion",  # SPDX: the file makes no claim
    "not applicable", "not specified", "not stated", "not licensed", "no license", "no licence",
})

#: Letters of other alphabets that look like a Latin letter (after case folding), read as that letter, so a
#: Cyrillic ``nоne`` or ``попе`` or a Greek ``ΝΟΝΕ`` is ``none``. The table cannot hold every look-alike, so a
#: licence, a mark or a restriction with any letter or digit outside ASCII is refused outright (``_foreign``); the
#: table is what reads a provenance, owner or consent, where a name may be written in any script.
_LOOKALIKE = str.maketrans({
    "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t", "у": "y",
    "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h", "ԛ": "q", "ԝ": "w", "ӏ": "l", "п": "n", "и": "u",
    "г": "r", "ғ": "f", "ԍ": "g", "ь": "b", "з": "3", "ш": "w", "ц": "u",
    "α": "a", "β": "b", "ε": "e", "ζ": "z", "η": "n", "ι": "i", "κ": "k", "μ": "m", "ν": "n", "ο": "o", "ρ": "p",
    "τ": "t", "υ": "u", "χ": "x", "π": "n", "ω": "w", "γ": "y", "ϲ": "c", "ϳ": "j", "σ": "o", "ς": "c",
    "ո": "n", "ս": "u", "օ": "o", "հ": "h", "ց": "g", "զ": "q", "ա": "w", "ե": "t",
})


#: Digits and symbols that pass for a letter, read as that letter where a word is checked for naming nothing
#: (``_word_key``): ``N0NE`` is ``none``, ``nu11`` is ``null``. ``l`` and ``1`` are both read as ``i``.
_LEET = str.maketrans({"0": "o", "1": "i", "l": "i", "|": "i", "!": "i", "3": "e", "4": "a", "@": "a", "5": "s",
                       "$": "s", "7": "t", "8": "b", "9": "g"})


def _plain(value: str) -> str:
    """``value`` with Unicode width folded (NFKC: a full width letter is the letter) and invisible format
    characters (zero width space, byte order mark) dropped, so text that looks the same compares the same."""
    return "".join(ch for ch in unicodedata.normalize("NFKC", value) if unicodedata.category(ch) != "Cf")


def _bare(value: str) -> str:
    """``_plain(value)`` with combining marks stripped (``noné`` is ``none``, ``Café`` is ``Cafe``)."""
    return "".join(ch for ch in unicodedata.normalize("NFD", _plain(value)) if not unicodedata.category(ch).startswith("M"))


def _foreign(value: str) -> bool:
    """Whether ``value`` has a letter or digit outside ASCII once combining marks are stripped (``_bare``). Such a
    word could pass for any other (small capitals, Lisu, Cyrillic, Greek, a digit of another script), and no table
    holds every look-alike, so a licence or a mark written with one cannot be read (CHI-1063 round 1)."""
    return any(ch.isalnum() and not ch.isascii() for ch in _bare(value))


def _word_key(value: str) -> str:
    """The key a word is compared by when asking whether it names nothing or is a mark: ``rights_key`` of the
    word with combining marks stripped and digit and symbol look-alikes read as letters (``_LEET``)."""
    return "".join(ch for ch in _bare(value).casefold().translate(_LOOKALIKE).translate(_LEET) if ch.isalnum())


def rights_key(value: str) -> str:
    """What a rights word is compared by: width, case and invisible characters do not count, a look-alike letter
    from another alphabet is the Latin letter it passes for, and only letters and digits count (spaces, ``_``,
    ``-``, ``.``, ``/`` and ``:`` do not). ``" N / A "``, ``n.a.`` and ``nоne`` (Cyrillic ``о``) are ``na``, ``na``
    and ``none``; ``No-Export`` is ``noexport``."""
    return "".join(ch for ch in _plain(value).casefold().translate(_LOOKALIKE) if ch.isalnum())


_UNKNOWN_KEYS = frozenset(rights_key(w) for w in UNKNOWN)
_UNCLEAR_KEYS = frozenset(_word_key(w) for w in UNCLEAR_LICENSES)


def unknown_word(value: str) -> bool:
    """Whether ``value`` is a word in ``UNKNOWN`` in any spelling (``rights_key``): what the index refuses in a raw
    file's stated rights."""
    return rights_key(value) in _UNKNOWN_KEYS


def names_nothing(value: str) -> bool:
    """Whether ``value`` is a word in ``UNCLEAR_LICENSES`` in any spelling (``_word_key``: width, case, invisible
    characters, combining marks, punctuation, Cyrillic and Greek look-alikes in the table and digit look-alikes do
    not count), or nothing but spaces and punctuation. What a provenance, owner or consent is refused for."""
    return _word_key(value) in _UNCLEAR_KEYS


def unclear_word(value: str) -> bool:
    """Whether ``value`` names no licence: ``names_nothing``, or a letter or digit outside ASCII once combining
    marks are stripped (``_foreign``: ``N0NE``, ``noné``, small capitals, Lisu, Cyrillic, a licence named in
    Japanese). Unclear is refused."""
    return names_nothing(value) or _foreign(value)


def same_licence(a: object, b: object) -> bool:
    """Whether two licence ids name one licence: ASCII spaces around and inside runs, and ASCII case, do not count
    (``MIT`` after ``mit`` is the same decision, CHI-1030). Nothing outside ASCII is folded (no ``casefold``: the
    long s, the Kelvin sign and ``ß`` would pass for Latin letters, R2 round 2). None, or anything not a string, is
    never the same as anything."""
    return isinstance(a, str) and isinstance(b, str) and _licence_id(a) == _licence_id(b)


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _licence_id(value: str) -> str:
    return re.sub(r"[ \t\r\n\f\v]+", " ", value).strip(" ").translate(_ASCII_LOWER)


def licence_key(value: str) -> str:
    """What a licence value is compared by when asking whether it is clear (``rights_key``)."""
    return rights_key(value)


def clean_license(value: object) -> str | None:
    """The licence as stated (surrounding spaces dropped), or None when it is missing or names no licence
    (``unclear_word``: any spelling of a word in ``UNCLEAR_LICENSES``, such as ``other``, ``N/A``, ``n.a.``,
    `` None ``, ``NOASSERTION``, ``tbd``, ``N0NE``, or any letter or digit outside ASCII), or any character that
    is not its own compatibility form (``NFKC``): the long s, the Kelvin sign, a ligature or a full-width letter
    passes for a Latin one once normalized, so it is refused rather than read as that letter (R2 round 2). An accent
    on a composed letter (``Café``) still leaves a licence clear, as CHI-1063 round 1 decided."""
    if isinstance(value, str) and not unclear_word(value) and unicodedata.normalize("NFKC", value) == value:
        return value.strip()
    return None


def stated_licence_problem(lic: object) -> str | None:
    """Why the licence a copy states names no licence (``clean_license``), or None: the one check of a stated
    licence, whatever wrote it (a raw ``episode_start``, a carried claim, an index row). Every gate that reads a
    licence asks it: training through ``version_problem``, the export and the grant through ``_rights_problem``.
    No licence at all (None) is not a stated one: data captured here trains with none, and only the export refuses
    it. A licence a person decided is always clear (``Index.add_label``), so an unclear one never has a decision."""
    if lic is None or clean_license(lic) is not None:
        return None
    return f"rights are unknown (license is {lic!r})"


def restriction_key(value: str) -> str:
    """What a restriction label is matched by (``rights_key``): ``NO_EXPORT``, `` no-export`` and ``NO EXPORT``
    are ``noexport``, ``LICENSE-UNKNOWN`` is ``licenseunknown``."""
    return rights_key(value)


def normal_restriction(value: str) -> str:
    """The form rplat writes a restriction in: lower case, width folded, invisible characters dropped, spaces
    around it and around ``:`` dropped, inner runs of spaces made one. ``restriction_key`` reads it the same."""
    return re.sub(r" ?: ?", ":", " ".join(_plain(value).split())).casefold()


def is_restriction(res: str, name: str) -> bool:
    """Whether the restriction label ``res`` is ``name`` in any spelling (``_word_key``: ``restriction_key`` with
    combining marks stripped and digit look-alikes read as letters, so ``l1cense_unkn0wn`` is the mark)."""
    return _word_key(res) == _word_key(name)


def has_restriction(e: Episode, name: str) -> bool:
    """Whether the copy ``e`` carries restriction ``name`` in any spelling (``is_restriction``)."""
    return any(is_restriction(r, name) for r in e.rights.restrictions)


def _forbids_export(res: str, fmt: str) -> bool:
    """Whether restriction ``res`` forbids exporting as ``fmt``. Only two forms name formats: ``no_export``
    (every format) and ``no_export:<format>,<format>...`` (those formats), each in any ASCII spelling of
    ``no_export`` and of the formats (``_word_key``). Anything else rplat cannot read forbids every format, never
    reads as allowing:

    - any character outside ASCII (after NFKC, invisible characters dropped as ``normal_restriction`` drops them):
      ``no_éxport``, ``no_ᴇxport``, Lisu, ``no_e×port``, a restriction in another script. No table holds every
      look-alike, so none is chased;
    - any other restriction that speaks of exports (``no_export:*``, ``no_export:all``, ``no_export:``, a list
      naming something that is no format, ``export:no``, ``do_not_export``, ``no_exp0rt``);
    - a restriction that names a format but no export (``rlds``, ``lerobot only``): what it says of the format is
      unreadable. A comma list split apart (``no_export:lerobot,rlds`` read as ``no_export:lerobot`` and ``rlds``)
      so still forbids ``rlds``, and every other format too."""
    from rplat.data.export import FORMATS

    if not _plain(res).isascii():
        return True
    key, formats = _word_key(res), {_word_key(f) for f in FORMATS}
    if "export" not in key:
        return any(f in key for f in formats)
    head, colon, tail = _plain(res).partition(":")
    if _word_key(head) != "noexport":
        return True
    if not colon:
        return True  # no_export: every format
    named = [_word_key(x) for x in tail.split(",")]
    if not all(n in formats for n in named):
        return True  # a part names no format (blank, ``*``, ``all``): every format
    return _word_key(fmt) in named


def _maybe_mark(res: str) -> bool:
    """Whether ``res``, not spelled as a mark, could still be one: it has a letter or digit outside ASCII
    (``_foreign``), so rplat cannot tell what it says."""
    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN

    return _foreign(res) and not (is_restriction(res, LICENSE_UNKNOWN) or is_restriction(res, LICENSE_CONFLICT))


def marks_problem(e: Episode, decided: bool = False) -> str | None:
    """B12's marks (ADR 0016): a licence nobody has decided. They refuse whatever licence value sits beside them.
    A restriction rplat cannot read (``_maybe_mark``) may be a mark, so it refuses the same way, until a recorded
    licence decision stands (``decided``, which the caller reads); it is never dropped from the copy, since it may
    be an export restriction too (``_forbids_export`` reads it as forbidding every format)."""
    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN

    marks = [m for m in (LICENSE_UNKNOWN, LICENSE_CONFLICT) if has_restriction(e, m)]
    if marks:
        return (f"rights are unknown ({', '.join(marks)}: no workspace admin has decided the licence, "
                f"license is {e.rights.license!r})")
    unread = [] if decided else [r for r in e.rights.restrictions if _maybe_mark(r)]
    if unread:
        return (f"rights are unknown (restriction {unread[0]!r} has letters rplat cannot read and may be "
                f"{LICENSE_UNKNOWN}: no workspace admin has decided the licence, license is {e.rights.license!r})")
    return None


def export_rights_problem(e: Episode, fmt: str) -> str | None:
    """Why the rights of this copy ``e``, read alone, forbid exporting it as ``fmt``, or None: a mark
    (``marks_problem``) or what ``_rights_problem`` refuses. Neither the export nor the grant calls it: they ask
    ``copy_export_checks``, which reads the marks with the decisions behind them (a mark here refuses whatever
    decision is recorded). It is the rule for one copy with no stores at all, kept as the one place the tests of
    every spelling ask (CHI-1030, CHI-1063; CHI-1067 found it has no caller in src)."""
    return marks_problem(e) or _rights_problem(e, fmt)


def _rights_problem(e: Episode, fmt: str) -> str | None:
    """The copy's own rights, marks aside: a licence that names no licence (``clean_license``: missing, blank, or
    any spelling of ``UNCLEAR_LICENSES``), a provenance, owner or consent that names nothing (``unclear_word``), or
    a restriction that forbids ``fmt`` (``_forbids_export``). A provenance, owner or consent names nothing when it is
    a word of ``UNCLEAR_LICENSES`` in any spelling (``names_nothing``, look-alike letters read through its table,
    digit look-alikes and combining marks too); a name in another script is not refused for it, as a licence is."""
    r = e.rights
    lic = r.license
    if lic is None or stated_licence_problem(lic):
        return f"rights are unknown (license is {lic!r})"
    for name in ("provenance", "owner", "consent"):
        v = getattr(r, name)
        if isinstance(v, str) and names_nothing(v):
            return f"rights are unknown ({name} is {v!r})"
    for res in r.restrictions:
        if _forbids_export(res, fmt):
            return f"rights restrict exports ({res})"
    return None




class RightsRead:
    """What the rights rule reads from the stores for one call, each read made once and kept for that call only
    (CHI-1008): the index's episode and label tables, from one generation; each meta store copy of an episode; each
    captured episode's ``license_decided`` records; whether each licence row has its record. Nothing is read until
    a check asks for it.

    Every check takes one (``read``) and makes its own when given none, so a single call reads the stores fresh, as
    before. A call that checks many episodes (``training_licence_problems``, the grant's ``Index.decide_export``)
    makes one and hands it to every check it runs, so the rights of all its episodes cost one read of the index,
    not several per episode. Never keep one past the call: a decision or a flag written after it is not in it.

    A read keeps the index generation it read (``Index.generation``), and every check that can allow asks ``stale``
    after deciding, shared or fresh (``settled``): any row written since (any key, any member, any episode) makes a
    new generation, and the check decides again from a fresh read, a bounded number of times, then refuses (CHI-1063
    rounds 1 and 2). A refusal stands as read."""

    def __init__(self, ds: Any):
        self.ds = ds
        self._rows: dict[str, dict[str, Any]] | None = None
        self._seen: Any = None  # the index generation the tables were read at
        self._labels: dict[str, list[dict[str, Any]]] = {}
        self._index: dict[str, Episode | None] = {}
        self._meta: dict[str, Episode | None] = {}
        self._decisions: dict[tuple[str, str], list[tuple[int, str]]] = {}
        self._recorded: dict[tuple[Any, ...], bool] = {}
        self._holders: dict[str, list[str]] | None = None

    def _generation(self) -> Any:
        """The index's generation now (``Index.generation``); a fresh object, equal to nothing, for an index that
        cannot say, so a read of one is always stale."""
        gen = getattr(self.ds.index, "generation", None)
        return gen() if callable(gen) else object()

    def stale(self) -> bool:
        """Whether the index changed since this read took its tables (a new generation: some row was written).
        Never stale before it read them."""
        return self._rows is not None and self.ds.index is not None and self._generation() != self._seen

    def pin(self) -> "RightsRead":
        """Take the tables now, if not yet, so the generation this read is checked against (``stale``) is one from
        before anything else the caller reads for its decision."""
        self._table()
        return self

    def _table(self) -> dict[str, dict[str, Any]]:
        if self._rows is None:
            rows: dict[str, dict[str, Any]] = {}
            labels: dict[str, list[dict[str, Any]]] = {}
            if self.ds.index is not None:
                self._seen = self._generation()  # before the tables: a switch in between reads as stale, never missed
                snap = self.ds.index.snapshot(("episode", "label"))  # one generation: episodes with their labels
                for r in snap["episode"]:
                    rows.setdefault(r["episode_id"], r)  # the first row, as ``Index.episode`` reads it
                for x in snap["label"]:
                    labels.setdefault(x["episode_id"], []).append(x)  # table order kept: it breaks time ties
            self._rows, self._labels = rows, labels
        return self._rows

    def index_episode(self, episode_id: str) -> Episode | None:
        """The index copy with the labels laid over it (what ``Index.episode`` returns), None when not indexed."""
        if episode_id not in self._index:
            from rplat.data.index import _decided

            row = self._table().get(episode_id)
            ep = None
            if row is not None:
                ep = Episode.model_validate_json(row["record_json"])
                ep = _decided(ep, self._labels.get(ep.id, []))
            self._index[episode_id] = ep
        return self._index[episode_id]

    def labels(self, episode_id: str) -> list[dict[str, Any]]:
        """The index's label rows of ``episode_id`` from this read's generation, in table order; none with no
        index."""
        if self.ds.index is None:
            return []
        self._table()
        return self._labels.get(episode_id, [])

    def license_row(self, episode_id: str) -> dict[str, Any] | None:
        """The index's ``license`` row that decides the episode's licence (``Index.license_row``), or None."""
        from rplat.data.index import latest_license_row

        if self.ds.index is None:
            return None
        self._table()
        return latest_license_row(self._labels.get(episode_id, []), episode_id)

    def meta_episode(self, episode_id: str) -> Episode | None:
        if episode_id not in self._meta:
            self._meta[episode_id] = self.ds.meta.try_get(Episode, episode_id)
        return self._meta[episode_id]

    def row_recorded(self, workspace_id: str, row: dict[str, Any]) -> bool:
        """``license_row_recorded`` for the licence row ``row``, asked of the meta store once."""
        return self._row_record(workspace_id, row)[0]

    def row_is_decision(self, workspace_id: str, row: dict[str, Any]) -> bool:
        """Whether the record behind licence row ``row`` is one of ``decisions(workspace_id, row's episode)``: the
        row is recorded and its record is in ``workspace_id``. One meta store get, where ``decisions`` searches."""
        recorded, in_ws = self._row_record(workspace_id, row)
        return recorded and in_ws

    def _row_record(self, workspace_id: str, row: dict[str, Any]) -> tuple[bool, bool]:
        from rplat.data.index import LICENSE_DECIDED, license_decision_event
        from rplat.schema import Event

        key = (workspace_id, *(repr(row.get(k)) for k in ("episode_id", "value", "member_id", "time_ns")))
        if key not in self._recorded:
            got = want = None  # what ``license_row_recorded`` asks, with the record kept to read its workspace
            if self.ds.meta is not None and row.get("member_id") and isinstance(row.get("value"), str):
                want = license_decision_event(workspace_id, row["episode_id"], row["value"], row["member_id"],
                                              row["time_ns"])
                got = self.ds.meta.try_get(Event, want.id)
            recorded = got is not None and want is not None and got.type == LICENSE_DECIDED \
                and dict(got.data) == dict(want.data)
            self._recorded[key] = (recorded, recorded and got.workspace_id == workspace_id
                                   and type(row["time_ns"]) is int)
        return self._recorded[key]

    def decisions(self, workspace_id: str, episode_id: str) -> list[tuple[int, str]]:
        """``(time_ns, licence)`` of every ``license_decided`` record for ``episode_id`` whose id is the one its own
        content derives (``license_decision_event``): a record at any other id is not one ``add_label`` wrote."""
        key = (workspace_id, episode_id)
        if key not in self._decisions:
            from rplat.data.index import LICENSE_DECIDED, license_decision_event
            from rplat.schema import Event

            out = []
            for ev in self.ds.meta.find(Event, workspace_id=workspace_id, type=LICENSE_DECIDED, episode_id=episode_id):
                d = dict(ev.data) if isinstance(ev.data, Mapping) else {}
                lic, member, t = d.get("license"), d.get("member_id"), d.get("time_ns")
                if not (isinstance(lic, str) and isinstance(member, str) and type(t) is int
                        and d.get("episode_id") == episode_id):
                    continue
                try:
                    want = license_decision_event(workspace_id, episode_id, lic, member, t)
                except ValueError:
                    continue
                if want.id == ev.id and dict(want.data) == dict(d):
                    out.append((t, lic.strip()))
            self._decisions[key] = out
        return self._decisions[key]

    def versions(self, episode_id: str) -> list[tuple[str, Episode]]:
        """Every stored copy of an episode: index (with its labels), meta. ``KeyError`` when it is in neither."""
        found: list[tuple[str, Episode]] = []
        e = self.index_episode(episode_id)
        if e is not None:
            found.append(("index", e))
        got = self.meta_episode(episode_id)
        if got is not None:
            found.append(("meta", got))
        if not found:
            raise KeyError(f"no episode {episode_id} in the index or the meta store")
        return found

    def holders(self, episode_id: str) -> list[str]:
        """Ids of the revisions that hold ``episode_id``: as one of their episodes, or as a source one of them derives
        from (the meta store's derivation links). Read once per call."""
        if self._holders is None:
            from rplat.schema import DatasetRevision

            held: dict[str, set[str]] = {}
            for rev in self.ds.meta.find(DatasetRevision):
                for eid in rev.episode_ids:
                    cur, seen = eid, set()
                    while cur is not None and cur not in seen:
                        seen.add(cur)
                        held.setdefault(cur, set()).add(rev.id)
                        c = self.meta_episode(cur)
                        cur = c.derived_from if c is not None else None
            self._holders = {k: sorted(v) for k, v in held.items()}
        return self._holders.get(episode_id, [])

    def root_of(self, episode_id: str) -> str:
        """The captured episode a derived one traces back to (``revision.root_of``), read through this read: the
        index copy's link, else the meta store's. ``KeyError`` for an episode in no store, ``ValueError`` for a
        cycle."""
        seen = set()
        cur = episode_id
        while True:
            ep = self.index_episode(cur) or self.meta_episode(cur)
            if ep is None:
                raise KeyError(f"no episode {cur} in the index or the meta store")
            if ep.derived_from is None:
                return cur
            if cur in seen:
                raise ValueError(f"episode {episode_id} has a derived_from cycle")
            seen.add(cur)
            cur = ep.derived_from


def copy_export_checks(ds: Any, store: str, e: Episode, fmt: str,
                       read: RightsRead | None = None) -> tuple[str | None, str | None]:
    """Every rights check the export runs on the stored copy ``e`` (``store`` is index or meta) for ``fmt``, in two
    stages: ``(whether its licence is decided, its own rights)``. The first is ``version_problem``, the check training
    runs too (marks read with the decisions behind them); the second ``_rights_problem``. The one list: the export
    names the first before a missing allowed export and the second after it, and the grant asks both
    (``copy_export_problem``, through ``export_problem``). A copy outside the index refused for its licence (none, or
    one that names none) says which revise rewrites it, and that it was written before a licence decision when one is
    recorded since: deciding again would not clear it (CHI-1067)."""
    read = read or RightsRead(ds)
    own = _rights_problem(e, fmt)
    if own and store != "index" and own.startswith("rights are unknown (license is"):
        own = _stale(read, e, store, f"{own}{_stale_fix(read, e)}")
    return version_problem(ds, store, e, read), own


def copy_export_problem(ds: Any, store: str, e: Episode, fmt: str, read: RightsRead | None = None) -> str | None:
    """The first problem ``copy_export_checks`` names for the copy ``e``, or None."""
    undecided, own = copy_export_checks(ds, store, e, fmt, read)
    return undecided or own


def row_problem(ds: Any, e: Episode, read: RightsRead | None = None) -> str | None:
    """The index copy's licence, when a label row set it, must be a decision ``Index.add_label`` checked: the meta
    store holds its record. A row written past it, naming any member, is no decision."""
    read = read or RightsRead(ds)
    row = read.license_row(e.id)
    if row is None or read.row_recorded(e.workspace_id, row):
        return None
    return (f"rights are unknown (licence {row['value']!r} by {row['member_id']!r} has no recorded decision in "
            "the member store: a workspace admin decides it with rplat data license)")


def _record_names(read: RightsRead, root_id: str, lic: str) -> bool:
    """Whether the licence decision that stands for captured episode ``root_id`` names ``lic``
    (``_latest_decision``): the index's licence row when its record stands, else the latest ``license_decided``
    records, all naming it. A superseded decision names nothing: after MIT and then internal, a copy saying MIT is a
    copy from before the decision that stands, and an export of it would list a licence nobody holds now (CHI-1067).
    Up to R2 any past record would do with the episode in the index."""
    return same_licence(_latest_decision(read, root_id), lic)


def copy_problem(ds: Any, root_id: str, lic: str, read: RightsRead | None = None) -> str | None:
    """Why licence ``lic``, copied onto a version of captured episode ``root_id`` outside the index, has no decision
    behind it, or None. With the episode in the index: a ``license_decided`` record for ``lic`` (the index copy is
    checked for the latest decision on its own), or with no licence row at all, the claim the index read from raw.
    With no index: the latest ``license_decided`` record must name ``lic``."""
    read = read or RightsRead(ds)
    lic = lic.strip()
    ep = read.index_episode(root_id)
    if ep is not None:
        if read.license_row(root_id) is None and same_licence(ep.rights.license, lic):
            return None  # nobody decided: the claim read from raw, which the index copy carries too
        decided = _latest_decision(read, root_id)
        if same_licence(decided, lic):
            return None
        if decided is not None:  # an older decision may have named it: only the one that stands counts (CHI-1067)
            return (f"the latest licence decision recorded for captured episode {root_id} is {decided!r}, not "
                    f"{lic!r}: only the decision that stands counts")
        return (f"no recorded licence decision for captured episode {root_id} names {lic!r}, and it is not the "
                "licence its raw file claims")
    root = read.meta_episode(root_id)
    if root is None:
        return f"captured episode {root_id} is in no store: its licence decision cannot be read"
    found = read.decisions(root.workspace_id, root_id)
    if not found:
        return (f"no index to read captured episode {root_id}'s claim from and no recorded licence decision for it "
                "in the member store")
    latest = max(t for t, _ in found)
    values = {v for t, v in found if t == latest}
    if len({_licence_id(v) for v in values}) != 1:
        return (f"recorded licence decisions for captured episode {root_id} tie at time {latest} with different "
                f"licences {sorted(values)}: which one stands is unclear")
    if not same_licence(next(iter(values)), lic):
        return f"the latest recorded licence decision for captured episode {root_id} is {next(iter(values))!r}"
    return None


#: the fix a refusal of a revision's stale copy names, in both its forms (``_stale_fix``); a refusal holding it needs
#: no "decide the licence" after it
REVISE_FIX = "run rplat data revise again with"


def revise_step(read: RightsRead, e: Episode) -> str:
    """The revise that rewrites the copy ``e`` outside the index (a licence decision never does). Which one depends
    on the copy (CHI-1067, CHI-1031): a captured episode's copy is rewritten by any revise that holds the episode; a
    derived copy (``trim_idle``, a split piece) only by the revise that derives it, so a curate of the captured
    episode leaves it as it is, and the step names that revision's own recipe."""
    if e.derived_from is None:
        return f"{REVISE_FIX} the episode"
    revs = read.holders(e.id)
    which = f"the recipe of revision {', '.join(revs)}" if revs else "the recipe that derived it"
    return (f"{REVISE_FIX} {which} (this copy is derived, episode {e.id} from {e.derived_from}: only the revise that "
            "derives it writes it again, a revise of the captured episode alone does not)")


def _stale_fix(read: RightsRead, e: Episode) -> str:
    """What clears a refusal of the copy ``e`` outside the index: deciding again does not rewrite it, a revise does
    (``revise_step``)."""
    return ("; this copy is the one the latest rplat data revise holding the episode wrote, and a licence decision "
            "does not rewrite it: once a workspace admin has decided the licence (rplat data license), "
            f"{revise_step(read, e)}")


def _latest_decision(read: RightsRead, root_id: str) -> str | None:
    """The licence of the latest recorded decision for captured episode ``root_id``, or None when none is recorded
    or the latest ones disagree: the index copy's licence row when its record stands, else the latest
    ``license_decided`` records, all naming one licence."""
    ep = read.index_episode(root_id) or read.meta_episode(root_id)
    if ep is None or read.ds.meta is None:
        return None
    row = read.license_row(root_id)
    if row is not None and isinstance(row.get("value"), str) and read.row_is_decision(ep.workspace_id, row):
        return row["value"].strip()
    found = read.decisions(ep.workspace_id, root_id)
    if not found:
        return None
    latest = max(t for t, _ in found)
    values = {v for t, v in found if t == latest}
    return sorted(values)[0] if len({_licence_id(v) for v in values}) == 1 else None


def _stale(read: RightsRead, e: Episode, store: str, why: str, root: str | None = None) -> str:
    """The refusal of a copy outside the index, ``why``, unless a licence decision is recorded for the captured
    episode that this copy does not carry: then it says the copy was written before that decision and names the
    fix (``rplat data revise``), never that nobody decided (CHI-1011)."""
    try:
        root = root or read.root_of(e.id)
    except (KeyError, ValueError):
        return why
    decided = _latest_decision(read, root)
    if decided is None or same_licence(decided, e.rights.license):
        return why
    from rplat.data.index import LICENSE_CONFLICT, LICENSE_UNKNOWN

    marks = [m for m in (LICENSE_UNKNOWN, LICENSE_CONFLICT) if has_restriction(e, m)] or [
        f"restriction {r!r} rplat cannot read" for r in e.rights.restrictions if _maybe_mark(r)]
    return (f"rights are unknown ({', '.join([*marks, f'license {e.rights.license!r}'])}) on the {store} store copy "
            f"of episode {e.id}: the rplat data revise holding it wrote it before the licence decision {decided!r} "
            f"recorded for captured episode {root}; a licence decision does not rewrite a revision's copy: "
            f"{revise_step(read, e)}")


def version_problem(ds: Any, store: str, e: Episode, read: RightsRead | None = None) -> str | None:
    """Why this stored copy ``e`` (``store`` is index or meta) must not be used for its licence, or None. A licence
    the copy states that names no licence (``stated_licence_problem``: ``N0NE``, ``noné`` in a raw file) refuses
    first: no decision ever names one. A mark on
    the index copy is cleared by the decision ``Index`` lays over it; on any other copy, by a recorded decision
    naming the copy's licence (``_record_names``), in any spelling of the mark, the copy left as stored."""
    read = read or RightsRead(ds)
    stated = stated_licence_problem(e.rights.license)  # what the copy states, decided or not (round 2)
    if stated:  # a copy outside the index written before a decision says which revise rewrites it (R2, CHI-1067)
        return stated if store == "index" else _stale(read, e, store, stated)  # no decision yet: as before
    if store == "index":
        row = read.license_row(e.id)
        decided = (row is not None and clean_license(row.get("value")) is not None and bool(row.get("member_id"))
                   and read.row_recorded(e.workspace_id, row))
        return marks_problem(e, decided) or row_problem(ds, e, read)
    marked = marks_problem(e)
    lic = e.rights.license
    if lic is None:
        return _stale(read, e, store, f"{marked}{_stale_fix(read, e)}") if marked else None
    try:
        root = read.root_of(e.id)
    except (KeyError, ValueError) as err:
        return f"rights are unknown (licence {lic!r} copied in the {store} store: {err.args[0] if err.args else err})"
    if marked:
        return None if _record_names(read, root, lic) else _stale(read, e, store, f"{marked}{_stale_fix(read, e)}", root)
    why = copy_problem(ds, root, lic, read)
    if why:
        decided = None if ("latest recorded licence decision" in why or "the latest licence decision recorded" in why) \
            else _latest_decision(read, root)
        later = (f"; the latest licence decision recorded for captured episode {root} is {decided!r}, which this copy "
                 "does not carry" if decided is not None and decided != lic else "")  # CHI-1011: name it
        return (f"rights are unknown (licence {lic!r} copied in the {store} store has no decision behind it: {why}; "
                f"a copied licence is never a decision by itself{later}){_stale_fix(read, e)}")
    return None


def _walk(read: RightsRead, episode_id: str) -> Iterator[tuple[str, list[tuple[str, Episode]]]]:
    """``(episode id, its stored copies)`` for ``episode_id`` and every source it derives from (the union of the
    derivation links of the index and the meta store). ``KeyError`` names an episode in no store."""
    todo, seen = [episode_id], set()
    while todo:
        cur = todo.pop(0)
        if cur in seen:
            continue
        seen.add(cur)
        versions = read.versions(cur)
        yield cur, versions
        todo += sorted({e.derived_from for _, e in versions if e.derived_from is not None})


def _chain_problem(read: RightsRead, episode_id: str, check: Callable[[str, Episode], str | None]) -> str | None:
    """The first problem ``check(store, copy)`` names on any copy of ``episode_id`` or of a source, or None."""
    try:
        for cur, versions in _walk(read, episode_id):
            where = "" if cur == episode_id else f" (its source {cur})"
            for store, e in versions:
                why = check(store, e)
                if why:
                    return f"episode {episode_id}{where}: {why} in the {store}"
    except KeyError as err:
        return str(err.args[0])
    return None


#: How many times a check decides again when the index moved on while it read; past this it refuses.
SETTLE_TRIES = 5


def unsettled(episode_id: str) -> str:
    """The refusal when the rights kept changing while they were read (``settled``)."""
    return (f"episode {episode_id}: its rights changed while they were read, {SETTLE_TRIES} times running; nothing "
            "is allowed on rights that do not hold still: try again")


def settled(ds: Any, read: RightsRead | None, decide: Callable[[RightsRead], Any], allows: Callable[[Any], bool],
            refuse: Callable[[], Any]) -> Any:
    """``decide(read)``, returned only as read at the index generation it was decided at: a refusal stands as read,
    but an allow is returned only when the generation the read took (``RightsRead.pin``, before anything else the
    decision reads) is still the current one after deciding (``RightsRead.stale``), fresh reads included. Otherwise
    it decides again from a fresh read, at most ``SETTLE_TRIES`` times in all, and then ``refuse()`` (round 2)."""
    read = read or RightsRead(ds)
    for _ in range(SETTLE_TRIES):
        got = decide(read.pin())
        if not allows(got) or not read.stale():
            return got
        read = RightsRead(ds)
    return refuse()


def licence_problem(ds: Any, episode_id: str, read: RightsRead | None = None) -> str | None:
    """Why ``episode_id`` must not be used (trained on, read for stats) for its licence now, or None. Every copy of
    it and of every source it derives from, in the index and the meta store: the first problem wins. Read fresh
    for this call, or through ``read`` when the caller checks several episodes in one call; an allow stands only
    at the index generation it was read at (``settled``)."""
    return settled(ds, read, lambda r: _chain_problem(r, episode_id, lambda store, e: version_problem(ds, store, e, r)),
                   lambda why: why is None, lambda: unsettled(episode_id))


def revision_copies(ds: Any, read: RightsRead | None = None) -> set[str]:
    """Ids of the episodes some revision holds (any workspace): each revision's episodes and every source they derive
    from, down the derivation links of the index and the meta store, as the export walks them. Their meta store
    copies are the ones an export can read now: a copy no revision holds (the one a capture writes) is read by no
    export, and the revise that makes a revision rewrites it first."""
    from rplat.schema import DatasetRevision

    read = read or RightsRead(ds)
    held: set[str] = set()
    todo = [eid for rev in ds.meta.find(DatasetRevision) for eid in rev.episode_ids]
    while todo:
        cur = todo.pop()
        if cur in held:
            continue
        held.add(cur)
        ic = read.index_episode(cur)  # parsed once per call and kept for the checks after (CHI-1067)
        index_link = ic.derived_from if ic is not None else None
        c = read.meta_episode(cur)
        todo += [x for x in (index_link, c.derived_from if c is not None else None) if x is not None]
    return held


def export_problem(ds: Any, episode_id: str, fmt: str, held: Collection[str],
                   read: RightsRead | None = None) -> str | None:
    """Why the rights of ``episode_id`` forbid exporting it as ``fmt``, or None: ``copy_export_problem`` on every
    copy of it and of every source it derives from that an export reads, the index copy always and the meta store
    copy when a revision holds it (``held``, from ``revision_copies``). What a grant checks (``Index.decide_export``),
    so a grant never stands where the export would refuse the rights. A grant of many episodes hands one ``read``
    to every call; an allow stands only at the index generation it was read at (``settled``)."""
    return settled(ds, read, lambda r: _chain_problem(r, episode_id, lambda store, e: None
                                                      if store == "meta" and e.id not in held
                                                      else copy_export_problem(ds, store, e, fmt, r)),
                   lambda why: why is None, lambda: unsettled(episode_id))
