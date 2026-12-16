"""LeRobot dataset import: a dataset on disk or on the Hugging Face hub, read as source episodes with rights.

What is read. ``meta/info.json`` (format v2.0, v2.1 or v3.0), the ``data/**/*.parquet`` frame tables, the task names
(``meta/tasks.*``) and the licence (``README.md`` front matter, then ``info.json``). Only data files are ever fetched
or opened: no video, no Python or other code from the dataset, and nothing is executed. Videos are listed as not
imported (decoding them needs a codec this build does not ship), so an import is joint states and actions only.

What is refused, all of it before one episode is yielded (``ImportRefused`` lists every reason):

- an unknown format, a missing ``action``, ``observation.state``, ``timestamp`` or ``episode_index`` column, no joint
  names (unless given), action and state names or widths that differ, a row whose width differs from the names;
- an ``action`` or ``observation.state`` feature stating an ``fps`` that is not ``info.json``'s, and a
  ``recorded_rates_hz`` or ``action_source`` (what an rplat export states) that cannot be read;
- an episode with a NaN or infinite value, a missing value, a non-finite or non-increasing timestamp, fewer than two
  frames, rows that are not one run per episode, or an index that shows up in two files.

``skip_bad`` imports the episodes that are fine and records the refused ones (by index, with the reason) in the
provenance, instead of refusing the whole dataset. Nothing is ever repaired.

Rights. The source (hub repo and commit, or directory and a hash of its files), the licence as stated and the hash of
every file read are recorded in ``provenance()``. A missing or unclear licence (``other``, ``unknown``) is passed on
as ``unknown``, and so is more than one licence: a README list naming two, or a README and ``info.json`` that
disagree (every value is recorded as stated), and a README front matter that cannot be read. The index then never
allows an export of those episodes until a person decides (ADR 0016).

One read. Every file is read once into memory; the hash recorded and the bytes parsed are the same buffer, so a file
that changes during the import cannot be hashed as one thing and imported as another. Symlinked files and folders
are refused.

Source. ``real`` or ``sim`` is never guessed from a name. It comes from what the dataset states, else from the caller
(``source=``); with neither the import is refused. Every marker the dataset carries is read, on a local and a hub
import alike (``FETCHABLE`` brings them): ``meta/info.json`` ``source``, ``episode_source`` per episode in an rplat
export's ``rplat_export.json``, and the ``episode_source`` and ``provenance`` of each episode in the per-episode
files of every supported format (``meta/episodes.jsonl`` of v2, the ``meta/episodes`` tables of v3). If any of
them says generated (a provenance starting ``sim:twin:`` is the generator's), the import is refused: generated data
is never imported as real or sim. Markers that disagree with each other or with the caller are refused too, and so
is a marker file that cannot be read, a per-episode file of another kind (it cannot be read for markers), and on the
hub a per-episode file a fetch would not take. Only a dataset with no marker left takes the caller's word.

Rate and action. The sessions state ``info.json``'s ``fps`` as their rate (``nominal_hz``), exactly as given, and
keep every frame's time. An rplat export says what it holds: ``recorded_rates_hz`` (the rates its episodes were
recorded at, when ``--fps`` took a near one, CHI-1025) and ``action_source`` (``applied``, or ``commanded`` for a
LeRobot import it carried on, CHI-1006). Both go into the provenance as stated, and recorded rates other than
``fps`` add a warning. The ``action`` column is always recorded as the commanded action: an export of these sessions
labels it so.

Units. The platform's joint unit is the radian and the integrity gate's motion tolerances are in radians. LeRobot
does not say what its numbers are (SO-101 datasets use a -100..100 scale, others degrees or radians), so nothing is
assumed: every stream's unit comes from the dataset's metadata (a ``unit`` on the action or state feature, or
``units`` in ``info.json`` for both) or from the caller (``units=``); a stream with neither is refused, and so is a
stated value that is not a supported unit (named with its stream, never dropped). ``radians`` and ``degrees``
(converted to radians) are the stated unit; ``raw`` keeps the numbers untouched with the unit unknown, and the gate's
radian tolerances then do not fit them (the output says so). Values beyond +-7 under ``radians`` only add a warning.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from rplat.slots import DataSource, SourceEpisode, SourceFrame, register

FORMATS = ("v2.0", "v2.1", "v3.0")
UNITS = ("radians", "degrees", "raw")
RADIAN_LIMIT = 7.0  # a joint value beyond this is probably not radians (a full turn is 6.28): a warning, never a guess
UNIT_NAMES = {"radians": "radians", "radian": "radians", "rad": "radians", "degrees": "degrees", "degree": "degrees",
              "deg": "degrees"}
DEFAULT_MAX_BYTES = 200_000_000  # 200 MB
HUB = "https://huggingface.co"
REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
REVISION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
#: the only files a fetch asks for: the card, the info, the task names, the frame tables, and the files that say
#: where each episode came from (an rplat export's manifest, and every per-episode file: ``meta/episodes.jsonl`` of
#: v2, the ``meta/episodes/`` tables of v3, and any other ``meta/episodes`` file, which the import then refuses as
#: unsupported), so a hub import reads every source marker a local one does
FETCHABLE = re.compile(r"^(README\.md|meta/info\.json|meta/tasks\.(parquet|jsonl)|rplat_export\.json|"
                       r"data/[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*\.parquet|"
                       r"meta/episodes(\.[A-Za-z0-9_.\-]+|/[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*))$")


def _episode_marker_file(rel: str) -> bool:
    """A file that may say where episodes came from: ``meta/episodes.<ext>`` or anything under ``meta/episodes/``."""
    return rel.startswith(("meta/episodes/", "meta/episodes."))


class ImportRefused(ValueError):
    """The dataset cannot be imported honestly. ``reasons`` names every problem found."""

    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


class FetchRefused(RuntimeError):
    """The hub could not be read, or what it offers breaks a limit (size, file names, hashes)."""


# ---------------------------------------------------------------- fetching


@dataclass(frozen=True)
class Fetched:
    root: Path
    repo: str
    commit: str
    bytes: int
    files: tuple[str, ...]
    skipped: tuple[str, ...]  # offered by the repo, not fetched (videos, code, anything else)


#: an rplat export's manifest (``rplat.data.export.base.MANIFEST``)
EXPORT_MANIFEST = "rplat_export.json"


def _safe_target(root: Path, rel: str) -> Path:
    p = PurePosixPath(rel)
    if p.is_absolute() or ".." in p.parts or not FETCHABLE.match(rel):
        raise FetchRefused(f"refusing to fetch {rel!r}: not a data file")
    out = (root / rel).resolve()
    if root.resolve() not in out.parents:
        raise FetchRefused(f"refusing to fetch {rel!r}: outside the target folder")
    return out


def fetch_dataset(repo: str, dest: Path, *, revision: str = "main", max_bytes: int = DEFAULT_MAX_BYTES,
                  client: Any = None) -> Fetched:
    """Download the data files of a public hub dataset into ``dest/<repo>@<commit>``. The listing is read first and
    the whole fetch is refused when the data files add up to more than ``max_bytes``. No token is sent. Every file
    must get exactly the byte count the hub lists (a listing with no count refuses the fetch) and, for large files,
    its sha256. The revision is pinned to its commit."""
    import httpx

    if not REPO_PATTERN.match(repo):
        raise FetchRefused(f"{repo!r} is not a hub dataset id (org/name)")
    if not REVISION_PATTERN.match(revision) or ".." in revision:
        raise FetchRefused(f"{revision!r} is not a revision name or commit hash")
    own = client is None
    http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=True,
                                  headers={"user-agent": "rplat-import"})
    try:
        from urllib.parse import quote

        r = http.get(f"{HUB}/api/datasets/{repo}/revision/{quote(revision, safe='')}", params={"blobs": "true"})
        if r.status_code != 200:
            raise FetchRefused(f"hub listing for {repo}@{revision}: HTTP {r.status_code} (private, gated or missing?)")
        info = r.json()
        commit = info.get("sha")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise FetchRefused(f"hub listing for {repo}@{revision} has no commit hash")
        wanted, skipped = [], []
        for s in info.get("siblings", []):
            rel = s.get("rfilename", "")
            (wanted if FETCHABLE.match(rel) and ".." not in rel.split("/") else skipped).append(s)
        unfetched = sorted(s.get("rfilename", "") for s in skipped if _episode_marker_file(s.get("rfilename", "")))
        if unfetched:  # a per-episode file the import could not read would leave its source markers unread
            raise FetchRefused(f"{repo}@{commit[:12]}: {', '.join(unfetched)} may say where episodes came from, but "
                               "its name is not one a fetch takes; nothing was fetched")
        if not any(s["rfilename"] == "meta/info.json" for s in wanted) or not any(
                s["rfilename"].startswith("data/") for s in wanted):
            raise FetchRefused(f"{repo}@{commit[:12]} does not look like a LeRobot dataset (no meta/info.json or data/)")
        for s in wanted:  # every byte is checked against the listing, so the listing must give a real count
            size = s.get("size")
            if type(size) is not int or size < 0:
                raise FetchRefused(f"{s['rfilename']}: the hub lists its size as {size!r}, not a byte count; "
                                   "nothing was fetched")
        total = sum(s["size"] for s in wanted)
        if total > max_bytes:
            raise FetchRefused(f"{repo}@{commit[:12]}: the data files are {total / 1e6:.1f} MB, over the "
                               f"{max_bytes / 1e6:.0f} MB limit; nothing was fetched")
        final = dest / f"{repo.replace('/', '__')}@{commit}"
        root = final.with_name(final.name + ".part")  # a fetch that fails leaves no half-dataset to be imported later
        shutil.rmtree(root, ignore_errors=True)
        got = 0
        for s in wanted:
            rel = s["rfilename"]
            target = _safe_target(root, rel)
            want = s["size"]
            sha = (s.get("lfs") or {}).get("sha256")
            h = hashlib.sha256()
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            n = 0
            with http.stream("GET", f"{HUB}/datasets/{repo}/resolve/{commit}/{quote(rel)}") as resp:
                if resp.status_code != 200:
                    raise FetchRefused(f"{rel}: HTTP {resp.status_code}")
                with open(tmp, "wb") as f:
                    for block in resp.iter_bytes(1 << 20):
                        n += len(block)
                        if n > want or got + n > max_bytes:
                            tmp.unlink(missing_ok=True)
                            raise FetchRefused(f"{rel}: more bytes than the {want} the hub lists, or over the limit")
                        h.update(block)
                        f.write(block)
            if n != want:
                tmp.unlink(missing_ok=True)
                raise FetchRefused(f"{rel}: got {n} bytes, the hub lists {want}")
            if sha and h.hexdigest() != sha:
                tmp.unlink(missing_ok=True)
                raise FetchRefused(f"{rel}: sha256 does not match the hub's listing")
            tmp.replace(target)
            got += n
        shutil.rmtree(final, ignore_errors=True)
        root.rename(final)
        return Fetched(final, repo, commit, got, tuple(sorted(s["rfilename"] for s in wanted)),
                       tuple(sorted(s.get("rfilename", "") for s in skipped)))
    except BaseException:
        shutil.rmtree(locals().get("root", Path("/nonexistent-rplat")), ignore_errors=True)
        raise
    finally:
        if own:
            http.close()


# ---------------------------------------------------------------- reading


def _names(feature: Mapping[str, Any]) -> list[str] | None:
    n = feature.get("names")
    if isinstance(n, Mapping):  # v2: {"motors": [...]}
        lists = [v for v in n.values() if isinstance(v, list)]
        n = lists[0] if len(lists) == 1 else None
    if not isinstance(n, list) or not all(isinstance(x, str) and x for x in n):
        return None
    return [x.removesuffix(".pos") for x in n]


def _front_matter_license(raw: bytes | None) -> tuple[Any, str | None]:
    """(the README front matter's ``license`` as stated, why the front matter cannot be read). No README or no front
    matter states nothing; a front matter that cannot be read is a problem, never "nothing stated"."""
    if raw is None:
        return None, None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None, "README.md is not UTF-8"
    if not re.match(r"\A---\r?\n", text):
        return None, None
    m = re.match(r"\A---\r?\n(.*?)\r?\n---", text, re.S)
    if not m:
        return None, "README.md front matter is not closed"
    import yaml

    from rplat import yamlfile

    try:
        card = yamlfile.load(m.group(1), line_offset=1)  # the opening --- is line 1
    except yamlfile.DuplicateKey as e:
        return None, f"README.md front matter: {e}"
    except yaml.YAMLError:
        return None, "README.md front matter is not YAML"
    if card is None:
        return None, None
    if not isinstance(card, dict):
        return None, "README.md front matter is not a mapping"
    return card.get("license"), None


def _jsonable(v: Any) -> Any:
    """A stated value as it can be recorded: strings, numbers and lists of them as they are, anything else as text."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return repr(v)


def _licence_names(v: Any) -> tuple[list[str], bool]:
    """(every licence a field names, whether any of them is not a name at all). A list names each of its items."""
    if v is None:
        return [], False
    items = v if isinstance(v, list) else [v]
    names = [x.strip() for x in items if isinstance(x, str) and x.strip()]
    return names, len(names) != len(items)


def _matrix(col: Any, width: int, what: str, problems: list[str]) -> Any:
    """A (rows, width) float64 array from a list column, or None after naming the problem."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    arr = col.combine_chunks() if hasattr(col, "combine_chunks") else col
    if not (pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type) or pa.types.is_fixed_size_list(arr.type)):
        problems.append(f"{what} is not a list column ({arr.type})")
        return None
    if arr.null_count:
        problems.append(f"{what} has {arr.null_count} missing rows")
        return None
    lens = pc.list_value_length(arr)
    if len(arr) and (pc.min(lens).as_py() != width or pc.max(lens).as_py() != width):
        problems.append(f"{what} rows are {pc.min(lens).as_py()} to {pc.max(lens).as_py()} wide, expected {width}")
        return None
    flat = arr.flatten()
    if flat.null_count:
        problems.append(f"{what} has {flat.null_count} missing values")
        return None
    return flat.to_numpy(zero_copy_only=False).astype(np.float64).reshape(len(arr), width)


def _read_once(root: Path, rel: str) -> bytes:
    """The bytes of ``root/rel``, read once. Refuses a symlink anywhere on the way (a link can point outside the
    dataset, or be swapped for another file)."""
    p = root
    for part in PurePosixPath(rel).parts:
        p = p / part
        if p.is_symlink():
            raise ImportRefused([f"{rel}: {p.relative_to(root)} is a symlink; a dataset of links is not imported"])
    return p.read_bytes()


#: where a v3 dataset keeps its episodes tables (an rplat export puts each episode's source and provenance there)
EPISODES_DIR = "meta/episodes"
#: where a v2 dataset keeps one line per episode (it can carry ``episode_source`` and ``provenance`` too)
EPISODES_JSONL = "meta/episodes.jsonl"


def _unsupported_episode_files(root: Path) -> list[str]:
    """Per-episode files the import cannot read for source markers: anything under ``meta/episodes/`` that is not a
    parquet table, and any ``meta/episodes.<ext>`` but ``meta/episodes.jsonl``. Links are found by ``_tree_files``."""
    import os

    meta = root / "meta"
    if meta.is_symlink() or not meta.is_dir():
        return []
    out = [f"meta/{p.name}" for p in meta.iterdir()
           if p.name.startswith("episodes.") and p.name != "episodes.jsonl" and not p.is_dir()]
    top = root / EPISODES_DIR
    if top.is_dir() and not top.is_symlink():
        for here, _, names in os.walk(top, followlinks=False):
            for name in names:
                p = Path(here) / name
                if not p.is_symlink() and p.suffix != ".parquet":
                    out.append(str(p.relative_to(root)))
    return sorted(out)


def _tree_files(root: Path, sub: str) -> tuple[list[Path], list[str]]:
    """The ``<sub>/**/*.parquet`` files, and every symlink (file or folder) found under ``sub``."""
    import os

    files: list[Path] = []
    links: list[str] = []
    for part in PurePosixPath(sub).parents:  # a link on the way in (``meta``) is a link too
        if str(part) != "." and (root / part).is_symlink():
            return [], [str(part)]
    top = root / sub
    if top.is_symlink():
        return [], [sub]
    if not top.is_dir():
        return [], []
    for here, dirs, names in os.walk(top, followlinks=False):
        for name in [*dirs, *names]:
            p = Path(here) / name
            if p.is_symlink():
                links.append(str(p.relative_to(root)))
            elif p.suffix == ".parquet" and p.is_file():
                files.append(p)
    return sorted(files), sorted(links)


def _unit_from(value: Any) -> str | None:
    return UNIT_NAMES.get(value.strip().lower()) if isinstance(value, str) else None


@register("data_source", "lerobot_import")
class LeRobotImport(DataSource):
    """Imports a LeRobot dataset (v2 or v3) as joint-state and action episodes, with rights and provenance."""

    CAPABILITIES = frozenset({"actions", "rights"})

    def __init__(self, root: str | Path, *, origin: str | None = None, revision: str | None = None,
                 role: str = "follower", source: str | None = None, control_source: str = "human",
                 units: str | None = None, joints: list[str] | None = None, skip_bad: bool = False):
        if units is not None and units not in UNITS:
            raise ValueError(f"units is one of {list(UNITS)}")
        if source is not None and source not in ("real", "sim"):
            raise ValueError("source is 'real' or 'sim'")
        self.root = Path(root)
        self.role, self.control_source, self.skip_bad = role, control_source, skip_bad
        self._blobs: dict[str, bytes] = {}  # every file, read once: what is hashed is what is parsed
        info_rel = "meta/info.json"
        if not (self.root / info_rel).is_file():
            raise ImportRefused([f"{self.root} has no meta/info.json: not a LeRobot dataset"])
        try:
            info = json.loads(self._blob(info_rel).decode("utf-8"))
        except (OSError, ValueError) as e:  # UnicodeDecodeError is a ValueError
            raise ImportRefused([f"meta/info.json cannot be read: {e}"]) from None
        if not isinstance(info, dict):
            raise ImportRefused(["meta/info.json is not an object"])
        self.info = info
        problems: list[str] = []
        if info.get("codebase_version") not in FORMATS:
            problems.append(f"unsupported format {info.get('codebase_version')!r}, expected one of {list(FORMATS)}")
        fps = info.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
            problems.append(f"fps {fps!r} is not a positive number")
        self.fps = float(fps) if isinstance(fps, (int, float)) and not isinstance(fps, bool) else 0.0
        feats = info.get("features") if isinstance(info.get("features"), dict) else {}
        missing = [k for k in ("action", "observation.state") if not isinstance(feats.get(k), dict)]
        if missing:
            problems.append(f"missing features: {missing}")
        for k in ("action", "observation.state"):  # the sessions state info.json's rate: a feature never says another
            own = feats.get(k).get("fps") if isinstance(feats.get(k), dict) else None
            if own is not None and (isinstance(own, bool) or not isinstance(own, (int, float)) or own != fps):
                problems.append(f"feature {k} states fps {own!r}, meta/info.json fps {fps!r}: the sessions would "
                                "state one rate for frames recorded at the other")
        self.recorded_rates = self._recorded_rates(info, problems)
        self.action_stated = self._action_stated(info, problems)
        self.joints = self._joint_names(feats, joints, problems)
        self.files, links = _tree_files(self.root, "data")
        self.episode_tables, ep_links = _tree_files(self.root, EPISODES_DIR)
        if links or ep_links:
            raise ImportRefused([f"{rel}: a symlink; a dataset of links is not imported" for rel in [*links, *ep_links]])
        jsonl = self.root / EPISODES_JSONL
        self.episode_lines = EPISODES_JSONL if jsonl.exists() or jsonl.is_symlink() else None
        for rel in _unsupported_episode_files(self.root):
            problems.append(f"{rel}: a per-episode file the import cannot read (it reads {EPISODES_JSONL} and "
                            f"{EPISODES_DIR}/**/*.parquet), and it may say where its episodes came from")
        if not self.files:
            problems.append("no data/**/*.parquet frame tables")
        self.source, self.source_basis = self._source(info, source, problems)
        self.units, self.units_basis = self._units(info, feats, units, problems)
        if problems:
            raise ImportRefused(problems)
        self.video_keys = sorted(k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") in
                                 ("video", "image"))
        rel = [info_rel, *(str(p.relative_to(self.root)) for p in [*self.files, *self.episode_tables])]
        for extra in ("README.md", "meta/tasks.parquet", "meta/tasks.jsonl", EXPORT_MANIFEST, EPISODES_JSONL):
            if (self.root / extra).is_file() or (self.root / extra).is_symlink():
                rel.append(extra)
        sym: list[str] = []
        for r in sorted(rel):
            try:
                self._blob(r)
            except ImportRefused as e:
                sym += e.reasons
        if sym:
            raise ImportRefused(sym)
        self.file_hashes = {r: hashlib.sha256(self._blobs[r]).hexdigest() for r in sorted(rel)}
        digest = hashlib.sha256(json.dumps(self.file_hashes, sort_keys=True).encode()).hexdigest()
        self.origin = origin or f"path:{self.root.resolve()}"
        self.revision = revision or f"content-sha256:{digest}"
        self._license(info)
        self.tasks = self._tasks()
        self._scan: tuple[list[tuple[int, Any, Any, Any, str]], dict[int, str]] | None = None
        self._max_abs = 0.0

    def _blob(self, rel: str) -> bytes:
        if rel not in self._blobs:
            self._blobs[rel] = _read_once(self.root, rel)
        return self._blobs[rel]

    def _license(self, info: Mapping[str, Any]) -> None:
        """The licence claimed, from the README front matter and ``info.json``. Every licence they name must be one
        and the same clear licence: several (a list of two in the README, or a README and an ``info.json`` that
        disagree) is a conflict, and a conflict, an unclear value or an unreadable front matter is unknown. Every
        value is kept as stated."""
        from rplat.data.index import clean_license

        readme, unreadable = _front_matter_license(self._blobs.get("README.md"))
        stated_info = info.get("license")
        self.license_readme, self.license_info = _jsonable(readme), _jsonable(stated_info)
        r, r_odd = _licence_names(readme)
        i, i_odd = _licence_names(stated_info)
        firsts: dict[str, str] = {}
        for x in [*r, *i]:  # the README's spelling first
            firsts.setdefault(x.lower(), x)
        distinct = list(firsts.values())
        self.license_conflict = len(distinct) > 1
        self.license_stated = distinct[0] if len(distinct) == 1 else (distinct or None)
        where = [w for w, names in (("readme", r), ("info", i)) if names]
        if unreadable:
            self.license_source = f"unreadable: {unreadable}"
        elif self.license_conflict:
            self.license_source = "conflict"
        else:
            self.license_source = " and ".join(where) or "none"
        clear = len(distinct) == 1 and not (r_odd or i_odd or unreadable)
        self.license = clean_license(distinct[0]) if clear else None

    def _recorded_rates(self, info: Mapping[str, Any], problems: list[str]) -> list[float] | None:
        """The rates the episodes were recorded at, when the dataset states them (an rplat export's
        ``recorded_rates_hz``, CHI-1025: exported at ``fps`` as asked, recorded at these). Kept in the provenance, and
        a warning when it is not ``fps`` alone; one that cannot be read refuses the import."""
        if "recorded_rates_hz" not in info:
            return None
        got = info["recorded_rates_hz"]
        if (not isinstance(got, list) or not got or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                                        or not math.isfinite(x) or x <= 0 for x in got)):
            problems.append(f"meta/info.json recorded_rates_hz {got!r} is not a list of rates above 0")
            return None
        return sorted(float(x) for x in got)

    def _action_stated(self, info: Mapping[str, Any], problems: list[str]) -> str | None:
        """What the dataset says its ``action`` is (an rplat export's ``action_source``: ``applied`` or ``commanded``,
        CHI-1006), kept in the provenance. The import records it as the commanded action either way; a value it
        cannot read refuses the import."""
        if "action_source" not in info:
            return None
        got = info["action_source"]
        if got not in ("applied", "commanded"):
            problems.append(f"meta/info.json action_source {got!r} is not 'applied' or 'commanded'")
            return None
        return got

    def _source(self, info: Mapping[str, Any], given: str | None, problems: list[str]) -> tuple[str, str]:
        """real or sim, from what the dataset states or what the caller says. Never from a name. Every source marker
        the dataset carries is read (``_source_markers``): any that says generated refuses the import, so generated
        episodes never come back in as captured ones; markers that disagree with each other, or with the source
        asked for, refuse it too."""
        markers = self._source_markers(info, problems)
        generated = [where for _, where, value in markers if value == "generated"]
        if generated:
            problems.append(f"{'; '.join(generated)}: expected 'real' or 'sim'. The dataset holds generated episodes "
                            "(an rplat export of twin data), and generated data is never imported as real or sim")
            return "real", "invalid"
        if info.get("source") == "mixed":
            problems.append("info.json says source 'mixed': expected 'real' or 'sim'. The dataset mixes sources (an "
                            "rplat export, whose rplat_export.json names each episode's), and one import states one "
                            "source: export each source on its own")
            return "real", "invalid"
        odd = [where for _, where, value in markers if value not in ("real", "sim")]
        if odd:
            problems.append(f"source markers that are not 'real' or 'sim': {', '.join(odd)}")
            return "real", "invalid"
        stated = sorted({value for _, _, value in markers})
        if len(stated) > 1:
            problems.append("the dataset's source markers disagree: " + "; ".join(where for _, where, _ in markers)
                            + ". One import states one source, so a dataset that says two is refused")
            return "real", "conflict"
        if stated and given is not None and stated != [given]:
            problems.append(f"{'; '.join(where for _, where, _ in markers)} but source={given!r} was given: a "
                            "dataset is imported only as the source it states")
        if given is not None:
            return given, "stated by the importer"
        if stated:
            return stated[0], "stated in " + " and ".join(sorted({f for f, _, _ in markers}))
        problems.append("the dataset does not say whether it is real or sim, and a name is not evidence: "
                        "pass source='real' or 'sim' (--source)")
        return "real", "unknown"

    def _source_markers(self, info: Mapping[str, Any], problems: list[str]) -> list[tuple[str, str, str]]:
        """Every statement the dataset makes about where its episodes came from, as (file, what it says, value):
        ``meta/info.json`` ``source``, each ``episode_source`` in ``rplat_export.json``, and the ``episode_source``
        and ``provenance`` of every episode in each per-episode file of every supported format: the lines of
        ``meta/episodes.jsonl`` (v2) and the columns of every ``meta/episodes`` table (v3). A provenance is a marker
        only when it is the generator's (``GENERATED_PROVENANCE``). A marker file that cannot be read, or an episode
        a marker column or the manifest leaves without a source, is a problem, never skipped."""
        from rplat.adapters.data_source.sim_generator import GENERATED_PROVENANCE

        out: list[tuple[str, str, str]] = []

        def add(where: str, column: str, values: Any) -> None:
            for v in sorted({str(x) for x in values}):
                out.append((where, f"{where} {column} says {v!r}", v))

        stated = info.get("source")
        if stated is not None:
            if not isinstance(stated, str) or not stated.strip():
                problems.append(f"meta/info.json source {stated!r} is not a source name")
            else:
                out.append(("meta/info.json", f"info.json says source {stated!r}", stated))
        p = self.root / EXPORT_MANIFEST
        if p.exists() or p.is_symlink():
            try:
                episodes = json.loads(self._blob(EXPORT_MANIFEST))["episodes"]
                found = [e["episode_source"] for e in episodes]
            except ImportRefused as e:
                problems += e.reasons
            except (OSError, ValueError, KeyError, TypeError) as e:
                problems.append(f"{EXPORT_MANIFEST} cannot be read for its episode sources ({type(e).__name__}): an "
                                "rplat export is imported only as the source it was exported as")
            else:
                if not found or any(not isinstance(x, str) or not x.strip() for x in found):
                    problems.append(f"{EXPORT_MANIFEST} names no source for some of its episodes")
                else:
                    add(EXPORT_MANIFEST, "episode_source", found)
        def columns(rel: str, found: Mapping[str, list[Any]]) -> None:
            for column in ("episode_source", "provenance"):
                if column not in found:
                    continue
                values = found[column]
                if any(not isinstance(v, str) or not v.strip() for v in values):
                    problems.append(f"{rel} column {column} names no {column.replace('_', ' ')} for some episodes")
                    continue
                if column == "episode_source":
                    add(rel, "episode_source", values)
                elif any(v.startswith(GENERATED_PROVENANCE) for v in values):
                    out.append((rel, f"{rel} provenance says generated ({GENERATED_PROVENANCE}...)", "generated"))

        if self.episode_lines is not None:
            rel = self.episode_lines
            try:
                rows = [json.loads(line) for line in self._blob(rel).decode("utf-8").splitlines() if line.strip()]
                if not all(isinstance(r, dict) for r in rows):
                    raise ValueError("a line is not an object")
            except ImportRefused as e:
                problems += e.reasons
            except (OSError, ValueError) as e:  # UnicodeDecodeError is a ValueError
                problems.append(f"{rel} cannot be read as JSON lines ({type(e).__name__}): it may say where its "
                                "episodes came from")
            else:
                keys = {k for r in rows for k in r} & {"episode_source", "provenance"}
                columns(rel, {k: [r.get(k) for r in rows] for k in keys})
        for path in self.episode_tables:
            rel = str(path.relative_to(self.root))
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                table = pq.read_table(pa.BufferReader(self._blob(rel)))
            except ImportRefused as e:
                problems += e.reasons
                continue
            except Exception as e:  # noqa: BLE001 - a marker file that cannot be read is a refusal, whatever the library says
                problems.append(f"{rel} cannot be read as parquet ({type(e).__name__}): the episodes table may say "
                                "where its episodes came from")
                continue
            columns(rel, {c: table[c].to_pylist() for c in ("episode_source", "provenance") if c in table.column_names})
        return out

    def _units(self, info: Mapping[str, Any], feats: Mapping[str, Any], given: str | None,
               problems: list[str]) -> tuple[str, str]:
        """The unit the numbers are in. Every stream's unit must be explicit and supported: stated on its feature
        (``unit`` or ``units``), by ``info.json`` for all of them, or by the caller. A value that is not a supported
        unit is refused with the stream and the value named, never dropped or defaulted. Nothing is assumed."""
        top = [(f"meta/info.json {k}", info[k]) for k in ("unit", "units") if k in info]
        per: dict[str, str | None] = {}
        bad = False
        for name in ("action", "observation.state"):
            f = feats.get(name)
            own = [(f"{name} {k}", f[k]) for k in ("unit", "units") if isinstance(f, dict) and k in f]
            found = set()
            for where, v in [*own, *top]:
                u = _unit_from(v)
                if u is None:
                    problems.append(f"{where} {v!r} is not a supported unit (expected radians or degrees, "
                                    f"spelled {sorted(UNIT_NAMES)})")
                    bad = True
                else:
                    found.add(u)
            if len(found) > 1:
                problems.append(f"{name}: the dataset's metadata names different units: {sorted(found)}")
                bad = True
            per[name] = next(iter(found)) if len(found) == 1 else None
        if bad:
            return "unknown", "invalid"
        stated = {v for v in per.values() if v is not None}
        if len(stated) > 1:
            problems.append("the dataset's metadata names different units for action and observation.state: "
                            + ", ".join(f"{k} {v}" for k, v in per.items()))
            return "unknown", "conflict"
        if given:
            if stated and given != "raw" and given not in stated:
                problems.append(f"metadata says {next(iter(stated))} but units={given!r} was given")
            return given, "stated by the importer"
        missing = [k for k, v in per.items() if v is None]
        if missing:
            problems.append(f"the dataset does not state its joint unit for {' and '.join(missing)} and none is "
                            "assumed: pass units='radians', 'degrees' or 'raw' (--units); the values in the data are "
                            "checked against that after")
            return "unknown", "unknown"
        return next(iter(stated)), "stated in the dataset's metadata"

    # ---- setup

    def _joint_names(self, feats: Mapping[str, Any], given: list[str] | None, problems: list[str]) -> tuple[str, ...]:
        a = _names(feats.get("action", {})) if isinstance(feats.get("action"), dict) else None
        s = _names(feats.get("observation.state", {})) if isinstance(feats.get("observation.state"), dict) else None
        if a is not None and s is not None and a != s:
            problems.append(f"joint order differs: action {a} and observation.state {s}")
        names = given if given is not None else (a if a is not None else s)
        if names is None:
            problems.append("no joint names in action or observation.state: give them (--joints)")
            return ()
        if given is not None:
            for what, found in (("action", a), ("observation.state", s)):
                if found is not None and found != list(given):
                    problems.append(f"given joints {list(given)} differ from the dataset's {what} names {found}")
        if len(set(names)) != len(names) or any("/" in n or not n for n in names):
            problems.append(f"joint names must be unique and bare, got {names}")
        for what in ("action", "observation.state"):
            shape = (feats.get(what) or {}).get("shape")
            if shape is not None and list(shape) != [len(names)]:
                problems.append(f"{what} shape {shape} does not match {len(names)} joints")
        return tuple(names)

    def _tasks(self) -> dict[int, str]:
        out: dict[int, str] = {}
        with contextlib.suppress(Exception):  # tasks are a label only: a bad file leaves episodes with no task text
            if "meta/tasks.parquet" in self._blobs:
                import pyarrow as pa
                import pyarrow.parquet as pq

                for row in pq.read_table(pa.BufferReader(self._blobs["meta/tasks.parquet"])).to_pylist():
                    text = row.get("task") or row.get("__index_level_0__")
                    if isinstance(text, str) and isinstance(row.get("task_index"), int):
                        out[row["task_index"]] = text
            elif "meta/tasks.jsonl" in self._blobs:
                for line in self._blobs["meta/tasks.jsonl"].decode("utf-8").splitlines():
                    d = json.loads(line)
                    if isinstance(d.get("task"), str) and isinstance(d.get("task_index"), int):
                        out[d["task_index"]] = d["task"]
        return out

    # ---- the data

    def _read(self) -> tuple[list[tuple[int, Any, Any, Any, str]], dict[int, str]]:
        """Every episode that passes, and the reason for each that does not. Cached."""
        if self._scan is not None:
            return self._scan
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        n = len(self.joints)
        good: list[tuple[int, Any, Any, Any, str]] = []
        bad: dict[int, str] = {}
        seen: dict[int, str] = {}
        file_problems: list[str] = []
        for path in self.files:
            rel = str(path.relative_to(self.root))
            try:
                table = pq.read_table(pa.BufferReader(self._blobs[rel]))
            except Exception as e:  # noqa: BLE001 - a broken file is a refusal, whatever the library says
                file_problems.append(f"{rel}: cannot be read as parquet ({type(e).__name__})")
                continue
            missing = [c for c in ("episode_index", "timestamp", "action", "observation.state")
                       if c not in table.column_names]
            if missing:
                file_problems.append(f"{rel}: missing columns {missing}")
                continue
            local: list[str] = []
            state = _matrix(table["observation.state"], n, f"{rel}: observation.state", local)
            action = _matrix(table["action"], n, f"{rel}: action", local)
            ts_col, ep_col = table["timestamp"], table["episode_index"]
            if ts_col.null_count or ep_col.null_count:
                local.append(f"{rel}: missing timestamps or episode indexes")
            if local:
                file_problems.extend(local)
                continue
            ts = ts_col.to_numpy().astype(np.float64)
            eps = ep_col.to_numpy().astype(np.int64)
            if len(eps) == 0:
                continue
            cuts = np.flatnonzero(np.diff(eps)) + 1
            starts = np.concatenate(([0], cuts))
            ends = np.concatenate((cuts, [len(eps)]))
            ids = eps[starts]
            if len(set(ids.tolist())) != len(ids):
                file_problems.append(f"{rel}: rows of one episode are not in one run")
                continue
            tix = table["task_index"].to_numpy() if "task_index" in table.column_names and not table[
                "task_index"].null_count else None
            for ep_id, a, b in zip(ids.tolist(), starts.tolist(), ends.tolist()):
                if ep_id in seen:
                    bad[ep_id] = f"episode index also in {seen[ep_id]}"
                    continue
                seen[ep_id] = rel
                t, s, ac = ts[a:b], state[a:b], action[a:b]
                why = None
                if b - a < 2:
                    why = f"{b - a} frame(s): at least two are needed"
                elif not np.isfinite(t).all():
                    why = "non-finite timestamp"
                elif not (np.isfinite(s).all() and np.isfinite(ac).all()):
                    why = "NaN or infinite value in observation.state or action"
                elif not (np.diff(t) > 0).all():
                    why = f"timestamps do not increase (first problem at frame {int(np.flatnonzero(np.diff(t) <= 0)[0]) + 1})"
                elif not (np.diff(np.rint((t - t[0]) * 1e9)) > 0).all():
                    k = int(np.flatnonzero(np.diff(np.rint((t - t[0]) * 1e9)) <= 0)[0]) + 1
                    why = f"timestamps do not increase after rounding to nanoseconds (first problem at frame {k})"
                if why:
                    bad[ep_id] = why
                    continue
                task = self.tasks.get(int(tix[a]), "") if tix is not None else ""
                self._max_abs = max(self._max_abs, float(np.abs(s).max()), float(np.abs(ac).max()))
                good.append((ep_id, t - t[0], s, ac, task))
        if file_problems:
            raise ImportRefused(file_problems)
        good = [g for g in good if g[0] not in bad]  # an index in two files: which copy is real is not known
        good.sort(key=lambda g: g[0])
        self._scan = (good, bad)
        return self._scan

    def resolved_units(self) -> tuple[str, str]:
        """(units, basis) the values are stored in after any conversion. Never assumed: the unit was stated by the
        dataset or the caller (the constructor refuses otherwise)."""
        self._read()
        return {"radians": "radians", "degrees": "radians", "raw": "unknown"}[self.units], (
            self.units_basis + ("; converted from degrees" if self.units == "degrees" else
                                "; kept as the dataset has them" if self.units == "raw" else ""))

    def warnings(self) -> list[str]:
        """Things that look wrong but are not refused. A plausibility check can warn or suggest, never decide."""
        self._read()
        out = []
        if self.recorded_rates is not None and self.recorded_rates != [self.fps]:
            out.append(f"meta/info.json says the episodes were recorded at {self.recorded_rates} Hz and exported at "
                       f"{self.fps:g} fps: the sessions state {self.fps:g} Hz, with frame times as the dataset has them "
                       "(recorded_rates_hz is kept in the provenance)")
        if self.units == "radians" and self._max_abs > RADIAN_LIMIT:
            out.append(f"units are radians but values reach {self._max_abs:.1f}: a full turn is 6.28, so these may be "
                       "degrees or a -100..100 scale (check, and pass --units degrees or raw if so)")
        return out

    def refused(self) -> dict[int, str]:
        """Episode index -> why it cannot be imported."""
        return dict(self._read()[1])

    def provenance(self) -> dict[str, Any]:
        """Everything recorded about where the data came from, for the session's ``source_import`` event."""
        _, bad = self._read()
        units, basis = self.resolved_units()
        return {"provenance": f"{self.origin}@{self.revision}", "origin": self.origin, "revision": self.revision,
                "license": self.license, "license_stated": _jsonable(self.license_stated),
                "license_source": self.license_source,
                "license_readme": self.license_readme, "license_info": self.license_info,
                "license_conflict": self.license_conflict, "source": self.source, "source_basis": self.source_basis,
                "warnings": self.warnings(), "importer": "lerobot_import",
                "format": self.info.get("codebase_version"), "fps": self.fps, "robot_type": self.info.get("robot_type"),
                "recorded_rates_hz": self.recorded_rates,
                "action_stated": self.action_stated or "not stated (the action is recorded as commanded)",
                "units": units, "units_basis": basis, "joints": list(self.joints), "files": self.file_hashes,
                "not_imported": {"video_or_image_features": self.video_keys,
                                 "why": "no video decoder in this build: joint states and actions only"},
                "dataset_episodes": self.info.get("total_episodes"),
                "refused_episodes": {str(k): v for k, v in sorted(bad.items())}}

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        if limit <= 0:
            return
        import numpy as np

        good, bad = self._read()
        if bad and not self.skip_bad:
            raise ImportRefused([f"episode {k}: {v}" for k, v in sorted(bad.items())])
        scale = math.pi / 180.0 if self.units == "degrees" else 1.0
        names = tuple(f"{self.role}/{j}" for j in self.joints)
        key = f"{self.role}/joint_states"
        rights = {"license": self.license or "unknown", "origin": self.origin, "revision": self.revision}
        if self.license_conflict:
            rights["restrictions"] = "license_conflict"
        for ep_id, t, s, a, task in good[:limit]:
            ns = np.rint(t * 1e9).astype(np.int64)  # strictly rising: _read checked it after this same rounding
            frames = tuple(SourceFrame(time_ns=int(ns[i]), observations={key: s[i] * scale},
                                       control_source=self.control_source,
                                       action=tuple(float(x) for x in a[i] * scale)) for i in range(len(ns)))
            yield SourceEpisode(source=self.source, frames=frames, action_names=names, task=task,
                                rights={**rights, "source_episode": str(ep_id)})

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["LeRobotImport"]:
        from rplat.adapters.data_source._lerobot_fixture import write_dataset

        root = write_dataset(Path(workdir) / "lerobot_fixture", episodes=3, frames=8)
        yield cls(root)
