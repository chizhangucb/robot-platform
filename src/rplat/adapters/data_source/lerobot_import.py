"""LeRobot dataset import: a dataset on disk or on the Hugging Face hub, read as source episodes with rights.

What is read. ``meta/info.json`` (format v2.0, v2.1 or v3.0), the ``data/**/*.parquet`` frame tables, the task names
(``meta/tasks.*``) and the licence (``README.md`` front matter, then ``info.json``). Only data files are ever fetched
or opened: no video, no Python or other code from the dataset, and nothing is executed. Videos are listed as not
imported (decoding them needs a codec this build does not ship), so an import is joint states and actions only.

What is refused, all of it before one episode is yielded (``ImportRefused`` lists every reason):

- an unknown format, a missing ``action``, ``observation.state``, ``timestamp`` or ``episode_index`` column, no joint
  names (unless given), action and state names or widths that differ, a row whose width differs from the names;
- an ``action`` or ``observation.state`` feature stating an ``fps`` that is not ``info.json``'s, and a
  ``recorded_rates_hz``, ``recorded_hz`` or ``action_source`` (what an rplat export states) that cannot be read,
  that disagree, or recorded rates other than ``fps`` with no capture times or no per-episode rate to state them by;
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

Rate and action. A dataset's sessions state ``info.json``'s ``fps`` as their rate (``nominal_hz``), exactly as
given, and keep every frame's ``timestamp``. An rplat export says more, and is read for it: each episode's
``recorded_hz`` (its per-episode file: the v3 episodes table, or ``meta/episodes.jsonl``; and ``rplat_export.json``),
``recorded_rates_hz`` (all of them, in ``info.json``; a near rate ``--fps`` took, CHI-1025), its real capture times
(``capture_time_ns`` in the frame tables of a GR00T export, ``time_ns`` in the side table ``meta/rplat_frames.parquet``
of a LeRobot one, where ``timestamp`` is only ``frame_index / fps``) and ``action_source`` (``applied``, or
``commanded`` for a LeRobot import it carried on, CHI-1006). When it states ``recorded_hz``, each session states its
episode's recorded rate and keeps the capture times, so a 29.97 Hz recording exported at ``--fps 30`` comes back
29.97 Hz with its own times, and its next export needs ``--fps 30`` again. Timing is never invented: recorded rates
other than ``fps`` with no capture times, or with no per-episode rate, refuse the import. The ``action`` column is
always recorded as the commanded action: an export of these sessions labels it so.

rplat timing data is used only when verified (round 2, coordinator decision). A dataset that carries any (the side
table, a ``capture_time_ns`` column, ``recorded_hz`` or ``recorded_rates_hz`` anywhere) is imported only when
``rplat_export.json`` is there and every file it lists that carries timing or rates matches its sha256, each episode
index names the same rplat episode in the manifest, the per-episode file and every side-table row, every (episode,
frame) of the data has exactly one capture time and nothing else is there, the times strictly rise, and each
episode's ``recorded_hz`` is within ``RATE_TOLERANCE`` (the export's 0.2 percent) of its capture-time spacing.
Anything else, recorded rates stripped while capture times remain and a missing manifest included, refuses the
import by name: it is never imported as a plain dataset. A dataset with none of it is plain, as before.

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
                       r"meta/rplat_frames\.parquet|"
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
#: an rplat LeRobot export's side table (``rplat.data.export.lerobot_v3.FRAMES_TABLE``): each frame's real capture
#: time (``time_ns``), where the data's ``timestamp`` is ``frame_index / fps``
FRAMES_SIDE_TABLE = "meta/rplat_frames.parquet"
#: the frame table column a GR00T export keeps each frame's real capture time in
CAPTURE_COLUMN = "capture_time_ns"
#: parquet is decoded on the calling thread. With Arrow's thread pool, a process that exits soon after a read (an
#: import refused in the constructor) can hang for ever in the pool's shutdown at exit (``ThreadPool::Shutdown`` under
#: ``Py_Exit``, pyarrow 26; 10 of 40 refused CLI imports on the E1 round 2 head before this)
THREADS = False
#: said after every refusal of rplat timing data that cannot be verified (round 2, coordinator decision)
UNVERIFIED = ("rplat timing data is used only when it is verified against the export it came from, and is never "
              "dropped for the plain timestamp")


@dataclass(frozen=True)
class _ExportTiming:
    """What an rplat export's manifest says about each episode it wrote, once the files that carry its timing match
    the manifest's sha256: episode index -> (rplat episode id, segment, frames), and the arms of every frame."""
    episodes: dict[int, tuple[str, int, int]]
    arms: tuple[str, ...]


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
        self.episode_rates = self._episode_rates(problems)
        self.rplat_timing = self._timing_markers()
        self._export: _ExportTiming | None = self._verify_export(problems) if self.rplat_timing else None
        if problems:
            raise ImportRefused(problems)
        self.video_keys = sorted(k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") in
                                 ("video", "image"))
        rel = [info_rel, *(str(p.relative_to(self.root)) for p in [*self.files, *self.episode_tables])]
        for extra in ("README.md", "meta/tasks.parquet", "meta/tasks.jsonl", EXPORT_MANIFEST, EPISODES_JSONL,
                      FRAMES_SIDE_TABLE):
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
        self._scan: tuple[list[tuple[int, Any, Any, Any, str, float]], dict[int, str]] | None = None
        self.frame_times = "timestamp"  # where each session's frame times come from (set by _read)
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

    def _episode_rates(self, problems: list[str]) -> dict[int, float] | None:
        """Each episode's recorded rate, by episode index, when the dataset states one (an rplat export's
        ``recorded_hz``, CHI-1025), from every place that says it: ``meta/episodes.jsonl``, the ``meta/episodes``
        tables and ``rplat_export.json``. None when none does. Every value must be a rate above 0, every place must
        agree, and ``info.json``'s ``recorded_rates_hz`` must be exactly the rates they name. Recorded rates other
        than ``fps`` with no per-episode rate refuse the import: the sessions would state a rate their frames were
        not recorded at, and which episode was recorded at which is not known."""
        found: dict[int, float] = {}
        where: dict[int, str] = {}

        def add(rel: str, rows: list[Mapping[str, Any]]) -> None:
            stated = [r for r in rows if "recorded_hz" in r]
            if not stated:
                return
            for r in rows:
                k, hz = r.get("episode_index"), r.get("recorded_hz")
                if (isinstance(k, bool) or not isinstance(k, int) or isinstance(hz, bool)
                        or not isinstance(hz, (int, float)) or not math.isfinite(hz) or hz <= 0):
                    problems.append(f"{rel}: episode {k!r} states recorded_hz {hz!r}, not a rate above 0")
                    continue
                if k in found and found[k] != float(hz):
                    problems.append(f"episode {k}: {where[k]} says recorded_hz {found[k]:g}, {rel} says {hz:g}")
                    continue
                found[k], where[k] = float(hz), rel

        if self.episode_lines is not None:
            with contextlib.suppress(ImportRefused, OSError, ValueError):  # unreadable: _source_markers refuses it
                add(self.episode_lines, [json.loads(x) for x in self._blob(self.episode_lines).decode("utf-8")
                                         .splitlines() if x.strip()])
        for path in self.episode_tables:
            rel = str(path.relative_to(self.root))
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                table = pq.read_table(pa.BufferReader(self._blob(rel)), use_threads=THREADS)
            except Exception:  # noqa: BLE001 - unreadable: _source_markers refuses it
                continue
            if "recorded_hz" in table.column_names:
                if "episode_index" not in table.column_names:
                    problems.append(f"{rel} states recorded_hz with no episode_index: which episode is which is not "
                                    "known")
                    continue
                add(rel, [{"episode_index": k, "recorded_hz": hz} for k, hz in
                          zip(table["episode_index"].to_pylist(), table["recorded_hz"].to_pylist())])
        if EXPORT_MANIFEST in self._blobs:
            with contextlib.suppress(ValueError, KeyError, TypeError):  # unreadable: _source_markers refuses it
                eps = json.loads(self._blobs[EXPORT_MANIFEST])["episodes"]
                add(EXPORT_MANIFEST, [e for e in eps if isinstance(e, dict)])
        rates = self.recorded_rates
        if not found:
            if rates is not None and rates != [self.fps]:
                problems.append(f"meta/info.json says the episodes were recorded at {rates} Hz and exported at "
                                f"{self.fps:g} fps, but no per-episode file states each episode's recorded_hz: the "
                                "sessions would state a rate their frames were not recorded at")
            return None
        if rates is not None and rates != sorted(set(found.values())):
            problems.append(f"meta/info.json recorded_rates_hz {rates} is not the episodes' recorded_hz "
                            f"{sorted(set(found.values()))}")
        return found

    def _manifest(self) -> Any:
        """``rplat_export.json`` parsed, or None when it is not there or cannot be read."""
        if not ((self.root / EXPORT_MANIFEST).is_file() or (self.root / EXPORT_MANIFEST).is_symlink()):
            return None
        try:
            return json.loads(self._blob(EXPORT_MANIFEST))
        except (ImportRefused, OSError, ValueError):  # a link or bad JSON: _source_markers names it
            return None

    def _timing_markers(self) -> list[str]:
        """Where the dataset carries rplat timing data, or [] for none (a plain third-party dataset): the side table
        ``meta/rplat_frames.parquet``, a ``capture_time_ns`` column in any frame table, or ``recorded_hz`` /
        ``recorded_rates_hz`` anywhere (``info.json``, a per-episode file, ``rplat_export.json``)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        out = []
        if (self.root / FRAMES_SIDE_TABLE).is_file() or (self.root / FRAMES_SIDE_TABLE).is_symlink():
            out.append(FRAMES_SIDE_TABLE)
        for path in self.files:
            rel = str(path.relative_to(self.root))
            with contextlib.suppress(Exception):  # unreadable: _read refuses it
                if CAPTURE_COLUMN in pq.ParquetFile(pa.BufferReader(self._blob(rel))).schema_arrow.names:
                    out.append(f"{CAPTURE_COLUMN} in {rel}")
        if "recorded_rates_hz" in self.info:
            out.append("recorded_rates_hz in meta/info.json")
        if self.episode_rates is not None:
            out.append("recorded_hz in a per-episode file")
        m = self._manifest()
        if isinstance(m, dict) and ("recorded_rates_hz" in m or any(
                isinstance(e, dict) and "recorded_hz" in e for e in (m.get("episodes") or []
                                                                     if isinstance(m.get("episodes"), list) else []))):
            out.append(f"recorded rates in {EXPORT_MANIFEST}")
        return out

    def _verify_export(self, problems: list[str]) -> _ExportTiming | None:
        """Round 2 (coordinator decision): the dataset carries rplat timing data, so it is used only when verified,
        and an import that cannot verify it is refused by name, never imported as a plain dataset. Checked here:
        ``rplat_export.json`` is there and lists every file that carries timing or rates (``meta/info.json``, the
        frame tables, the per-episode files, the side table) with the sha256 of the bytes read; every episode states
        its ``recorded_hz`` (rates stripped while capture times remain are refused); and each episode index names one
        rplat episode, the same in the manifest and in the per-episode file. ``_read`` checks the frames: every
        (episode, frame) of the data covered once by a capture time, nothing else, times strictly rising, and
        each episode's ``recorded_hz`` within ``RATE_TOLERANCE`` of its capture-time spacing."""
        def no(why: str) -> None:
            problems.append(f"{why}: {UNVERIFIED}")

        where = ", ".join(self.rplat_timing)
        m = self._manifest()
        if m is None:
            no(f"{EXPORT_MANIFEST} is missing or cannot be read, and the dataset carries rplat timing data ({where})")
            return None
        files, eps, arms = (m.get(k) if isinstance(m, dict) else None for k in ("files", "episodes", "arms"))
        if not (isinstance(files, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())):
            no(f"{EXPORT_MANIFEST} has no files map of sha256 digests to check the timing data ({where}) against")
            return None
        n_problems = len(problems)
        carriers = ["meta/info.json", *(str(p.relative_to(self.root)) for p in [*self.files, *self.episode_tables])]
        carriers += [r for r in (EPISODES_JSONL, FRAMES_SIDE_TABLE) if (self.root / r).is_file()
                     or (self.root / r).is_symlink()]
        for rel in sorted(set(carriers)):
            try:
                got = hashlib.sha256(self._blob(rel)).hexdigest()
            except ImportRefused as e:
                problems += e.reasons
                continue
            if rel not in files:
                no(f"{rel} carries timing or rates, and {EXPORT_MANIFEST} does not list it")
            elif files[rel] != got:
                no(f"{rel}: its sha256 is not the one {EXPORT_MANIFEST} lists (changed after the export)")
        for rel in sorted(files):
            if rel not in carriers and (rel in ("meta/info.json", EPISODES_JSONL, FRAMES_SIDE_TABLE) or (
                    rel.startswith(("data/", f"{EPISODES_DIR}/")) and rel.endswith(".parquet"))):
                no(f"{rel} is listed in {EXPORT_MANIFEST} and carries timing or rates, but is not in the dataset")
        if self.episode_rates is None:
            no(f"no episode states its recorded_hz, and the dataset carries rplat timing data ({where}): recorded "
               "rates stripped while capture times remain")
        elif "recorded_rates_hz" not in self.info:
            no("meta/info.json states no recorded_rates_hz, and the episodes state their recorded_hz")
        elif m.get("recorded_rates_hz") != self.recorded_rates:
            no(f"{EXPORT_MANIFEST} recorded_rates_hz {m.get('recorded_rates_hz')!r} is not meta/info.json's "
               f"{self.recorded_rates}")
        if not (isinstance(arms, list) and arms and all(isinstance(a, str) and a for a in arms)
                and len(set(arms)) == len(arms)):
            no(f"{EXPORT_MANIFEST} names no arms for the side table's rows to be checked against")
        stated: dict[int, tuple[str, int, int]] = {}
        if not isinstance(eps, list) or not eps:
            no(f"{EXPORT_MANIFEST} lists no episodes")
        else:
            for e in eps:
                k, eid, seg, n = (e.get(x) if isinstance(e, dict) else None
                                  for x in ("episode_index", "episode_id", "segment", "frames"))
                if not (type(k) is int and isinstance(eid, str) and eid and type(seg) is int and type(n) is int
                        and k not in stated):
                    no(f"{EXPORT_MANIFEST}: episode entry {e!r} has no single episode_index, episode_id, segment "
                       "and frames")
                    continue
                stated[k] = (eid, seg, n)
            if stated and sorted(stated) != list(range(len(stated))):
                no(f"{EXPORT_MANIFEST} episode indexes {sorted(stated)} are not 0 to {len(stated) - 1}")
        if self.episode_rates is not None and stated and sorted(self.episode_rates) != sorted(stated):
            no(f"the episodes stating recorded_hz {sorted(self.episode_rates)} are not {EXPORT_MANIFEST}'s "
               f"{sorted(stated)}")
        named = 0
        want = {k: v[0] for k, v in stated.items()}
        for rel, ids in self._episode_ids(problems):
            named += 1
            bad = sorted(k for k in set(ids) | set(want) if ids.get(k) != want.get(k))
            if bad:
                no(f"{rel}: episode {bad[0]} names rplat episode {ids.get(bad[0])!r}, {EXPORT_MANIFEST} "
                   f"{want.get(bad[0])!r}")
        if not named:
            no(f"no per-episode file ({EPISODES_DIR} rplat_episode_id, {EPISODES_JSONL} episode_id) names each "
               "episode's rplat episode")
        if len(problems) != n_problems:
            return None
        return _ExportTiming(stated, tuple(arms))

    def _episode_ids(self, problems: list[str]) -> list[tuple[str, dict[int, str]]]:
        """(file, episode index -> rplat episode id) for every per-episode file that names them: the ``meta/episodes``
        tables' ``rplat_episode_id`` (LeRobot), ``meta/episodes.jsonl``'s ``episode_id`` (GR00T)."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        out: list[tuple[str, dict[int, str]]] = []

        def take(rel: str, rows: list[tuple[Any, Any]]) -> None:
            ids: dict[int, str] = {}
            for k, eid in rows:
                if type(k) is not int or not isinstance(eid, str) or not eid or k in ids:
                    problems.append(f"{rel}: episode {k!r} names rplat episode {eid!r}, not one id per episode index: "
                                    f"{UNVERIFIED}")
                    return
                ids[k] = eid
            out.append((rel, ids))

        tables = {}
        for path in self.episode_tables:
            rel = str(path.relative_to(self.root))
            with contextlib.suppress(Exception):  # unreadable: _source_markers refuses it
                t = pq.read_table(pa.BufferReader(self._blob(rel)), use_threads=THREADS)
                if "rplat_episode_id" in t.column_names and "episode_index" in t.column_names:
                    tables[rel] = list(zip(t["episode_index"].to_pylist(), t["rplat_episode_id"].to_pylist()))
        if tables:  # one episodes table may hold some episodes and the next the rest
            take(", ".join(sorted(tables)), [r for rows in tables.values() for r in rows])
        if self.episode_lines is not None:
            with contextlib.suppress(ImportRefused, OSError, ValueError):  # unreadable: _source_markers refuses it
                rows = [json.loads(x) for x in self._blob(self.episode_lines).decode("utf-8").splitlines() if x.strip()]
                if all(isinstance(r, dict) for r in rows) and any("episode_id" in r for r in rows):
                    take(self.episode_lines, [(r.get("episode_index"), r.get("episode_id")) for r in rows])
        return out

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

                table = pq.read_table(pa.BufferReader(self._blob(rel)), use_threads=THREADS)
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

                for row in pq.read_table(pa.BufferReader(self._blobs["meta/tasks.parquet"]), use_threads=THREADS).to_pylist():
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

    def _side_times(self, problems: list[str]) -> dict[int, Any] | None:
        """Each episode's capture times from an rplat LeRobot export's verified side table, or None when there is no
        side table. Read only when the export's timing files match its manifest (``_verify_export``). As the export
        writes it: rows for every arm the manifest names; each episode and arm's rows, in file order, have frame
        indexes exactly 0, 1, 2, ... (no duplicate, missing, extra or reordered row) and strictly rising times; every
        arm of a frame states the same time; and each row names the rplat episode and segment the manifest gives its
        episode index. An episode the manifest does not list is refused, never ignored."""
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        if FRAMES_SIDE_TABLE not in self._blobs:
            return None
        assert self._export is not None  # the side table is read only once verified
        ints, strs = ("episode_index", "frame_index", "time_ns", "segment"), ("episode_id", "arm")
        try:
            t = pq.read_table(pa.BufferReader(self._blobs[FRAMES_SIDE_TABLE]), columns=[*ints, *strs], use_threads=THREADS)
        except Exception as e:  # noqa: BLE001 - a broken file is a refusal, whatever the library says
            problems.append(f"{FRAMES_SIDE_TABLE} cannot be read for its capture times, episodes and arms "
                            f"({type(e).__name__}): {UNVERIFIED}")
            return None
        if any(t[c].null_count or not pa.types.is_integer(t[c].type) for c in ints) or any(
                t[c].null_count or not (pa.types.is_string(t[c].type) or pa.types.is_large_string(t[c].type))
                for c in strs):
            problems.append(f"{FRAMES_SIDE_TABLE} has missing episode indexes, frame indexes or capture times, or "
                            f"ones that are not whole numbers (or episode ids and arms that are not text): {UNVERIFIED}")
            return None
        ep, fi, ns, seg = (t[c].to_numpy().astype(np.int64) for c in ints)
        eid = np.array(t["episode_id"].to_pylist(), dtype=object)
        arm = np.array(t["arm"].to_pylist(), dtype=object)
        _, arm_code = np.unique(arm, return_inverse=True)
        order = np.lexsort((np.arange(len(ep)), arm_code, ep))  # by episode and arm, file order kept within
        cuts = np.flatnonzero((np.diff(ep[order]) != 0) | (np.diff(arm_code[order]) != 0)) + 1
        runs: dict[int, dict[str, Any]] = {}
        for rows in np.split(order, cuts) if len(order) else []:
            runs.setdefault(int(ep[rows[0]]), {})[str(arm[rows[0]])] = rows
        out: dict[int, Any] = {}
        arms = set(self._export.arms)
        for k in sorted(runs):
            by_arm = runs[k]
            if k not in self._export.episodes:
                problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} is not one {EXPORT_MANIFEST} lists: {UNVERIFIED}")
                continue
            want_id, want_seg, _ = self._export.episodes[k]
            if set(by_arm) != arms:
                problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} has rows for arms {sorted(by_arm)}, "
                                f"{EXPORT_MANIFEST} names {sorted(arms)}: {UNVERIFIED}")
                continue
            times = None
            for a in sorted(by_arm):
                rows = by_arm[a]
                if any(e != want_id for e in eid[rows]) or (seg[rows] != want_seg).any():
                    problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} rows name another rplat episode or segment than "
                                    f"{EXPORT_MANIFEST} ({want_id} segment {want_seg}): {UNVERIFIED}")
                    break
                if not np.array_equal(fi[rows], np.arange(len(rows))):  # rows in file order
                    problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} arm {a} frame indexes are not 0 to "
                                    f"{len(rows) - 1} once each, in order: {UNVERIFIED}")
                    break
                if not (np.diff(ns[rows]) > 0).all():
                    i = int(np.flatnonzero(np.diff(ns[rows]) <= 0)[0]) + 1
                    problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} capture times do not strictly rise (first "
                                    f"problem at frame {i}): {UNVERIFIED}")
                    break
                if times is not None and not np.array_equal(times, ns[rows]):
                    problems.append(f"{FRAMES_SIDE_TABLE}: episode {k} states two capture times for one frame: "
                                    f"{UNVERIFIED}")
                    break
                times = ns[rows]
            else:
                out[k] = times
        return out

    def _capture_problem(self, rel: str, ep_id: int, n: int, frame_index: Any, side: dict[int, Any] | None) -> str | None:
        """Why the ``n`` frames of episode ``ep_id`` in ``rel`` are not exactly the frames the verified export says
        it wrote and has a capture time for, or None."""
        import numpy as np

        assert self._export is not None
        want = self._export.episodes.get(ep_id)
        if want is None:
            return f"{rel}: episode {ep_id} is not one {EXPORT_MANIFEST} lists"
        if want[2] != n:
            return f"{rel}: episode {ep_id} has {n} frames, {EXPORT_MANIFEST} says {want[2]}"
        if not np.array_equal(frame_index, np.arange(n)):
            return f"{rel}: episode {ep_id} frame indexes are not 0 to {n - 1} in order"
        if side is not None and (ep_id not in side or len(side[ep_id]) != n):
            return f"{rel}: episode {ep_id} has {n} frames, {FRAMES_SIDE_TABLE} {len(side.get(ep_id, ()))} capture times"
        return None

    def _read(self) -> tuple[list[tuple[int, Any, Any, Any, str, float]], dict[int, str]]:
        """Every episode that passes (index, frame times in ns from its first frame, state, action, task, the rate
        its session states), and the reason for each that does not. Cached. The frame times are the dataset's
        ``timestamp``; for an rplat export that states each episode's ``recorded_hz``, they are its capture times
        (``capture_time_ns``, else the side table's ``time_ns``) and the rate is ``recorded_hz``: its ``timestamp``
        may be ``frame_index / fps``, which is not when a frame was recorded."""
        if self._scan is not None:
            return self._scan
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        from rplat.data.export.base import RATE_TOLERANCE, near_rate  # the export's own rule

        n = len(self.joints)
        good: list[tuple[int, Any, Any, Any, str, float]] = []
        bad: dict[int, str] = {}
        seen: dict[int, str] = {}
        file_problems: list[str] = []
        rates = self.episode_rates
        side = self._side_times(file_problems) if rates is not None else None
        for path in self.files:
            rel = str(path.relative_to(self.root))
            try:
                table = pq.read_table(pa.BufferReader(self._blobs[rel]), use_threads=THREADS)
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
            cap = fix = None
            if rates is not None:  # an rplat export stating its rates: its capture times, never its timestamp
                has_col = CAPTURE_COLUMN in table.column_names
                if has_col == (FRAMES_SIDE_TABLE in self._blobs):
                    file_problems.append(
                        f"{rel}: the dataset states each episode's recorded_hz, and its frames' capture times are in "
                        + (f"both its {CAPTURE_COLUMN} column and {FRAMES_SIDE_TABLE}: which is right is not known"
                           if has_col else f"neither a {CAPTURE_COLUMN} column nor {FRAMES_SIDE_TABLE}: its "
                           "timestamp is not when a frame was recorded, and no timing is invented"))
                    continue
                if ("frame_index" not in table.column_names or table["frame_index"].null_count
                        or not pa.types.is_integer(table["frame_index"].type)):
                    file_problems.append(f"{rel}: no frame_index to match each frame to its capture time by: "
                                         f"{UNVERIFIED}")
                    continue
                fix = table["frame_index"].to_numpy().astype(np.int64)
                if has_col:
                    if table[CAPTURE_COLUMN].null_count or not pa.types.is_integer(table[CAPTURE_COLUMN].type):
                        file_problems.append(f"{rel}: {CAPTURE_COLUMN} has missing capture times, or ones that are "
                                             f"not whole nanoseconds ({table[CAPTURE_COLUMN].type})")
                        continue
                    cap = table[CAPTURE_COLUMN].to_numpy().astype(np.int64)
                elif side is None:  # the side table cannot be read: its problem is named already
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
                    if rates is not None:  # verified timing covers each episode once
                        file_problems.append(f"{rel}: episode {ep_id} is also in {seen[ep_id]}: {UNVERIFIED}")
                    bad[ep_id] = f"episode index also in {seen[ep_id]}"
                    continue
                seen[ep_id] = rel
                t, s, ac = ts[a:b], state[a:b], action[a:b]
                why = None
                ns = hz = None
                if rates is not None:
                    problem = self._capture_problem(rel, ep_id, b - a, fix[a:b], side)
                    if problem:
                        file_problems.append(f"{problem}: {UNVERIFIED}")
                        continue
                    hz = rates[ep_id]
                    ns = cap[a:b] if cap is not None else side[ep_id]
                    if b - a > 1 and not (np.diff(ns) > 0).all():
                        file_problems.append(f"{rel}: episode {ep_id} capture times do not strictly rise (first problem "
                                             f"at frame {int(np.flatnonzero(np.diff(ns) <= 0)[0]) + 1}): {UNVERIFIED}")
                        continue
                    if b - a > 1 and not near_rate((b - a - 1) * 1e9 / float(ns[-1] - ns[0]), hz):
                        file_problems.append(
                            f"{rel}: episode {ep_id} states recorded_hz {hz:g}, and its capture times are "
                            f"{(b - a - 1) * 1e9 / float(ns[-1] - ns[0]):.3f} Hz apart on average, more than "
                            f"{RATE_TOLERANCE:.1%} off: {UNVERIFIED}")
                        continue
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
                rel_ns = (ns - ns[0]) if ns is not None else np.rint((t - t[0]) * 1e9).astype(np.int64)
                good.append((ep_id, rel_ns, s, ac, task, hz if hz is not None else self.fps))
        if rates is not None and not file_problems:
            missing = sorted(set(self._export.episodes) - set(seen))
            if missing:
                file_problems.append(f"episodes {missing}, which {EXPORT_MANIFEST} lists, have no frames in the "
                                     f"data: {UNVERIFIED}")
        if file_problems:
            raise ImportRefused(file_problems)
        good = [g for g in good if g[0] not in bad]  # an index in two files: which copy is real is not known
        good.sort(key=lambda g: g[0])
        if rates is not None:
            self.frame_times = CAPTURE_COLUMN if side is None else f"{FRAMES_SIDE_TABLE} time_ns"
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
        if self.units == "radians" and self._max_abs > RADIAN_LIMIT:
            out.append(f"units are radians but values reach {self._max_abs:.1f}: a full turn is 6.28, so these may be "
                       "degrees or a -100..100 scale (check, and pass --units degrees or raw if so)")
        return out

    def rates_hz(self, limit: int) -> list[float]:
        """The rate each session states, one per episode ``episodes(limit)`` yields, in the same order: the episode's
        ``recorded_hz`` when the dataset states it (an rplat export), else ``info.json``'s ``fps``."""
        return [g[5] for g in self._read()[0][:max(limit, 0)]]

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
                "session_rates_hz": sorted({g[5] for g in self._read()[0]}), "frame_times": self.frame_times,
                "action_stated": self.action_stated or "not stated (the action is recorded as commanded)",
                "units": units, "units_basis": basis, "joints": list(self.joints), "files": self.file_hashes,
                "not_imported": {"video_or_image_features": self.video_keys,
                                 "why": "no video decoder in this build: joint states and actions only"},
                "dataset_episodes": self.info.get("total_episodes"),
                "refused_episodes": {str(k): v for k, v in sorted(bad.items())}}

    def episodes(self, limit: int) -> Iterator[SourceEpisode]:
        if limit <= 0:
            return
        good, bad = self._read()
        if bad and not self.skip_bad:
            raise ImportRefused([f"episode {k}: {v}" for k, v in sorted(bad.items())])
        scale = math.pi / 180.0 if self.units == "degrees" else 1.0
        names = tuple(f"{self.role}/{j}" for j in self.joints)
        key = f"{self.role}/joint_states"
        rights = {"license": self.license or "unknown", "origin": self.origin, "revision": self.revision}
        if self.license_conflict:
            rights["restrictions"] = "license_conflict"
        for ep_id, ns, s, a, task, _ in good[:limit]:  # strictly rising: _read checked it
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
