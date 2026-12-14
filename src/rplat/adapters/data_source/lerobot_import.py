"""LeRobot dataset import: a dataset on disk or on the Hugging Face hub, read as source episodes with rights.

What is read. ``meta/info.json`` (format v2.0, v2.1 or v3.0), the ``data/**/*.parquet`` frame tables, the task names
(``meta/tasks.*``) and the licence (``README.md`` front matter, then ``info.json``). Only data files are ever fetched
or opened: no video, no Python or other code from the dataset, and nothing is executed. Videos are listed as not
imported (decoding them needs a codec this build does not ship), so an import is joint states and actions only.

What is refused, all of it before one episode is yielded (``ImportRefused`` lists every reason):

- an unknown format, a missing ``action``, ``observation.state``, ``timestamp`` or ``episode_index`` column, no joint
  names (unless given), action and state names or widths that differ, a row whose width differs from the names;
- an episode with a NaN or infinite value, a missing value, a non-finite or non-increasing timestamp, fewer than two
  frames, rows that are not one run per episode, or an index that shows up in two files.

``skip_bad`` imports the episodes that are fine and records the refused ones (by index, with the reason) in the
provenance, instead of refusing the whole dataset. Nothing is ever repaired.

Rights. The source (hub repo and commit, or directory and a hash of its files), the licence as stated and the hash of
every file read are recorded in ``provenance()``. A missing or unclear licence (``other``, ``unknown``) is passed on
as ``unknown``; the index then never allows an export of those episodes.

Units. The platform's joint unit is the radian and the integrity gate's motion tolerances are in radians. LeRobot
does not say what its numbers are (SO-101 datasets use a -100..100 scale, others degrees or radians), so ``units`` is
``auto`` by default: values all within +-7 are taken as radians (recorded as assumed), anything larger is refused
with the options. ``radians`` and ``degrees`` (converted to radians) are the caller's word; ``raw`` keeps the numbers
untouched with the unit unknown, and the gate's radian tolerances then do not fit them (the output says so).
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
UNITS = ("auto", "radians", "degrees", "raw")
RADIAN_LIMIT = 7.0  # a joint value beyond this is not radians (a full turn is 6.28)
DEFAULT_MAX_BYTES = 200_000_000  # 200 MB
HUB = "https://huggingface.co"
REPO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
REVISION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$")
#: the only files a fetch asks for: the card, the info, the task names and the frame tables
FETCHABLE = re.compile(r"^(README\.md|meta/info\.json|meta/tasks\.(parquet|jsonl)|data/[A-Za-z0-9_.\-]+(/[A-Za-z0-9_.\-]+)*\.parquet)$")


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
    the whole fetch is refused when the data files add up to more than ``max_bytes``. No token is sent. Files are
    checked against the size and (for large files) the sha256 the hub lists. The revision is pinned to its commit."""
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
        if not any(s["rfilename"] == "meta/info.json" for s in wanted) or not any(
                s["rfilename"].startswith("data/") for s in wanted):
            raise FetchRefused(f"{repo}@{commit[:12]} does not look like a LeRobot dataset (no meta/info.json or data/)")
        total = sum(int(s.get("size") or 0) for s in wanted)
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
            want = int(s.get("size") or 0)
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
                        if n > max(want, 1) + 1024 or got + n > max_bytes:
                            tmp.unlink(missing_ok=True)
                            raise FetchRefused(f"{rel}: more bytes than the {want} the hub lists, or over the limit")
                        h.update(block)
                        f.write(block)
            if want and n != want:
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


def _front_matter_license(readme: Path) -> str | list[str] | None:
    try:
        text = readme.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    m = re.match(r"\A---\r?\n(.*?)\r?\n---", text, re.S)
    if not m:
        return None
    import yaml

    try:
        card = yaml.safe_load(m.group(1))
    except yaml.YAMLError:
        return None
    return card.get("license") if isinstance(card, dict) else None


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


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


@register("data_source", "lerobot_import")
class LeRobotImport(DataSource):
    """Imports a LeRobot dataset (v2 or v3) as joint-state and action episodes, with rights and provenance."""

    CAPABILITIES = frozenset({"actions", "rights"})

    def __init__(self, root: str | Path, *, origin: str | None = None, revision: str | None = None,
                 role: str = "follower", source: str | None = None, control_source: str = "human",
                 units: str = "auto", joints: list[str] | None = None, skip_bad: bool = False):
        if units not in UNITS:
            raise ValueError(f"units is one of {list(UNITS)}")
        self.root = Path(root)
        self.role, self.control_source, self.units, self.skip_bad = role, control_source, units, skip_bad
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise ImportRefused([f"{self.root} has no meta/info.json: not a LeRobot dataset"])
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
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
        self.joints = self._joint_names(feats, joints, problems)
        self.files = sorted(p for p in (self.root / "data").rglob("*.parquet") if p.is_file()) if (
            self.root / "data").is_dir() else []
        if not self.files:
            problems.append("no data/**/*.parquet frame tables")
        if problems:
            raise ImportRefused(problems)
        self.video_keys = sorted(k for k, v in feats.items() if isinstance(v, dict) and v.get("dtype") in
                                 ("video", "image"))
        rel = ["meta/info.json", *(str(p.relative_to(self.root)) for p in self.files)]
        for extra in ("README.md", "meta/tasks.parquet", "meta/tasks.jsonl"):
            if (self.root / extra).is_file():
                rel.append(extra)
        self.file_hashes = {r: _sha(self.root / r) for r in sorted(rel)}
        digest = hashlib.sha256(json.dumps(self.file_hashes, sort_keys=True).encode()).hexdigest()
        self.origin = origin or f"path:{self.root.resolve()}"
        self.revision = revision or f"content-sha256:{digest}"
        lic = _front_matter_license(self.root / "README.md")
        self.license_source = "readme"
        if lic is None and info.get("license") is not None:
            lic, self.license_source = info.get("license"), "info"
        if isinstance(lic, list):
            lic = lic[0] if len(lic) == 1 else None  # several licences: no single clear one
        from rplat.data.index import clean_license

        self.license_stated = lic if isinstance(lic, str) and lic.strip() else None  # "other" is stated, not clear
        self.license = clean_license(lic)
        if self.license is None:
            self.license_source = "none"
        robot = str(info.get("robot_type") or "")
        self.source = source or ("sim" if "sim" in robot.lower() or "sim" in self.origin.lower() else "real")
        self.tasks = self._tasks()
        self._scan: tuple[list[tuple[int, Any, Any, Any, str]], dict[int, str]] | None = None
        self._max_abs = 0.0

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
        pq_path, jl_path = self.root / "meta" / "tasks.parquet", self.root / "meta" / "tasks.jsonl"
        with contextlib.suppress(Exception):  # tasks are a label only: a bad file leaves episodes with no task text
            if pq_path.is_file():
                import pyarrow.parquet as pq

                for row in pq.read_table(pq_path).to_pylist():
                    text = row.get("task") or row.get("__index_level_0__")
                    if isinstance(text, str) and isinstance(row.get("task_index"), int):
                        out[row["task_index"]] = text
            elif jl_path.is_file():
                for line in jl_path.read_text(encoding="utf-8").splitlines():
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
        import pyarrow.parquet as pq

        n = len(self.joints)
        good: list[tuple[int, Any, Any, Any, str]] = []
        bad: dict[int, str] = {}
        seen: dict[int, str] = {}
        file_problems: list[str] = []
        for path in self.files:
            rel = str(path.relative_to(self.root))
            try:
                table = pq.read_table(path)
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
                if why:
                    bad[ep_id] = why
                    continue
                task = self.tasks.get(int(tix[a]), "") if tix is not None else ""
                self._max_abs = max(self._max_abs, float(np.abs(s).max()), float(np.abs(ac).max()))
                good.append((ep_id, t - t[0], s, ac, task))
        if file_problems:
            raise ImportRefused(file_problems)
        good.sort(key=lambda g: g[0])
        self._scan = (good, bad)
        return self._scan

    def resolved_units(self) -> tuple[str, str]:
        """(units, basis) the values are stored in after any conversion. ``auto`` is refused for values that are
        not plausibly radians."""
        self._read()
        if self.units == "auto":
            if self._max_abs > RADIAN_LIMIT:
                raise ImportRefused([f"values reach {self._max_abs:.1f}, which is not radians (a -100..100 scale or "
                                     "degrees?): pass --units degrees or radians if you know which, or --units raw "
                                     "to keep the numbers as they are with the unit unknown"])
            return "radians", f"assumed: every value is within +-{RADIAN_LIMIT:g}"
        return {"radians": ("radians", "stated by the importer"), "degrees": ("radians", "converted from degrees, "
                "as stated by the importer"), "raw": ("unknown", "kept as the dataset has them")}[self.units]

    def refused(self) -> dict[int, str]:
        """Episode index -> why it cannot be imported."""
        return dict(self._read()[1])

    def provenance(self) -> dict[str, Any]:
        """Everything recorded about where the data came from, for the session's ``source_import`` event."""
        _, bad = self._read()
        units, basis = self.resolved_units()
        return {"provenance": f"{self.origin}@{self.revision}", "origin": self.origin, "revision": self.revision,
                "license": self.license, "license_stated": self.license_stated, "license_source": self.license_source, "importer": "lerobot_import",
                "format": self.info.get("codebase_version"), "fps": self.fps, "robot_type": self.info.get("robot_type"),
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
        self.resolved_units()  # an auto guess that fails refuses before anything is yielded
        if bad and not self.skip_bad:
            raise ImportRefused([f"episode {k}: {v}" for k, v in sorted(bad.items())])
        scale = math.pi / 180.0 if self.units == "degrees" else 1.0
        names = tuple(f"{self.role}/{j}" for j in self.joints)
        key = f"{self.role}/joint_states"
        rights = {"license": self.license or "unknown", "origin": self.origin, "revision": self.revision}
        for ep_id, t, s, a, task in good[:limit]:
            ns = np.rint(t * 1e9).astype(np.int64)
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
