"""Split the suite for CI: timing tests run alone, the rest run in parallel shards.

A test module is a timing module when it sits under ``tests/station`` or its source names a clock, a
latency figure or a real sleep (see ``TIMING_WORDS``). Those tests are marked ``timing`` and CI runs them in serial
jobs of their own, so no other test shares their runner. Everything else is ``not timing`` and CI splits
it with ``--shard K/N`` (each module lands in exactly one shard, picked from a hash of its path) and runs
each shard with pytest-xdist. The selection errs toward serial: a module that merely mentions a clock
runs alone, which costs a little time and never a flaky timing.

Timing tests are split by test, not by module, and by how long each takes (CHI-1003): three tests take 230 to
400 s each, so a module hash put two of them in one shard. ``timing_durations.json`` holds every timing test that
took a second or more on CI; any other test counts ``DEFAULT_S``. The longest goes first, each into the shard with
the least so far (ties to the lowest shard, then by node id), so every job computes the same split. The loop and
stop budget tests (``perf_retry.MARKS``) all go in timing-1 first: a slow runner fails them, and one runner's class
should decide them, not the slowest of three (CHI-1021). Refresh the
file from a CI run's timing junit files with ``python tests/ci_shards.py durations junit-timing-*.xml``.
"""

from __future__ import annotations

import json
import math
import re
import sys
import zlib
from pathlib import Path

import perf_retry
import pytest

TESTS = Path(__file__).resolve().parent
DURATIONS = TESTS / "timing_durations.json"
DEFAULT_S = 0.1  # a timing test not in the file: most take a few milliseconds
LISTED_S = 1.0  # the file lists the tests at or over this
TIMING_DIRS = ("station",)
TIMING_WORDS = re.compile(r"perf|jitter|latency|p9[59]|monotonic|sleep\(")


def _rel(path: Path) -> Path:
    try:
        return path.resolve().relative_to(TESTS)
    except ValueError:
        raise pytest.UsageError(f"test module outside {TESTS} cannot be placed in a CI shard: {path}") from None


def is_timing_module(path: Path) -> bool:
    rel = _rel(path)
    if rel.parts and rel.parts[0] in TIMING_DIRS:
        return True
    if TIMING_WORDS.search(rel.name):
        return True
    return bool(TIMING_WORDS.search(path.read_text(encoding="utf-8")))


def parse_shard(value: str) -> tuple[int, int]:
    """``"K/N"`` with 1 <= K <= N. Anything else is refused with the reason."""
    m = re.fullmatch(r"([0-9]+)/([0-9]+)", value or "")
    if not m:
        raise pytest.UsageError(f"--shard must look like K/N, got {value!r}")
    k, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 1 <= k <= n:
        raise pytest.UsageError(f"--shard K/N needs 1 <= K <= N, got {value!r}")
    return k, n


def shard_of(path: Path, n: int) -> int:
    """1-based shard for a test module. Stable across machines: hashes the path relative to tests/."""
    rel = _rel(path).as_posix()
    return zlib.crc32(rel.encode()) % n + 1


def load_durations(path: Path = DURATIONS) -> dict[str, float]:
    """Seconds by node id. A file that is missing, unreadable or holds anything but finite positive numbers is
    refused: a split from a guess would go unseen."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise pytest.UsageError(f"timing durations unreadable: {path}: {e}") from None
    if not isinstance(data, dict) or not data:
        raise pytest.UsageError(f"timing durations must be a non-empty mapping of node id to seconds: {path}")
    for k, v in data.items():
        if not (isinstance(k, str) and "::" in k and isinstance(v, (int, float)) and not isinstance(v, bool)
                and math.isfinite(v) and v > 0):
            raise pytest.UsageError(f"timing durations: bad entry {k!r}: {v!r} in {path}")
    return {k: float(v) for k, v in data.items()}


def pack(nodeids: list[str], n: int, durations: dict[str, float], pinned: set[str] = frozenset()) -> dict[str, int]:
    """1-based shard per node id: ``pinned`` all in shard 1, then the rest longest first, each into the shard with
    the least time so far."""
    load = [0.0] * n
    out: dict[str, int] = {}
    for nid in sorted(set(nodeids) & set(pinned)):
        load[0] += durations.get(nid, DEFAULT_S)
        out[nid] = 1
    for nid in sorted(set(nodeids) - set(pinned), key=lambda x: (-durations.get(x, DEFAULT_S), x)):
        k = min(range(n), key=lambda i: (load[i], i))
        load[k] += durations.get(nid, DEFAULT_S)
        out[nid] = k + 1
    return out


def pytest_addoption(parser):
    parser.addoption("--shard", default=None, metavar="K/N",
                     help="run only the test modules in shard K of N (CI splits the suite this way)")


def pytest_configure(config):
    config.addinivalue_line("markers", "timing: asserts on wall time; CI runs these alone, never in parallel")
    value = config.getoption("--shard")
    config._rplat_shard = None if value is None else parse_shard(value)


@pytest.hookimpl(tryfirst=True)  # mark first, so -m timing sees the marker
def pytest_collection_modifyitems(config, items):
    cache: dict[Path, bool] = {}
    for item in items:
        path = Path(item.fspath)
        if path not in cache:
            cache[path] = is_timing_module(path)
        if cache[path]:
            item.add_marker(pytest.mark.timing)
    shard = config._rplat_shard
    if shard is None:
        return
    k, n = shard
    timing = [i for i in items if cache[Path(i.fspath)]]
    # the loop and stop budget tests all in one shard: one runner's speed decides them, not the slowest of three
    budget = {i.nodeid for i in timing if any(i.get_closest_marker(m) is not None for m in perf_retry.MARKS)}
    packed = pack([i.nodeid for i in timing], n, load_durations(), budget)
    keep, drop = [], []
    for item in items:
        mine = packed[item.nodeid] if cache[Path(item.fspath)] else shard_of(Path(item.fspath), n)
        (keep if mine == k else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep


def durations_from_junit(paths: list[Path]) -> dict[str, float]:
    """Every testcase at or over ``LISTED_S`` in these junit files, by node id, rounded to 0.1 s."""
    import xml.etree.ElementTree as ET

    import fresh_retry

    out: dict[str, float] = {}
    for p in paths:
        for tc in ET.parse(p).getroot().iter("testcase"):
            t = float(tc.get("time") or 0)
            if t >= LISTED_S:
                out[fresh_retry.nodeid(tc.get("classname", ""), tc.get("name", ""))] = round(t, 1)
    return dict(sorted(out.items()))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "durations":
        sys.exit("usage: python tests/ci_shards.py durations JUNIT_XML [JUNIT_XML ...]")
    print(json.dumps(durations_from_junit([Path(a) for a in sys.argv[2:]]), indent=1))
