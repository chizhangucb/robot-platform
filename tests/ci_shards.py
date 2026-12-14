"""Split the suite for CI: timing tests run alone, the rest run in parallel shards.

A test module is a timing module when it sits under ``tests/station`` or its source names a clock, a
latency figure or a real sleep (see ``TIMING_WORDS``). Those tests are marked ``timing`` and CI runs them in a serial
job of their own, so no other test shares their runner. Everything else is ``not timing`` and CI splits
it with ``--shard K/N`` (each module lands in exactly one shard, picked from a hash of its path) and runs
each shard with pytest-xdist. The selection errs toward serial: a module that merely mentions a clock
runs alone, which costs a little time and never a flaky timing.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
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
    keep, drop = [], []
    for item in items:
        (keep if shard_of(Path(item.fspath), n) == k else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep
