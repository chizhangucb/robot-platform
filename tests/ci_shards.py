"""Split the suite for CI: timing tests run alone, the rest run in parallel shards.

A test module is a timing module when it sits under ``tests/station`` or its source names a clock, a
latency figure or a real sleep (see ``TIMING_WORDS``). Those tests are marked ``timing`` and CI runs them in serial
jobs of their own, so no other test shares their runner. Everything else is ``not timing`` and CI splits
it with ``--shard K/N`` (each module lands in exactly one shard, packed by how long it takes, below) and runs
each shard with pytest-xdist. The selection errs toward serial: a module that merely mentions a clock
runs alone, which costs a little time and never a flaky timing.

Timing tests are split by test, not by module, and by how long each takes (CHI-1003): three tests take 230 to
400 s each, so a module hash put two of them in one shard. ``timing_durations.json`` holds every timing test that
took a second or more on CI; any other test counts ``DEFAULT_S``. The longest goes first, each into the shard with
the least so far (ties to the lowest shard, then by node id), so every job computes the same split. The loop and
stop budget tests (``perf_retry.MARKS``) all go in timing-1 first: a slow runner fails them, and one runner's class
should decide them, not the slowest of three (CHI-1021). Refresh the
file from a CI run's timing junit files with ``python tests/ci_shards.py durations junit-timing-*.xml``.

The rest is split by module the same way (CHI-1157): ``rest_durations.json`` holds every module whose tests took
``REST_LISTED_S`` or more in all on CI, any other module counts ``REST_DEFAULT_S``, and the longest goes first into
the shard with the least so far. A hash of the path put the v1 stage test (15 min on CI) and the C04 rounds in one
shard and ran it past its 25 min cap. Refresh the file with
``python tests/ci_shards.py rest-durations junit-rest-*.xml``.

Tests that take a minute or more (``SLOW``, ``SLOW_FIXTURES``) are marked ``slow`` (C13): every PR runs
``-m "not slow"`` and stays under the plan's 10 min, and .github/workflows/nightly.yml runs ``-m slow``. With
``--shard`` the slow tests and the rest are packed apart, so each selection is balanced on its own.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import perf_retry
import pytest

TESTS = Path(__file__).resolve().parent
DURATIONS = TESTS / "timing_durations.json"
DEFAULT_S = 0.1  # a timing test not in the file: most take a few milliseconds
LISTED_S = 1.0  # the file lists the tests at or over this
REST_DURATIONS = TESTS / "rest_durations.json"
REST_DEFAULT_S = 2.0  # a module not in the file: most take a second or two in all
REST_LISTED_S = 10.0  # the file lists the modules at or over this
TIMING_DIRS = ("station",)
#: Tests CI runs nightly (.github/workflows/nightly.yml), not on every pull request, so the PR suite stays under the
#: plan's 10 min (C13). Each is a module id (every test in it) or a node id (every parametrization of that test),
#: and each took a minute or more on CI. They are marked ``slow``: ``uv run pytest -m slow`` runs them alone, and a
#: plain ``uv run pytest`` runs everything, slow tests included.
SLOW = (
    "tests/e2e/test_v1.py",  # the v1 stage test, about 16 min
    "tests/station/test_collect_review_round4.py::"
    "test_a_ctrl_c_at_every_line_of_the_guarded_write_path_never_indexes_a_file_missing_data",  # 400 s
    "tests/station/test_collect_review_round5.py::"
    "test_a_stop_signal_at_every_line_of_the_armed_loop_latches_at_once_and_loses_no_applied_tick",  # 2 x 240 s
    "tests/station/test_collect_cli.py::test_live_collect_twenty_episodes_with_the_scripted_expert",  # 100 s
    "tests/web/test_rescue_live.py::"
    "test_a_person_at_the_console_rescues_a_stuck_sim_station_and_the_episode_resumes",  # 75 s
)
#: Also slow: every test of the module that uses its expensive module fixture (directly or through another fixture),
#: so the module's quick unit tests stay in the PR suite.
SLOW_FIXTURES = {
    "tests/e2e/test_v0.py": "demo",  # one `rplat demo` run, about 5 min, under the v0 stage test (11 min in all)
    "tests/improve/test_c04_round.py": "started",  # a promoted sim6 start under a round of each upper rung (21 min)
}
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


def module_id(path: Path) -> str:
    """A test module as the rest durations name it: ``tests/<path inside tests>``, the same on every machine."""
    return f"tests/{_rel(path).as_posix()}"


def _is_module_id(k: str) -> bool:
    return k.startswith("tests/") and k.endswith(".py") and "::" not in k


def load_durations(path: Path = DURATIONS, *, modules: bool = False) -> dict[str, float]:
    """Seconds by node id (by module id with ``modules``). A file that is missing, unreadable or holds anything but
    finite positive numbers is refused: a split from a guess would go unseen."""
    what = "rest durations" if modules else "timing durations"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise pytest.UsageError(f"{what} unreadable: {path}: {e}") from None
    if not isinstance(data, dict) or not data:
        raise pytest.UsageError(
            f"{what} must be a non-empty mapping of {'module' if modules else 'node'} id to seconds: {path}"
        )
    for k, v in data.items():
        if not (
            isinstance(k, str)
            and (_is_module_id(k) if modules else "::" in k)
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0
        ):
            raise pytest.UsageError(f"{what}: bad entry {k!r}: {v!r} in {path}")
    return {k: float(v) for k, v in data.items()}


def pack(
    nodeids: list[str], n: int, durations: dict[str, float], pinned: set[str] = frozenset(), default: float = DEFAULT_S
) -> dict[str, int]:
    """1-based shard per node id (or module id): ``pinned`` all in shard 1, then the rest longest first, each into
    the shard with the least time so far. One not in ``durations`` counts ``default``."""
    load = [0.0] * n
    out: dict[str, int] = {}
    for nid in sorted(set(nodeids) & set(pinned)):
        load[0] += durations.get(nid, default)
        out[nid] = 1
    for nid in sorted(set(nodeids) - set(pinned), key=lambda x: (-durations.get(x, default), x)):
        k = min(range(n), key=lambda i: (load[i], i))
        load[k] += durations.get(nid, default)
        out[nid] = k + 1
    return out


def pytest_addoption(parser):
    parser.addoption(
        "--shard",
        default=None,
        metavar="K/N",
        help="run only the test modules in shard K of N (CI splits the suite this way)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "timing: asserts on wall time; CI runs these alone, never in parallel")
    config.addinivalue_line("markers", "slow: listed in tests/ci_shards.py SLOW; CI runs these nightly, not per PR")
    value = config.getoption("--shard")
    config._rplat_shard = None if value is None else parse_shard(value)


def rest_durations(*, slow: bool) -> dict[str, float]:
    """The rest durations for one group: a module's time on CI is its slow tests' time when it has them, so for the
    tests that are not slow a ``SLOW_FIXTURES`` module counts as a module with a few quick tests."""
    d = load_durations(REST_DURATIONS, modules=True)
    return d if slow else {m: (REST_DEFAULT_S if m in SLOW_FIXTURES else s) for m, s in d.items()}


def is_slow(nodeid: str, fixtures: tuple[str, ...] = ()) -> bool:
    """Whether a test (its node id ``tests/...::name[params]`` and the fixtures it uses) is one ``SLOW`` or
    ``SLOW_FIXTURES`` names."""
    if any(nodeid == s or nodeid.startswith((s + "::", s + "[")) for s in SLOW):
        return True
    fixture = SLOW_FIXTURES.get(nodeid.split("::", 1)[0])
    return fixture is not None and fixture in fixtures


@pytest.hookimpl(tryfirst=True)  # mark first, so -m timing and -m slow see the markers
def pytest_collection_modifyitems(config, items):
    cache: dict[Path, bool] = {}
    slow: set[str] = set()
    for item in items:
        path = Path(item.fspath)
        if path not in cache:
            cache[path] = is_timing_module(path)
        if cache[path]:
            item.add_marker(pytest.mark.timing)
        nid = f"{module_id(path)}::{item.nodeid.split('::', 1)[1]}" if "::" in item.nodeid else module_id(path)
        if is_slow(nid, tuple(getattr(item, "fixturenames", ()))):
            item.add_marker(pytest.mark.slow)
            slow.add(item.nodeid)
    shard = config._rplat_shard
    if shard is None:
        return
    k, n = shard
    # slow and the rest are split apart, so each of `-m "not slow"` (every PR) and `-m slow` (nightly) is balanced
    packed: dict[str, int] = {}
    by_module: dict[str, int] = {}
    rest: dict[tuple[Path, bool], str] = {}
    for group in (False, True):
        timing = [i for i in items if cache[Path(i.fspath)] and (i.nodeid in slow) == group]
        # the loop and stop budget tests all in one shard: one runner's speed decides them, not the slowest of three
        budget = {i.nodeid for i in timing if any(i.get_closest_marker(m) is not None for m in perf_retry.MARKS)}
        packed.update(pack([i.nodeid for i in timing], n, load_durations(), budget))
        # the rest by module: a module's tests stay together (its module fixtures run once per shard)
        mods = {
            (Path(i.fspath), group): module_id(Path(i.fspath))
            for i in items
            if not cache[Path(i.fspath)] and (i.nodeid in slow) == group
        }
        rest.update(mods)
        packed_mods = pack(list(mods.values()), n, rest_durations(slow=group), default=REST_DEFAULT_S)
        by_module.update({f"{group}:{m}": v for m, v in packed_mods.items()})
    keep, drop = [], []
    for item in items:
        path = Path(item.fspath)
        group = item.nodeid in slow
        mine = packed[item.nodeid] if cache[path] else by_module[f"{group}:{rest[(path, group)]}"]
        (keep if mine == k else drop).append(item)
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep


def durations_from_junit(paths: list[Path]) -> dict[str, float]:
    """Every testcase at or over ``LISTED_S`` in these junit files, by node id, rounded to 0.1 s."""
    return {nid: round(t, 1) for nid, t in sorted(_times(paths)) if t >= LISTED_S}


def module_durations_from_junit(paths: list[Path]) -> dict[str, float]:
    """Every module whose testcases in these junit files took ``REST_LISTED_S`` or more in all, by module id,
    rounded to 1 s."""
    out: dict[str, float] = {}
    for nid, t in _times(paths):
        mod = nid.split("::", 1)[0]
        out[mod] = out.get(mod, 0.0) + t
    return {k: round(v) for k, v in sorted(out.items()) if v >= REST_LISTED_S}


def _times(paths: list[Path]):
    import xml.etree.ElementTree as ET

    import fresh_retry

    for p in paths:
        for tc in ET.parse(p).getroot().iter("testcase"):
            yield fresh_retry.nodeid(tc.get("classname", ""), tc.get("name", "")), float(tc.get("time") or 0)


if __name__ == "__main__":
    how = {"durations": durations_from_junit, "rest-durations": module_durations_from_junit}
    if len(sys.argv) < 3 or sys.argv[1] not in how:
        sys.exit("usage: python tests/ci_shards.py durations|rest-durations JUNIT_XML [JUNIT_XML ...]")
    print(json.dumps(how[sys.argv[1]]([Path(a) for a in sys.argv[2:]]), indent=1))
