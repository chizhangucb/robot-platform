"""One retry, on CI only, for timing tests that guard the control loop's or the stop's budget (CHI-1093).

Two marks, and only these tests may retry:

- ``loop_perf``: the module asserts real-time control loop tick lateness against its ``LIMIT_MS``.
- ``stop_budget_perf``: one test asserts a latency limit that protects a control tick or the 10 ms a stop may wait
  (a monitor's cost per tick, a reply parse that holds the interpreter lock).

On a 2 vCPU hosted runner, the runner's own daemons (``provjobd``, ``hv_kvp_daemon``) sometimes take a whole core for
300 to 500 ms; ticks in that window land 13 to 20 ms late and timed work runs slow however healthy the code is. So on
CI, and only there, a marked test that fails is run once more in a fresh process (``python -m pytest <nodeid>``). It
passes only if that run reports exactly one test passed: a real regression fails both. The limits and the slack do
not change, nothing is retried off CI, setup and teardown failures are not retried, a retry is never retried, and an
unmarked test is never retried (``tests/rules/test_loop_perf_retry.py`` checks which tests carry each mark). Both
attempts' output is printed in a "timing perf retries" section at the end of the run.

That retry runs on the same runner. A runner whose calibration says it is slow (``tests/timing_calibration.py``)
fails the same way twice, so there the in-process retry is not run, and the run says so. Either way a marked test
that failed is run once more by CI's fresh-runner retry job, on another runner (``tests/fresh_retry.py``). That job
runs pytest with ``--fresh-runner-retry``, which refuses to run anything but marked tests.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

import pytest

LOOP_MARK = "loop_perf"
STOP_MARK = "stop_budget_perf"
MARKS = (LOOP_MARK, STOP_MARK)
#: set in the retry's process, so a retry is never retried
CHILD_ENV = "RPLAT_LOOP_PERF_RETRY"
RETRY_TIMEOUT_S = 600

FRESH_OPTION = "--fresh-runner-retry"

_KEY = pytest.StashKey[list]()


def pytest_addoption(parser):
    parser.addoption(
        FRESH_OPTION,
        action="store_true",
        default=False,
        help="CI's fresh-runner retry: refuse to run any test that carries no timing perf retry mark",
    )


def unmarked(items) -> list[str]:
    return [i.nodeid for i in items if not any(i.get_closest_marker(m) is not None for m in MARKS)]


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session):
    """Under ``--fresh-runner-retry``: every selected test carries a retry mark, and at least one is selected."""
    if not session.config.getoption(FRESH_OPTION, default=False):
        return
    if not session.items:
        pytest.exit(f"{FRESH_OPTION}: no test selected", returncode=pytest.ExitCode.USAGE_ERROR)
    bad = unmarked(session.items)
    if bad:
        pytest.exit(
            f"{FRESH_OPTION}: only {' or '.join(MARKS)} tests may be retried, not: {', '.join(bad)}",
            returncode=pytest.ExitCode.USAGE_ERROR,
        )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        f"{LOOP_MARK}: asserts control loop lateness against its limit; on CI a failure is run once more "
        "in a fresh process (tests/perf_retry.py)",
    )
    config.addinivalue_line(
        "markers",
        f"{STOP_MARK}: asserts a latency limit that protects a control tick or a stop; on CI a failure is "
        "run once more in a fresh process (tests/perf_retry.py)",
    )
    config.stash[_KEY] = []


def retry_wanted(item, rep, env=os.environ) -> bool:
    """A marked test's own body failed, on CI, in the first process."""
    marked = any(item.get_closest_marker(m) is not None for m in MARKS)
    return rep.when == "call" and rep.failed and marked and bool(env.get("CI")) and not env.get(CHILD_ENV)


def slow_runner() -> str | None:
    """The runner's calibration line when it calibrated slow, else None (normal, or a calibration that cannot be
    read: then the retry runs as before)."""
    import timing_calibration as tc

    try:
        cal = tc.calibration()
    except Exception:  # a calibration that cannot run never stops a retry
        return None
    return tc.runner_line(cal) if cal.get("class") == "slow" else None


def _text(b) -> str:
    return b.decode("utf-8", errors="replace") if isinstance(b, bytes) else (b or "")


def _one_pass(junit: Path) -> bool:
    """The retry's own report says exactly one test ran and it passed: not skipped, not xfailed, not deselected."""
    try:
        suite = ElementTree.parse(junit).getroot()
    except (OSError, ElementTree.ParseError):
        return False
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    if suite is None:
        return False
    counts = {k: suite.get(k) for k in ("tests", "failures", "errors", "skipped")}
    return counts == {"tests": "1", "failures": "0", "errors": "0", "skipped": "0"}


def run_again(nodeid: str, rootdir) -> tuple[bool, str]:
    """The test alone in a fresh interpreter, output not captured, so its perf line prints. Passed only on exit 0
    and a report of exactly one test passed; a skip, a timeout or anything unreadable is a fail."""
    env = {**os.environ, CHILD_ENV: "1"}
    with tempfile.TemporaryDirectory(prefix="timing-perf-retry-") as d:
        junit = Path(d) / "retry.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-s",
            "-q",
            "-W",
            "ignore",
            f"--junitxml={junit}",
            nodeid,
        ]
        try:
            r = subprocess.run(cmd, cwd=str(rootdir), env=env, capture_output=True, timeout=RETRY_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            out = f"{_text(e.stdout)}{_text(e.stderr)}\nretry timed out after {RETRY_TIMEOUT_S} s"
            return False, out.strip()
        out = (_text(r.stdout) + _text(r.stderr)).strip()
        return r.returncode == 0 and _one_pass(junit), out


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not retry_wanted(item, rep):
        return
    why = call.excinfo.exconly()[:600] if call.excinfo is not None else str(rep.longrepr)[:600]
    first = f"{rep.capstdout.strip()}\n{why}"
    slow = slow_runner()
    if slow is not None:
        text = (
            f"{item.nodeid}: not retried on this runner, it calibrated slow ({slow}); the fresh-runner retry "
            f"job runs it once more\n-- attempt 1 (failed) --\n{first}"
        )
        item.config.stash[_KEY].append(text)
        rep.sections.append(("timing perf retry", text))
        return
    passed, second = run_again(item.nodeid, item.config.rootpath)
    verdict = "passed on the retry" if passed else "failed again"
    text = f"{item.nodeid}: {verdict}\n-- attempt 1 (failed) --\n{first}\n-- attempt 2 (fresh process) --\n{second}"
    item.config.stash[_KEY].append(text)
    rep.sections.append(("timing perf retry", text))
    if passed:
        rep.outcome = "passed"
        rep.longrepr = None


def pytest_terminal_summary(terminalreporter, config):
    done = config.stash.get(_KEY, [])
    if not done:
        return
    terminalreporter.section("timing perf retries")
    for text in done:
        terminalreporter.write_line(text)
        terminalreporter.write_line("")
