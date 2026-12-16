"""One retry, on CI only, for loop lateness perf tests (CHI-1093).

A test marked ``loop_perf`` asserts a real-time control loop's tick lateness against its limit. On a 2 vCPU hosted
runner, the runner's own daemons (``provjobd``, ``hv_kvp_daemon``) sometimes take a whole core for 300 to 500 ms, and
ticks in that window land 13 to 20 ms late however healthy the loop is. So on CI, and only there, a marked test that
fails is run once more in a fresh process (``python -m pytest <nodeid>``). It passes only if that run passes: a real
regression fails both. The limits and the slack do not change, nothing is retried off CI, setup and teardown
failures are not retried, and an unmarked test is never retried (``tests/rules/test_perf_retry.py`` checks which
tests carry the mark). Both attempts' output is printed in a "loop perf retries" section at the end of the run.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

MARK = "loop_perf"
#: set in the retry's process, so a retry is never retried
CHILD_ENV = "RPLAT_LOOP_PERF_RETRY"
RETRY_TIMEOUT_S = 600

_KEY = pytest.StashKey[list]()


def pytest_configure(config):
    config.addinivalue_line(
        "markers", f"{MARK}: asserts control loop lateness against its limit; on CI a failure is run once more in a "
                   "fresh process (tests/perf_retry.py)")
    config.stash[_KEY] = []


def retry_wanted(item, rep, env=os.environ) -> bool:
    """A marked test's own body failed, on CI, in the first process."""
    return (rep.when == "call" and rep.failed and item.get_closest_marker(MARK) is not None and bool(env.get("CI"))
            and not env.get(CHILD_ENV))


def run_again(nodeid: str, rootdir) -> subprocess.CompletedProcess:
    """The test alone in a fresh interpreter, output not captured, so its perf line prints."""
    env = {**os.environ, CHILD_ENV: "1"}
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-s", "-q", "-W", "ignore", nodeid]
    try:
        return subprocess.run(cmd, cwd=str(rootdir), env=env, capture_output=True, text=True, timeout=RETRY_TIMEOUT_S)
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return subprocess.CompletedProcess(cmd, 1, out + f"\nretry timed out after {RETRY_TIMEOUT_S} s", "")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not retry_wanted(item, rep):
        return
    why = call.excinfo.exconly()[:600] if call.excinfo is not None else str(rep.longrepr)[:600]
    first = f"{rep.capstdout.strip()}\n{why}"
    again = run_again(item.nodeid, item.config.rootpath)
    second = (again.stdout + again.stderr).strip()
    passed = again.returncode == 0
    verdict = "passed on the retry" if passed else "failed again"
    text = f"{item.nodeid}: {verdict}\n-- attempt 1 (failed) --\n{first}\n-- attempt 2 (fresh process) --\n{second}"
    item.config.stash[_KEY].append(text)
    rep.sections.append(("loop perf retry", text))
    if passed:
        rep.outcome = "passed"
        rep.longrepr = None


def pytest_terminal_summary(terminalreporter, config):
    done = config.stash.get(_KEY, [])
    if not done:
        return
    terminalreporter.section("loop perf retries")
    for text in done:
        terminalreporter.write_line(text)
        terminalreporter.write_line("")
