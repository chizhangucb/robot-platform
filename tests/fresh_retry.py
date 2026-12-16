"""CI's fresh-runner retry (CHI-1021): rerun, once and on another runner, the timing tests a shard failed.

Usage: python tests/fresh_retry.py RESULTS_DIR SHARD [SHARD ...]

The in-process retry (``tests/perf_retry.py``) runs on the runner that failed, and a slow runner fails the same way
twice. This job runs on a fresh runner after the test matrix. It rescues the run only when all of this holds, and
refuses with a named reason (exit 1) otherwise:

- every named shard left its results in RESULTS_DIR: ``junit-<shard>/junit-<shard>.xml`` and the pytest exit code
  in ``junit-<shard>/exit-<shard>.txt``;
- every shard exited 0, or 1 with only test failures (no errors) in a ``timing-*`` shard; a ``rest-*`` shard, an
  error, an interrupt or a crash is never retried;
- at least one test failed (else the matrix failed for a reason a rerun cannot fix);
- every failed test carries a retry mark (``--fresh-runner-retry`` refuses anything else), and each one passes here,
  exactly once: not skipped, not deselected.

The retry runs with the in-process retry off: one attempt on this runner, no more. Both runners' calibrations are
printed beside the tests. Standard library and a pytest subprocess only.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHILD_ENV = "RPLAT_LOOP_PERF_RETRY"  # perf_retry.CHILD_ENV: no in-process retry inside this one
FRESH_OPTION = "--fresh-runner-retry"  # perf_retry.FRESH_OPTION


class RetryRefused(Exception):
    pass


def _suites(path: Path) -> list[ET.Element]:
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        raise RetryRefused(f"junit unreadable: {path}: {e}") from None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if not suites:
        raise RetryRefused(f"junit has no testsuite: {path}")
    return suites


def nodeid(classname: str, name: str, root: Path = ROOT) -> str:
    """The pytest node id of a junit testcase: the longest dotted prefix of ``classname`` that is a module file,
    then any classes, then the name. A classname that names no file is refused."""
    if not classname or not name:
        raise RetryRefused(f"junit testcase without a classname or name: {classname!r} {name!r}")
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        mod = "/".join(parts[:i]) + ".py"
        if (root / mod).is_file():
            return "::".join([mod, *parts[i:], name])
    raise RetryRefused(f"junit testcase {classname}::{name} names no test module under {root}")


def failed_tests(junit: Path, root: Path = ROOT) -> tuple[list[str], int]:
    """Node ids of the testcases that failed, and how many testcases had an error."""
    failed, errors = [], 0
    for s in _suites(junit):
        for tc in s.iter("testcase"):
            if tc.find("error") is not None:
                errors += 1
            elif tc.find("failure") is not None:
                failed.append(nodeid(tc.get("classname", ""), tc.get("name", ""), root))
    return failed, errors


def exit_code(path: Path) -> int:
    if not path.is_file():
        raise RetryRefused(f"pytest exit code missing: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text.isdigit():
        raise RetryRefused(f"pytest exit code unreadable: {path}: {text!r}")
    return int(text)


def plan(results: Path, shards: list[str], root: Path = ROOT) -> dict[str, list[str]]:
    """Which tests to rerun, by the shard that failed them. Refuses unless all of the module text holds."""
    if not shards or len(set(shards)) != len(shards):
        raise RetryRefused(f"shards must be named once each, got {shards}")
    out: dict[str, list[str]] = {}
    for shard in shards:
        d = results / f"junit-{shard}"
        code = exit_code(d / f"exit-{shard}.txt")
        junit = d / f"junit-{shard}.xml"
        if not junit.is_file():
            raise RetryRefused(f"junit missing: {junit}")
        failed, errors = failed_tests(junit, root)
        if code == 0:
            if failed or errors:
                raise RetryRefused(f"{shard}: exit 0 but its junit has {len(failed)} failures, {errors} errors")
            continue
        if code != 1:
            raise RetryRefused(f"{shard}: pytest exit {code} (not test failures: interrupted, internal or usage "
                               "error, or no tests); never retried")
        if not shard.startswith("timing-"):
            raise RetryRefused(f"{shard}: only timing shards are retried; failed: {', '.join(failed) or 'none'}")
        if errors:
            raise RetryRefused(f"{shard}: {errors} tests had errors (setup or teardown); never retried")
        if not failed:
            raise RetryRefused(f"{shard}: exit 1 but its junit names no failed test")
        out[shard] = failed
    if not out:
        raise RetryRefused("no shard failed a test: a rerun cannot fix what failed the matrix")
    return out


def _calibration_line(path: Path) -> str:
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        import timing_calibration as tc

        cal = json.loads(path.read_text(encoding="utf-8"))
        cal["class"], cal["source"] = tc.runner_class(cal), path.name
        return tc.runner_line(cal)
    except (OSError, ValueError, TypeError, ImportError) as e:
        return f"no calibration ({path.name}: {e})"
    finally:
        sys.path.remove(str(ROOT / "tests"))


def one_pass_each(junit: Path, want: int) -> str | None:
    """None when the retry's report says exactly ``want`` tests ran and every one passed, else what was wrong."""
    try:
        suites = _suites(junit)
    except RetryRefused as e:
        return str(e)
    got = {k: sum(int(s.get(k) or 0) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    if got != {"tests": want, "failures": 0, "errors": 0, "skipped": 0}:
        return f"expected {want} tests to pass, the retry reports {got}"
    return None


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    results, shards = Path(argv[1]), argv[2:]
    try:
        todo = plan(results, shards)
    except RetryRefused as e:
        print(f"fresh-runner retry refused: {e}", file=sys.stderr)
        return 1
    tests = [t for ts in todo.values() for t in ts]
    print("fresh-runner retry: once, on this runner, with no in-process retry:")
    for shard, ts in todo.items():
        print(f"  {shard} failed {len(ts)} on {_calibration_line(results / f'junit-{shard}' / f'calibration-{shard}.json')}")
        for t in ts:
            print(f"    {t}")
    here = os.environ.get("RPLAT_TIMING_CALIBRATION")
    print(f"  this runner: {_calibration_line(Path(here)) if here else 'no calibration'}")
    junit = Path("junit-fresh-retry.xml").resolve()
    env = {**os.environ, CHILD_ENV: "1"}
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-m", "timing", FRESH_OPTION, "-rA",
           f"--junitxml={junit}", *tests]
    r = subprocess.run(cmd, cwd=str(ROOT), env=env)
    wrong = one_pass_each(junit, len(tests))
    if r.returncode != 0 or wrong:
        print(f"fresh-runner retry failed: pytest exit {r.returncode}; {wrong or 'see above'}", file=sys.stderr)
        return 1
    print(f"fresh-runner retry passed: {len(tests)} tests that failed on their shard's runner passed here")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
