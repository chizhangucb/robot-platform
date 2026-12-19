"""Every test has a cap (CHI-1157): a hung test is named and its worker ended, instead of its CI shard running into the
25 min job cap with nothing in the log to say which test it was."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _ini() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]


def test_every_test_has_a_cap_under_the_job_cap_and_well_above_the_slowest_test():
    ini = _ini()
    assert ini["timeout_method"] == "thread"  # no signal: the stop handler System 0's tests exercise never sees one
    cap = int(ini["timeout"])
    jobs = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    job_cap_s = 60 * min(int(e["timeout"]) for e in jobs["test"]["strategy"]["matrix"]["include"])
    assert cap <= job_cap_s - 180, "the test cap must fire before the job cap, with time left to report"
    # the v1 stage module's whole time bounds its slowest test, the slowest in the suite (about 15 min on CI)
    v1 = json.loads((ROOT / "tests" / "rest_durations.json").read_text(encoding="utf-8"))["tests/e2e/test_v1.py"]
    assert cap >= 1.2 * v1, (cap, v1)


def test_a_hung_test_is_named_and_the_others_still_run(tmp_path):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_hang.py").write_text(
        "import threading\n\n"
        "def test_before():\n    pass\n\n"
        "def test_hangs():\n    threading.Event().wait()\n\n"
        "def test_after():\n    pass\n"
    )
    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-n",
            "2",
            "--timeout",
            "2",
            "--timeout-method",
            "thread",
            "test_hang.py",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "crashed while running 'test_hang.py::test_hangs'" in out, out
    assert "1 failed, 2 passed" in out, out
