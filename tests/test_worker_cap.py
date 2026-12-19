"""The local xdist cap (tests/worker_cap.py): no local run starts more than 4 workers; CI is left alone."""

import os
import pathlib
import re
import subprocess
import sys
import tomllib

import worker_cap

ROOT = pathlib.Path(__file__).resolve().parent.parent
ONE_TEST = "tests/test_worker_cap.py::test_local_count_is_clamped"


def _run(*args, **extra_env):
    env = {k: v for k, v in os.environ.items() if k not in ("CI", "GITHUB_ACTIONS")}
    env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-v", *args, ONE_TEST],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )


def test_local_count_is_clamped():
    assert worker_cap.capped(15, env={}) == 4
    assert worker_cap.capped(2, env={}) == 2


def test_github_actions_keeps_its_own_count():
    assert worker_cap.capped(15, env={"GITHUB_ACTIONS": "true"}) == 15


def test_auto_is_capped_in_the_repo_run():
    """A real `-n auto` run, told the machine has 64 CPUs, starts 4 workers."""
    run = _run("-n", "auto", PYTEST_XDIST_AUTO_NUM_WORKERS="64")
    assert "created: 4/4 workers" in run.stdout, run.stdout + run.stderr


def test_explicit_count_above_the_cap_is_capped_and_below_is_kept():
    eight, two = _run("-n", "8"), _run("-n", "2")
    assert "created: 4/4 workers" in eight.stdout, eight.stdout + eight.stderr
    assert "created: 2/2 workers" in two.stdout, two.stdout + two.stderr


def test_plain_run_is_one_process():
    run = _run()
    assert run.returncode == 0, run.stdout + run.stderr
    assert "workers" not in run.stdout
    addopts = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["addopts"]
    assert not re.search(r"(^|\s)(-n|--numprocesses)", addopts)
