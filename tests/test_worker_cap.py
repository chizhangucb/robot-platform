"""The local xdist cap (tests/worker_cap.py): `-n auto` never starts more than 4 workers off CI."""

import os
import pathlib
import subprocess
import sys

import worker_cap


def test_local_count_is_clamped():
    assert worker_cap.capped(15, env={}) == 4
    assert worker_cap.capped(2, env={}) == 2


def test_ci_keeps_its_own_count():
    assert worker_cap.capped(15, env={"CI": "true"}) == 15


def test_cap_is_wired_into_the_repo_run():
    """A real `-n auto` run of this repo's own config, told the machine has 64 CPUs, starts 4 workers."""
    root = pathlib.Path(__file__).resolve().parent.parent
    env = {k: v for k, v in os.environ.items() if k != "CI"}
    env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = "64"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "auto",
            "-p",
            "no:cacheprovider",
            "-v",
            "tests/test_worker_cap.py::test_local_count_is_clamped",
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=root,
    )
    assert "created: 4/4 workers" in run.stdout, run.stdout + run.stderr
