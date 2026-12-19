"""Cap local pytest-xdist workers at 4 so one local run does not eat the whole machine.

`-n auto` asks xdist for one worker per CPU; on a 12-core Mac that is about 15 processes. xdist asks every plugin for
the count through the `pytest_xdist_auto_num_workers` hook, so a wrapper clamps whatever it computed. An explicit
number above the cap (`-n 8`) is clamped in `pytest_cmdline_main` (before xdist reads it). A smaller number
(`-n 2`) stays as given. GitHub Actions (`GITHUB_ACTIONS`) keeps its own runner settings.
"""

import os

import pytest

LOCAL_MAX_WORKERS = 4


def capped(count, env=None):
    """The worker count to use: `count` clamped to LOCAL_MAX_WORKERS, unless this is GitHub Actions."""
    env = os.environ if env is None else env
    if env.get("GITHUB_ACTIONS") or count is None:
        return count
    return min(count, LOCAL_MAX_WORKERS)


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    """Clamp an explicit `-n <number>` above the cap (`auto` and `logical` go through the hook)."""
    count = getattr(config.option, "numprocesses", None)
    if isinstance(count, int):
        config.option.numprocesses = capped(count)


@pytest.hookimpl(wrapper=True)
def pytest_xdist_auto_num_workers(config):
    return capped((yield))
