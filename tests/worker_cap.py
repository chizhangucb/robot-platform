"""Cap local pytest-xdist workers at 4 so one local run does not eat the whole machine.

`-n auto` asks xdist for one worker per CPU; on a 12-core Mac that is about 15 processes. xdist asks every plugin for
the count through the `pytest_xdist_auto_num_workers` hook, so this wrapper clamps whatever it computed. An explicit
number (`-n 2`, `-n 8`) is the caller's choice and stays as given. CI (the `CI` env var, set by GitHub Actions) keeps
its own runner settings.
"""

import os

import pytest

LOCAL_MAX_WORKERS = 4


def capped(count, env=None):
    """The worker count to use: `count` clamped to LOCAL_MAX_WORKERS, unless this is CI."""
    env = os.environ if env is None else env
    if env.get("CI"):
        return count
    if count is None:
        return None
    return min(count, LOCAL_MAX_WORKERS)


@pytest.hookimpl(wrapper=True)
def pytest_xdist_auto_num_workers(config):
    return capped((yield))
