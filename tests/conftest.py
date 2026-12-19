import sys

import pytest
import ci_shards
import perf_retry
from ci_shards import pytest_collection_modifyitems  # noqa: F401  (CI split)
from worker_cap import pytest_cmdline_main, pytest_xdist_auto_num_workers  # noqa: F401  (local xdist cap of 4)
from perf_retry import (  # noqa: F401  (CI retry, CHI-1093; fresh-runner retry, CHI-1021)
    pytest_collection_finish,
    pytest_runtest_makereport,
    pytest_terminal_summary,
)


def pytest_addoption(parser):
    ci_shards.pytest_addoption(parser)
    perf_retry.pytest_addoption(parser)


def pytest_configure(config):
    ci_shards.pytest_configure(config)
    perf_retry.pytest_configure(config)


@pytest.fixture(autouse=True)
def _spent_tokens_not_bound_across_tests():
    """A test that builds a Platform binds the process-wide spent-token ledger to that test's database
    (``rplat.store.spent``); no later test should keep using it or its spent tokens."""
    yield
    tokens = sys.modules.get("rplat.safety.tokens")
    if tokens is not None:
        tokens.SPENT.clear()
