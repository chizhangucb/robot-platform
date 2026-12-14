import sys

import pytest
from ci_shards import pytest_addoption, pytest_collection_modifyitems, pytest_configure  # noqa: F401  (CI split)


@pytest.fixture(autouse=True)
def _spent_tokens_not_bound_across_tests():
    """A test that builds a Platform binds the process-wide spent-token ledger to that test's database
    (``rplat.store.spent``); no later test should keep using it or its spent tokens."""
    yield
    tokens = sys.modules.get("rplat.safety.tokens")
    if tokens is not None:
        tokens.SPENT.clear()
