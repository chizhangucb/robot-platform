import sys

import pytest


@pytest.fixture(autouse=True)
def _no_import_left_open():
    """A test that writes an import commits or abandons it (CHI-994): ``source_ingest._OPEN`` is empty after every
    test, so no import lock stays held for the rest of the run. A test that leaves one fails, naming it, and its
    imports are dropped so the tests after it start clean."""
    yield
    ingest = sys.modules.get("rplat.data.source_ingest")
    if ingest is None or not ingest._OPEN:
        return
    left = sorted(ingest._OPEN)
    for iid in left:
        lock, raw, files, moved = ingest._OPEN[iid]
        ingest._drop(raw, iid, lock, files, moved)
    pytest.fail(f"the test left {len(left)} import(s) open (commit or abandon them): {', '.join(left)}")
