"""Which test modules are timing modules. Standard library only: CI's `changes` job imports this without installing anything.

A test module is a timing module when it sits under a ``TIMING_DIRS`` folder of ``tests/`` or its file name or source
names a clock, a latency figure or a real sleep (``TIMING_WORDS``). ``tests/ci_shards.py`` marks those tests
``timing``; ``tests/rules/timing_paths.py`` asks the same question to decide whether a PR needs the timing shards.
"""

from __future__ import annotations

import re
from pathlib import Path

TIMING_DIRS = ("station",)
TIMING_WORDS = re.compile(r"perf|jitter|latency|p9[59]|monotonic|sleep\(")


def is_timing(rel: Path, source: str) -> bool:
    """``rel`` is the module's path inside tests/, ``source`` its text."""
    if rel.parts and rel.parts[0] in TIMING_DIRS:
        return True
    if TIMING_WORDS.search(rel.name):
        return True
    return bool(TIMING_WORDS.search(source))
