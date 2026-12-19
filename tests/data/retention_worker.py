"""A retention run in its own process, for the two-process lease tests (``test_retention_lease.py``).

``python retention_worker.py hold <home> <now_ns> <signals> [before|after]``: ``retention apply`` that, at its first
blob delete (before or after the real delete), touches ``<signals>/fenced`` and waits for ``<signals>/go``.
``python retention_worker.py apply <home> <now_ns> [no-index]``: a plain ``retention apply``.
Both print the plan as JSON on the last line.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def datasets(home: Path, index: bool = True):
    from rplat.data.index import Index
    from rplat.data.revision import Datasets
    from rplat.platform import Platform

    platform = Platform.ephemeral(home)
    return Datasets.from_platform(platform, index=Index(home / "index") if index else None)


def main(argv: list[str]) -> None:
    from rplat.data import retention
    from rplat.schema import Event

    mode, home, now = argv[0], Path(argv[1]), int(argv[2])
    ds = datasets(home, index=not (mode == "apply" and "no-index" in argv[3:]))
    if mode == "hold":
        signals, when = Path(argv[3]), (argv[4] if len(argv) > 4 else "before")
        real = ds.blob.delete
        held = []

        def delete(key):
            if when == "after":
                real(key)
            if not held:
                held.append(key)
                (signals / "fenced").write_text(key)
                deadline = time.monotonic() + 120
                while not (signals / "go").exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError("no go signal in 120 s")
                    time.sleep(0.02)
            if when != "after":
                real(key)

        ds.blob.delete = delete
    result = retention.apply(ds, retention.Rule(older_than_days=30), now_ns=now)
    out = result.to_dict()
    out["deleting_markers"] = len(ds.meta.find(Event, type=retention.DELETING))
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1:])
