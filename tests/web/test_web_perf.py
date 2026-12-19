"""A14 perf: every screen's page load on the seeded store, server time, fails above 500 ms (plan A14).

Server time is the app's own handling, measured in process (no network): the slowest of five loads per screen, after
one warm-up. Runs in the serial timing job (the module name says perf). The load average is printed beside it.
"""

from __future__ import annotations

import os
import time

from web_kit import HTML, WS

BUDGET_S = 0.5


def test_every_screen_loads_within_budget_on_the_seeded_store(site):
    from rplat.schema import Comparison, Round

    c = site.client("eng")
    rnd = next(r for r in site.plat.meta.find(Round) if r.workspace_id == WS)
    cmp_ = site.plat.meta.get(Comparison, rnd.comparison_id)
    sid = site.station_id
    pages = [
        "/web",
        f"/web/workspaces/{WS}/stations",
        f"/web/workspaces/{WS}/stations/{sid}",
        f"/web/workspaces/{WS}/stations/{sid}/sessions",
        f"/web/workspaces/{WS}/rounds",
        f"/web/workspaces/{WS}/rounds/{rnd.id}",
        f"/web/workspaces/{WS}/comparisons",
        f"/web/workspaces/{WS}/comparisons/{cmp_.id}",
        f"/web/workspaces/{WS}/lineage/{cmp_.id}",
        f"/web/workspaces/{WS}/lineage/{sid}?impact=true",
    ]
    load = os.getloadavg()[0]
    worst = {}
    for path in pages:
        assert c.get(path, headers=HTML).status_code == 200, path
        times = []
        for _ in range(5):
            t = time.perf_counter()
            r = c.get(path, headers=HTML)
            times.append(time.perf_counter() - t)
            assert r.status_code == 200
        worst[path] = max(times)
    print("\n" + "\n".join(f"  {w * 1000:7.1f} ms  {p}" for p, w in worst.items()) + f"\n  load average {load:.2f}")
    slow = {p: round(w * 1000, 1) for p, w in worst.items() if w > BUDGET_S}
    assert not slow, f"over {BUDGET_S * 1000:.0f} ms at load average {load:.2f}: {slow}"
