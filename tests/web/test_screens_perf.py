"""C10 perf: the fleet page with ten stations, and every other new screen, on real records: server time, fails
above 500 ms (plan C10). Measured as the A14 perf test measures (in process, the slowest of five loads after one
warm-up), and runs in the serial timing job (the module name says perf). The load average is printed beside it."""

from __future__ import annotations

import os
import time

from test_screens import ids, screens_of
from web_kit import HTML, WS

BUDGET_S = 0.5


def test_the_fleet_page_with_ten_stations_and_every_new_screen_load_within_budget(screens):
    from rplat.schema import Station

    c = screens.client("eng")
    x = ids(screens)
    cells = [s for s in screens.plat.meta.find(Station) if s.workspace_id == WS and s.name.startswith("sim cell-")]
    assert len(cells) == 10
    pages = [f"/web/workspaces/{WS}/fleet", *("/web" + p for p in screens_of(x) if not p.endswith("/fleet"))]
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
