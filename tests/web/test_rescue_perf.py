"""B06 perf: live status update lag, fails above 1 s (plan B06).

The probe: a station's desk (``rplat.rescue.escalation._Desk``, its own thread, its own store instance, as in a
separate ``rplat rescue run``) is told its takeover changed state, the way the control loop's operator tells it; a
browser asks for the console's live part every ``LIVE_MS``, as the open page does, starting at a random moment. The
lag is from the state change to the first answer that shows it: the desk's write, the wait for the next ask and the
server's answer together. Twenty changes; the worst must be under 1 s. The load average is printed beside it.
"""

from __future__ import annotations

import os
import random
import re
import time

from web_kit import HTML, WS

BUDGET_S = 1.0
CHANGES = 20


def test_a_station_state_change_shows_on_the_console_within_a_second(fresh_site):
    from rplat.api.routes.rescue import LIVE_MS
    from rplat.config import Config
    from rplat.platform import Platform
    from rplat.rescue.escalation import ConsoleRescuer, Ladder, _Desk, _RescueOperator, sim_availability
    from rplat.rescue.queue import RescueQueue

    station = Platform(Config(home=fresh_site.home, allow_fakes=True))
    sq = RescueQueue(station.meta, WS)
    e, _ = sq.request(
        fresh_site.station_id,
        station="sim6",
        rung="operator_rescue",
        cause="stuck",
        monitor="stuck",
        session_id="ses_0000000000000001",
    )
    desk = _Desk(
        queue=sq,
        ladder=Ladder(sim_availability(in_episode=False)),
        station_id=fresh_site.station_id,
        station="sim6",
        session_id="ses_0000000000000001",
        rescuer=ConsoleRescuer(),
        hold=lambda why: None,
    )
    desk.operator = _RescueOperator(desk.rescuer, desk)
    desk.open = e
    desk.start(lambda *a: True)
    c = fresh_site.client("op")
    path = f"/web/workspaces/{WS}/rescue?part=board"

    def changed() -> str:
        r = c.get(path, headers=HTML)
        assert r.status_code == 200
        return re.search(r'data-changed-ns="(\d+)"', r.text).group(1)

    rng = random.Random(6)
    states = ["sync", "cued", "blend_in", "correcting", "handback", "wait_policy", "blend_out", "autonomous"]
    load = os.getloadavg()[0]
    lags, server = [], []
    try:
        seen = changed()
        every = LIVE_MS / 1000
        for i in range(CHANGES):
            # the page asks on its own beat; the change lands anywhere between two asks
            u = rng.uniform(0, every)
            time.sleep(u)
            t0 = time.perf_counter()
            desk.post("state", states[i % len(states)])
            time.sleep(every - u)
            while True:
                s = time.perf_counter()
                now = changed()
                server.append(time.perf_counter() - s)
                if now != seen:
                    lags.append(time.perf_counter() - t0)
                    seen = now
                    break
                if time.perf_counter() - t0 > 5:
                    raise AssertionError(f"change {i} not shown after 5 s")
                time.sleep(every)
    finally:
        desk.close()
    assert desk.problems == []
    lags.sort()
    print(
        f"\n  live status lag over {CHANGES} changes, page asks every {LIVE_MS} ms: p50 {lags[len(lags) // 2] * 1000:.0f} ms, "
        f"p90 {lags[int(len(lags) * 0.9)] * 1000:.0f} ms, max {lags[-1] * 1000:.0f} ms; live part server time max "
        f"{max(server) * 1000:.1f} ms; load average {load:.2f}"
    )
    assert lags[-1] < BUDGET_S, f"worst lag {lags[-1]:.3f} s at load average {load:.2f}"
