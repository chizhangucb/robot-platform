"""C02 live proof, off by default (``RPLAT_C02_LIVE=1``; ``RPLAT_C02_LIVE_OUT=<dir>`` keeps the home, the report and
every command's output there).

On one fresh home, through the ``rplat`` commands (in process), with real trials on simulated stations:

1. 50 expert episodes on sim6, a revision of them, three rung 1 recipes through ``rplat recipe add`` and ``rplat
   queue run``: good (the A10 recipe), good2 (the same with another seed) and worse (5 training steps), each
   measured on this host with ``rplat checkpoint latency``.
2. ``rplat fleet template t``, ``rplat fleet create -t t -n 10 --sites 2``.
3. The good checkpoint promoted on all ten as their starting point (A11 ``promote``, the library call: ``rplat
   promote`` only knows sim6 today), by the home's local owner.
4. ``rplat rollout start good2 -t t``. Pass: done, every one of the ten stations runs good2, each stage advanced on a
   passed regression check (paired, ``run_sim_session`` through System 0) per station.
5. ``rplat rollout start worse -t t``. Pass: exit 3, rolled back; only the canary ran worse (its episodes are the
   only ones of worse), and it is restored; the other nine never changed.

The wall time of each rollout is reported with the load average before and after."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

pytestmark = pytest.mark.skipif(os.environ.get("RPLAT_C02_LIVE") != "1", reason="live proof: set RPLAT_C02_LIVE=1")

EXPERT = 50
STEPS = [{"step": "integrity"}, {"step": "trim_idle"}, {"step": "curate"}, {"step": "stats"}]
A10_RECIPE = Path(__file__).resolve().parents[1] / "improve" / "bc.yaml"


def load():
    return [round(x, 2) for x in os.getloadavg()]


def test_c02_live_proof(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "improve"))
    from a10_kit import RATE, WS, build_revision

    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli import build_app
    from rplat.data.index import Index
    from rplat.fleet.template import find_template, fleet_stations, wiring_for
    from rplat.improve.promote import history, promote
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.schema import Episode
    from rplat.station.discovery import SimWiring
    from rplat.station.loop import run_sim_session

    out_dir = Path(os.environ.get("RPLAT_C02_LIVE_OUT") or tmp_path / "out").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home = out_dir / "home"
    assert not home.exists(), f"{home} exists: give a fresh RPLAT_C02_LIVE_OUT"
    monkeypatch.setenv("RPLAT_HOME", str(home))
    monkeypatch.setenv("RPLAT_ALLOW_FAKES", "1")
    for k in ("RPLAT_LOGIN", "RPLAT_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    p = Platform.ephemeral(home)
    log: list[str] = []
    report: dict = {"host_load_at_start": load()}

    def cli(*args, code=0, name=None):
        l0, t0 = load(), time.time()
        r = CliRunner().invoke(build_app(), [str(a) for a in args])
        secs, l1 = time.time() - t0, load()
        log.append(
            f"$ rplat {' '.join(str(a) for a in args)}\n{r.output.rstrip()}\n"
            f"[exit {r.exit_code}; {secs:.2f} s; load average {l0} before, {l1} after]\n"
        )
        (out_dir / "commands.log").write_text("\n".join(log))
        assert r.exit_code == code, r.output
        if name:
            report.setdefault("timings", {})[name] = {"s": round(secs, 2), "load_before": l0, "load_after": l1}
        return r

    # 1. expert data and three checkpoints
    t0, l0 = time.time(), load()
    sessions, seed = [], 0
    while True:
        reset_stations()
        r = run_sim_session(
            p,
            SimWiring(control_hz=RATE),
            episodes=10 if seed < EXPERT else 1,
            workspace_id=WS,
            allow_fakes=True,
            sim_time=True,
            threaded=False,
            seed=seed,
            episode_s=12.0,
            policy_name="scripted",
        )
        assert r.stopped is None
        sessions.append(r.session_id)
        seed += len(r.episodes)
        if seed >= EXPERT:
            rev = build_revision(p, sessions, name=f"c02-live-{len(sessions)}", steps=STEPS)
            if len(rev.revision.episode_ids) >= EXPERT or seed > EXPERT + 10:
                break
    report["expert"] = {
        "episodes": len(rev.revision.episode_ids),
        "revision": rev.revision.id,
        "s": round(time.time() - t0, 1),
        "load_before": l0,
        "load_after": load(),
    }
    with Index(home / "index").locked():
        owner = ensure_local_owner(p.meta)
    a10 = yaml.safe_load(A10_RECIPE.read_text())
    recipes = {
        "good": {**a10, "key": "bc-c02-good", "rung": 1},
        "good2": {**a10, "key": "bc-c02-good2", "rung": 1, "train": {**a10["train"], "seed": 1}},
        "worse": {**a10, "key": "bc-c02-worse", "rung": 1, "train": {**a10["train"], "steps": 5}},
    }
    cks = {}
    for name, d in recipes.items():
        f = out_dir / f"{name}.yaml"
        f.write_text(yaml.safe_dump(d))
        cli("recipe", "add", f)
        r = cli(
            "queue",
            "run",
            "--recipe",
            f,
            "--revision",
            rev.revision.id,
            "--member",
            owner,
            "--json",
            name=f"train_{name}",
        )
        cks[name] = json.loads(r.stdout)["checkpoint_id"]
        cli("checkpoint", "latency", cks[name], "--calls", "1000")
    report["checkpoints"] = cks

    # 2. ten stations from one template over two sites
    cli("fleet", "template", "t")
    cli("fleet", "create", "-t", "t", "-n", "10", "--sites", "2", name="fleet_create")
    t = find_template(p.meta, WS, "t")
    sts = fleet_stations(p.meta, WS, t)
    assert len(sts) == 10

    # 3. starting points
    for st in sts:
        promote(
            p,
            cks["good"],
            station=st.name,
            member_id=owner,
            workspace_id=WS,
            wiring=wiring_for(t, st.name),
            allow_fakes=True,
        )
    reset_stations()
    (home / "improve.yaml").write_text(
        "regression: {metric: success_rate, max_drop: 0.1, pairs: 10, seed: 9000, episode_s: 12}\n"
    )

    def runs():
        return {s.name: history(p.meta, WS, s.id).runnable(s.name)[0] for s in sts}

    def ran(ck):
        return sorted({s.name for s in sts for e in p.meta.find(Episode, station_id=s.id) if e.checkpoint_id == ck})

    # 4. a good checkpoint reaches all ten
    r = cli("rollout", "start", cks["good2"], "-t", "t", "--json", name="rollout_good")
    good = json.loads(r.stdout)
    cli("rollout", "status", good["rollout_id"])
    assert good["status"] == "done" and set(runs().values()) == {cks["good2"]}
    report["rollout_good"] = {
        "rollout_id": good["rollout_id"],
        "status": good["status"],
        "timing": good["timing"],
        "stations": [
            (s["station"], s["state"], s["runs"], s["p_baseline"], s["p_candidate"], s["drop"], s["comparison_id"])
            for g in good["stages"]
            for s in g
        ],
        "ran_good2": ran(cks["good2"]),
    }

    # 5. a regressing checkpoint: only the canary ran it, and it is restored
    before = {s.name: [x.id for x in history(p.meta, WS, s.id).rows] for s in sts}
    reset_stations()
    r = cli("rollout", "start", cks["worse"], "-t", "t", "--json", code=3, name="rollout_worse")
    bad = json.loads(r.stdout)
    cli("rollout", "status", bad["rollout_id"], code=0)
    canary = bad["stages"][0][0]
    assert bad["status"] == "rolled_back" and bad["not_restored"] == []
    assert canary["state"] == "regressed" and canary["runs"] == cks["good2"]
    assert ran(cks["worse"]) == [canary["station"]]
    assert set(runs().values()) == {cks["good2"]}
    after = {s.name: [x.id for x in history(p.meta, WS, s.id).rows] for s in sts}
    assert all(after[n] == before[n] for n in after if n != canary["station"])
    report["rollout_worse"] = {
        "rollout_id": bad["rollout_id"],
        "status": bad["status"],
        "timing": bad["timing"],
        "canary": {
            k: canary[k]
            for k in (
                "station",
                "state",
                "runs",
                "p_baseline",
                "p_candidate",
                "drop",
                "comparison_id",
                "check_event_id",
            )
        },
        "ran_worse": ran(cks["worse"]),
        "others_unchanged": sorted(n for n in after if n != canary["station"]),
    }
    report["host_load_at_end"] = load()
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "commands.log").write_text("\n".join(log))
