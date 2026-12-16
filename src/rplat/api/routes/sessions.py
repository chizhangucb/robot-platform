"""Collect: a station's recorded collect sessions and the coverage map of where their episodes started, and the
one action, collecting more episodes on a simulated station.

- Reading needs ``station:read``: the Collect screen is the one used standing at a station (ADR 0002).
- Collecting runs ``rplat collect`` itself (A07), on a simulated station only, so it needs ``sim:run`` (ADR 0012: running anything in simulation). A real station's collect needs a person's
  start (ADR 0005) and is not offered here. It runs hands free in sim time with ``spread`` placement, so new
  episodes fill the emptiest cells of the map; one collection at a time per server.
"""
from __future__ import annotations

import math
import threading
from typing import Any

from fastapi import APIRouter, Depends, Form, Request
from pydantic import BaseModel, Field

from rplat.api.auth import Principal, requires
from rplat.api.routes._common import Refused, answer, frame, get, store

router = APIRouter()

MAX_EPISODES = 20  # one request collects at most this many (about 2 s each in sim time on this Mac)
TELEOPS = ("sim_leader", "scripted_expert")  # hands-free teleop devices; a keyboard needs a terminal
SIM_STATIONS = ("sim6",)  # the simulated stations this server can run (``rplat collect --station``)
COLLECT_TIMEOUT_S = 30.0 + 15.0 * MAX_EPISODES  # sim time: about 2 s an episode on this Mac, plus start up
PATH_KEYS = frozenset({"path", "root"})  # slot config keys that name a file or folder (``Config.resolve``)
DEFAULT_EPISODES = 5  # what the form sends unless changed, and how many next cells the map outlines
STOP_GRACE_S = 30.0  # after a Ctrl-C, how long the command has to seal its session before it is killed
_RUNNING = threading.Lock()


def grid_of(station_name: str) -> Any:
    """The coverage grid of a simulated station, by its adapter name as ``rplat collect`` takes it; None for any
    other station (no grid is guessed)."""
    from rplat.station.coverage import SIM6_BALL_GRID

    return {"sim6": SIM6_BALL_GRID}.get(station_name)


def recorded(platform: Any, workspace_id: str, station_id: str) -> tuple[list[Any], list[Any], list[Any]]:
    """The station's collect sessions and the episodes they captured (not trials, not derived copies), oldest
    first, as the session index has them: with the outcomes and labels decided after capture, which only the index
    holds until a revision copies them (the index ``rplat collect`` reads and writes). Only this workspace's.

    Third: what ``rplat collect --placement spread`` places the next balls from, read the way it reads it
    (``rplat.station.collect``: every sim episode on the station, trials included), so the outlined cells are the
    ones it really uses."""
    from rplat.data.index import Index

    idx = Index(platform.home / "index")
    sessions = [s for s in idx.sessions()
                if s.workspace_id == workspace_id and s.station_id == station_id and s.mode == "teleop"]
    ids = {s.id for s in sessions}
    every = idx.episodes()
    eps = [e for e in every if e.workspace_id == workspace_id and e.station_id == station_id
           and e.session_id in ids and e.derived_from is None and e.trial_plan_id is None]
    placed_from = [e for e in every if e.station_id == station_id and e.source == "sim"]
    return sessions, sorted(eps, key=lambda e: (e.start_time_ns or 0, e.session_id, e.index)), placed_from


def coverage_map(episodes: list[Any], grid: Any, placed_from: list[Any], n_next: int) -> dict[str, Any]:
    """A07's coverage over ``episodes`` laid out for a screen: rows top (largest y) to bottom, each cell with its
    count and a shade from 0 (empty) to 4 (the fullest cell). ``next``: the cells the next ``n_next`` episodes of a
    spread collection start the object in, in order, computed as ``rplat collect`` does from ``placed_from``."""
    from rplat.station.coverage import Coverage

    cov = Coverage.from_episodes(episodes, grid)
    nxt = [list(grid.cell(*xy)) for xy in Coverage.from_episodes(placed_from, grid).next_placements(n_next)]
    outlined = {tuple(c) for c in nxt}
    top = max(cov.counts.values(), default=0)
    rows = []
    for j in reversed(range(grid.ny)):
        row = []
        for i in range(grid.nx):
            n = cov.counts.get((i, j), 0)
            cx, cy = grid.center(i, j)
            row.append({"i": i, "j": j, "count": n, "shade": 0 if n == 0 else max(1, math.ceil(4 * n / top)),
                        "x": round(cx, 3), "y": round(cy, 3), "next": (i, j) in outlined})
        rows.append(row)
    return {**cov.summary(), "rows": rows, "next": nxt}


def collect_view(request: Request, p: Principal, station_id: str) -> dict[str, Any]:
    """The Collect screen: the station, its collect sessions (newest first) and the coverage map."""
    from rplat.schema import Station

    s = get(store(request, p), Station, station_id, "sta")
    found, eps, placed_from = recorded(request.app.state.platform, p.workspace_id, s.id)
    by_session: dict[str, list[Any]] = {}
    for e in eps:
        by_session.setdefault(e.session_id, []).append(e)
    sessions = []
    for ses in sorted(found, key=lambda x: (x.started_at_ns or 0, x.id), reverse=True):
        mine = by_session.get(ses.id, [])
        finished = [e for e in mine if e.end_reason == "finished"]
        teleop = sorted({lbl.split(":", 1)[1] for e in mine for lbl in e.labels if lbl.startswith("teleop:")})
        sessions.append({"id": ses.id, "started_at_ns": ses.started_at_ns, "sealed": ses.sealed,
                         "episodes": len(mine), "finished": len(finished),
                         "successes": sum(1 for e in finished if e.outcome == "success"), "teleop": teleop})
    grid = grid_of(s.name)
    finished = [e for e in eps if e.end_reason == "finished"]
    return {"station": {"id": s.id, "name": s.name, "status": s.status},
            "simulated": s.name in SIM_STATIONS, "teleops": list(TELEOPS), "max_episodes": MAX_EPISODES,
            "default_episodes": DEFAULT_EPISODES,
            "episodes": len(eps), "finished": len(finished),
            "successes": sum(1 for e in finished if e.outcome == "success"),
            "coverage": coverage_map(finished, grid, placed_from, DEFAULT_EPISODES) if grid is not None else None,
            "sessions": sessions}


class Collect(BaseModel):
    episodes: int = Field(default=DEFAULT_EPISODES, ge=1, le=MAX_EPISODES)
    teleop: str = "sim_leader"


def next_seed(platform: Any, workspace_id: str, station_id: str) -> int:
    """One past the highest initial condition seed the station's collect sessions used, so a collection never
    repeats an earlier one's scene."""
    seeds = [int(e.initial_condition.seed) for e in recorded(platform, workspace_id, station_id)[1]
             if e.initial_condition.seed is not None]
    return max(seeds, default=-1) + 1


def collect_command(*, station: str, teleop: str, episodes: int, workspace_id: str, seed: int,
                    member_id: str) -> list[str]:
    """The ``rplat collect`` command line this route runs: hands free, sim time, spread placement. The sim leader
    follows the station arm's scripted path (``--leader-scripted``): without a path the command refuses it."""
    import sys

    return [sys.executable, "-c", "from rplat.cli import main; main()", "collect", "--station", station,
            "--teleop", teleop, *(["--leader-scripted"] if teleop == "sim_leader" else []), "--episodes",
            str(episodes), "--workspace", workspace_id, "--seed", str(seed), "--placement", "spread", "--sim-time",
            "--label", f"by:{member_id}", "--json"]


def child_config(config: Any) -> str:
    """The server's own settings as an ``rplat.yaml``: ``rplat collect`` reads one from its cwd, which must not
    move it to another home or allow fakes the server refuses, so its cwd holds this one. Paths go absolute
    (the home, and a slot's ``path`` or ``root``): the command runs in another cwd."""
    import os

    import yaml

    from rplat.config import CHOOSABLE

    def absolute(v: Any) -> Any:  # read from the server's cwd, as the server read it, not the command's
        return os.path.abspath(os.path.expanduser(v)) if isinstance(v, str) and v else v

    def slot(c: Any) -> Any:
        return None if c is None else {"adapter": c.adapter, "config": {
            k: absolute(v) if k in PATH_KEYS else v for k, v in c.config.items()}}

    d: dict[str, Any] = {"home": absolute(str(config.home)), "allow_fakes": bool(config.allow_fakes),
                         "quota": {"warn_fraction": config.warn_fraction}, "sync": slot(config.sync)}
    if config.cap_bytes is not None:
        d["quota"]["cap_bytes"] = config.cap_bytes
    d.update({name: slot(getattr(config, name)) for name in CHOOSABLE})
    return yaml.safe_dump(d, sort_keys=True)


def run_collect(cmd: list[str], env: dict[str, str], config: Any) -> Any:
    """Run the command to its end with the server's settings (``child_config``, in a private cwd of its own).
    Past ``COLLECT_TIMEOUT_S`` it gets a Ctrl-C, as a person would give it (it latches System 0, seals and indexes
    its session and prints it), and only if it is still running ``STOP_GRACE_S`` later is it killed; either way
    the collection is refused as stopped, naming the session it kept if it said one."""
    import json
    import os
    import signal
    import subprocess
    import tempfile

    from rplat.config import CHOOSABLE

    env = {k: v for k, v in env.items()  # the yaml decides these, as the server's config did
           if k != "RPLAT_QUOTA_BYTES" and k not in {f"RPLAT_{n.upper()}" for n in CHOOSABLE}}
    with tempfile.TemporaryDirectory(prefix="rplat-collect-") as cwd:
        cfg = os.path.join(cwd, "rplat.yaml")
        with open(os.open(cfg, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            f.write(child_config(config))
        proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def stop() -> tuple[str, str]:
            proc.send_signal(signal.SIGINT)
            try:
                return proc.communicate(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.communicate()

        try:
            out, err = proc.communicate(timeout=COLLECT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            out, _ = stop()
            try:
                said = json.loads(out) if out.strip() else None
            except ValueError:
                said = None
            kept = (f" (session {said['session_id']} is kept)"
                    if isinstance(said, dict) and said.get("session_id") else "")
            raise Refused(f"rplat collect did not finish in {COLLECT_TIMEOUT_S:g} s and was stopped{kept}") from None
        except BaseException:
            stop()
            raise
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def collect(request: Request, p: Principal, station_id: str, body: Collect) -> dict[str, Any]:
    """Collect ``body.episodes`` episodes on a simulated station by running ``rplat collect`` itself (station check,
    System 0, the control loop, labels, gate and coverage) in a process of its own, on the server's home.

    A process of its own, not a thread of the server: a control loop runs an episode only where a stop signal
    latches its System 0 (``rplat.stop_signals``), which a request thread never has. The child has its own main
    thread and stop handler: a Ctrl-C at the server's terminal reaches it too (one process group) and it seals its
    session; a request that ends any other way stops it the same way first (``run_collect``).

    Refused (``Refused``) when the station is not one this server simulates or its name is not unique here, the
    teleop device is not a hands-free one, another collection is running, the command refuses or stops (its own
    words), or the session it reports is not in this workspace's store afterwards."""
    import json
    import os

    from rplat.schema import Session, Station

    st = store(request, p)
    s = get(st, Station, station_id, "sta")
    if s.name not in SIM_STATIONS:
        raise Refused(f"station {s.name} is not a simulated station this server runs ({', '.join(SIM_STATIONS)}); "
                      "a real station collects with a person at it")
    if len(st.find(Station, name=s.name)) != 1:  # the collect finds its station by name: it must be only this one
        raise Refused(f"station name {s.name!r} is not unique in workspace {p.workspace_id}; nothing collected")
    if body.teleop not in TELEOPS:
        raise ValueError(f"teleop must be one of {', '.join(TELEOPS)} (hands free), got {body.teleop!r}")
    platform = request.app.state.platform
    if not _RUNNING.acquire(blocking=False):
        raise Refused("another collection is running on this server; try again when it ends")
    try:
        seed = next_seed(platform, p.workspace_id, s.id)
        env = {k: v for k, v in os.environ.items() if k != "RPLAT_TOKEN"}
        env.update(RPLAT_HOME=str(platform.home), RPLAT_ALLOW_FAKES="1" if platform.config.allow_fakes else "0")
        cmd = collect_command(station=s.name, teleop=body.teleop, episodes=body.episodes,
                              workspace_id=p.workspace_id, seed=seed, member_id=p.member_id)
        done = run_collect(cmd, env, platform.config)
    finally:
        _RUNNING.release()
    try:
        out = json.loads(done.stdout) if done.stdout.strip() else None
    except ValueError:
        out = None
    if done.returncode != 0 or not isinstance(out, dict):
        why = (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]
        kept = f" (session {out.get('session_id')} is kept)" if isinstance(out, dict) and out.get("session_id") else ""
        raise Refused(f"rplat collect stopped with exit {done.returncode}: {why}{kept}")
    ses = st.try_get(Session, out.get("session_id"))
    if ses is None or ses.station_id != s.id or ses.id not in {x.id for x in recorded(platform, p.workspace_id, s.id)[0]}:
        raise Refused(f"rplat collect reported session {out.get('session_id')!r}, which is not a session of station "
                      f"{s.id} in this workspace's store")
    return {"session_id": ses.id, "station_id": s.id, "committed": out.get("committed"), "seed": seed,
            "gate_passed": out.get("gate_passed"), "coverage": out.get("coverage"),
            "episodes": [{"episode_id": e.get("episode_id"), "outcome": e.get("outcome"),
                          "end_reason": e.get("end_reason")} for e in out.get("episodes", [])]}


# ---------------------------------------------------------------- API


@router.get("/workspaces/{workspace_id}/stations/{station_id}/sessions")
def list_sessions(workspace_id: str, station_id: str, request: Request,
                  p: Principal = Depends(requires("station:read"))) -> dict[str, Any]:
    return answer(lambda: collect_view(request, p, station_id))


@router.post("/workspaces/{workspace_id}/stations/{station_id}/sessions", status_code=201)
def collect_session(workspace_id: str, station_id: str, body: Collect, request: Request,
                    p: Principal = Depends(requires("sim:run"))) -> dict[str, Any]:
    return answer(lambda: collect(request, p, station_id, body))


# ---------------------------------------------------------------- screens


@router.get("/web/workspaces/{workspace_id}/stations/{station_id}/sessions")
def collect_page(workspace_id: str, station_id: str, request: Request, done: str | None = None,
                 p: Principal = Depends(requires("station:read"))) -> Any:
    from rplat.api import web

    view = answer(lambda: collect_view(request, p, station_id))
    return web.render("collect.html", view=view, done=done if done in {x["id"] for x in view["sessions"]} else None,
                      error=None, **frame(request, p, "stations"))


@router.post("/web/workspaces/{workspace_id}/stations/{station_id}/sessions")
def collect_form(workspace_id: str, station_id: str, request: Request, episodes: int = Form(5),
                 teleop: str = Form("sim_leader"), p: Principal = Depends(requires("sim:run"))) -> Any:
    from fastapi import HTTPException
    from pydantic import ValidationError

    from rplat.api import web

    try:
        body = Collect(episodes=episodes, teleop=teleop)
        out = answer(lambda: collect(request, p, station_id, body))
    except (HTTPException, ValidationError) as e:
        if isinstance(e, HTTPException) and e.status_code == 404:
            raise
        status = e.status_code if isinstance(e, HTTPException) else 422
        why = e.detail if isinstance(e, HTTPException) else "; ".join(x["msg"] for x in e.errors())
        view = answer(lambda: collect_view(request, p, station_id))
        return web.render("collect.html", status_code=status, view=view, done=None, error=why,
                          **frame(request, p, "stations"))
    return web.redirect(f"{web.PREFIX}/workspaces/{p.workspace_id}/stations/{station_id}/sessions"
                        f"?done={out['session_id']}")
