"""A seeded store for the web app: one small v0 round on sim6, run through the same functions as ``rplat demo``
(a starting checkpoint, then ``run_round``), once per test process, copied for any test that writes.

People: ``eng`` is an Engineer and Operator of sim6 in the round's workspace (added by its local owner, its Admin,
through ``Access.add_member``), ``op`` only an Operator of sim6, ``out`` a person who is no member there.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent" / "fence"))  # fence_kit: the fast runner

from web_kit import HOSTILE, WS, Site, build_site  # noqa: E402


@pytest.fixture(scope="session")
def seeded_home(tmp_path_factory) -> Path:
    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli.demo import starter_recipe
    from rplat.data.index import Index
    from rplat.improve.round import RoundSettings, RoundStopped, run_round, start_station
    from rplat.platform import Platform
    from rplat.safety import reset_stations

    home = tmp_path_factory.mktemp("web") / "home"
    plat = Platform.ephemeral(home)
    with Index(plat.home / "index").locked():
        member = ensure_local_owner(plat.meta)
    reset_stations()
    try:
        start_station(plat, member_id=member, workspace_id=WS, recipe=starter_recipe(), episodes=2, allow_fakes=True)
        try:
            run_round(
                plat, member_id=member, workspace_id=WS, allow_fakes=True, settings=RoundSettings(episodes=3, pairs=2)
            )
        except RoundStopped:  # two pairs may decide nothing; the round's records are what the pages show
            pass
    finally:
        reset_stations()
    return home


@pytest.fixture(scope="session")
def site(seeded_home) -> Site:
    """The seeded store served read-only: tests that write use ``fresh_site``."""
    return build_site(seeded_home)


@pytest.fixture
def fresh_site(seeded_home, tmp_path) -> Site:
    home = tmp_path / "home"
    shutil.copytree(seeded_home, home)
    return build_site(home)


@pytest.fixture(scope="session")
def screens_home(seeded_home, tmp_path_factory) -> Path:
    """C10: the seeded store and, on top, what the remaining screens show, each made by the function its command
    calls: ten stations from one template over two sites (``rplat fleet create``), an acceptance report on sim6
    (``rplat accept``), an Experimenter run with the fast runner and the fake model whose first reply is hostile
    (``rplat experiment run``), a stored recipe (``rplat recipe add``) and two tool calls an agent made with hostile
    text in them (as the MCP server logs them)."""
    import json

    from fence_kit import FastRunner, start_run

    from rplat.api.local_owner import ensure_local_owner
    from rplat.cli.demo import starter_recipe
    from rplat.data.index import Index
    from rplat.eval import acceptance as acc
    from rplat.eval.regression import RegressionSuite
    from rplat.fleet.template import create_fleet, save_template, template_from_wiring
    from rplat.improve.recipe import store_recipe
    from rplat.platform import Platform
    from rplat.safety import reset_stations
    from rplat.schema import Judge
    from rplat.station.discovery import SimWiring

    home = tmp_path_factory.mktemp("screens") / "home"
    shutil.copytree(seeded_home, home)
    plat = Platform.ephemeral(home)
    with Index(plat.home / "index").locked():
        member = ensure_local_owner(plat.meta)
    reset_stations()
    try:
        t = save_template(plat.meta, template_from_wiring(WS, "sim cell", SimWiring(), allow_fakes=True))[0]
        create_fleet(plat, workspace_id=WS, template=t, n=10, sites=["north", "south"], allow_fakes=True)
        rep = acc.build_report(
            plat,
            station="sim6",
            workspace_id=WS,
            wiring=SimWiring(station="sim6"),
            suite=RegressionSuite(cases=2, episode_s=6.0, min_success=0.01),
            allow_fakes=True,
        )
        acc.write_report(plat, rep)
    finally:
        reset_stations()
    store_recipe(plat.meta, WS, starter_recipe())
    judge = next((j.id for j in plat.meta.find(Judge) if j.workspace_id == WS and j.kind == "ground_truth"), None)
    if judge is None:
        judge = plat.meta.put(Judge(workspace_id=WS, name="sim truth", kind="ground_truth", adapter="sim_truth")).id
    hostile = json.dumps(
        {"tool": "run_round_v1", "args": {"config": {"steps": 400, "lr": 0.001}, "hypothesis": HOSTILE}}
    )
    start_run(plat, member, judge, runner=FastRunner(plat, rates={}), replies=[hostile])
    agent_calls(plat)
    agent_motion(plat, member)
    fleet_run_and_rollout(plat, member, t)
    return home


def fleet_run_and_rollout(plat, member: str, t) -> None:
    """A fleet run of the ten stations (``rplat fleet run``), then two of them given the starting checkpoint (as
    ``rplat promote`` does) and the round's checkpoint rolled out to them (``rplat rollout start``)."""
    from typer.testing import CliRunner

    from rplat.cli import build_app
    from rplat.fleet.template import wiring_for
    from rplat.improve.promote import history, promote
    from rplat.safety import reset_stations
    from rplat.schema import Checkpoint, Round, Station

    env = {
        "RPLAT_HOME": str(plat.home),
        "RPLAT_ALLOW_FAKES": "1",
        "NO_COLOR": "1",
        "COLUMNS": "200",
        "RPLAT_TOKEN": None,
        "RPLAT_LOGIN": None,
    }
    r = CliRunner().invoke(build_app(), ["fleet", "run", "-t", t.name, "-n", "2", "--episode-s", "2"], env=env)
    assert r.exit_code == 0, r.output
    sim6 = next(s for s in plat.meta.find(Station, name="sim6") if s.workspace_id == WS)
    rnd = next(x for x in plat.meta.find(Round) if x.workspace_id == WS)
    start = history(plat.meta, WS, sim6.id).runnable("sim6")[0]  # what sim6 runs: the starting checkpoint
    for name in (f"{t.name}-01", f"{t.name}-02"):
        reset_stations()
        promote(
            plat, start, station=name, member_id=member, workspace_id=WS, wiring=wiring_for(t, name), allow_fakes=True
        )
    reset_stations()
    (plat.home / "improve.yaml").write_text(
        "regression: {metric: success_rate, max_drop: 0.1, pairs: 1, episode_s: 1.0}\n"
    )
    candidate = (
        rnd.checkpoint_id
        if rnd.checkpoint_id != start
        else next(c.id for c in plat.meta.find(Checkpoint) if c.workspace_id == WS and c.id != start)
    )
    r = CliRunner().invoke(
        build_app(),
        ["rollout", "start", candidate, "-t", t.name, "--station", f"{t.name}-01", "--station", f"{t.name}-02"],
        env=env,
    )
    reset_stations()
    assert r.exit_code in (0, 3), r.output  # done, or rolled back on a regression: either is a real rollout


def agent_calls(plat) -> None:
    """Three calls to sim6's tool server as an agent makes them (``CellToolServer.call``, which logs each): one
    answered, one whose instruction is hostile text, one naming a tool that is hostile text (refused)."""
    from rplat.agent.cell import Cell
    from rplat.agent.permissions import KeyStore
    from rplat.agent.server import CallRefused, CellToolServer
    from rplat.station.discovery import SimWiring

    keys = KeyStore(plat.home)
    key = keys.issue(level="R1", station="sim6", workspace_id=WS, name="screens test")[1]
    server = CellToolServer(Cell(plat, wiring=SimWiring(), workspace_id=WS, allow_fakes=True, episode_s=2.0), keys)
    server.call(key, "cell_status_v1")
    for tool, args in (("plan_task_v1", {"instruction": HOSTILE}), (HOSTILE, {})):
        try:
            server.call(key, tool, args)
        except CallRefused:
            pass


def agent_motion(plat, member: str) -> None:
    """Two motions an agent wrote for sim6 (``rplat motion submit``), each dry-run and stored as an artifact: one out
    and back along shoulder_pan that the local owner approved (``rplat motion review --approve``), and one whose note
    is hostile text, not reviewed."""
    import json

    from rplat.agent import motion as M
    from rplat.agent.permissions import KeyStore
    from rplat.schema import Station
    from rplat.station.discovery import SimWiring
    from rplat.station.snapshot import current_snapshot

    key = KeyStore(plat.home).issue(level="R1", station="sim6", workspace_id=WS, name="motion agent")[1]
    sim6 = next(s for s in plat.meta.find(Station, name="sim6") if s.workspace_id == WS)
    snap = current_snapshot(plat.meta, sim6)
    start = [float(x) for x in snap.safety_profile["start_pose"]]
    joints = list(M.arm_device(snap, "follower").joint_names)
    shas = []
    for note, dx in (("pan out and back", 0.1), (HOSTILE, 0.05)):
        doc = {
            "format": M.FORMAT,
            "version": 1,
            "station": "sim6",
            "arm": "follower",
            "joints": joints,
            "units": "rad",
            "speed": 0.5,
            "waypoints": [[round(start[0] + dx, 6), *start[1:]], start],
            "note": note,
        }
        shas.append(
            M.submit(
                plat, SimWiring(), json.dumps(doc).encode(), key=key, workspace_id=WS, allow_fakes=True, episode_s=4.0
            )["sha256"]
        )
    M.review(plat, shas[0], member_id=member, workspace_id=WS, approve=True, env={})


@pytest.fixture(scope="session")
def screens(screens_home) -> Site:
    return build_site(screens_home)
