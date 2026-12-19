"""System 0 untouched: a real (small) run on sim6, through the platform's own runner, sends every arm command
through System 0, and the Experimenter's modules build no robot and no write boundary of their own."""

from __future__ import annotations

import ast
from pathlib import Path

import rplat
from rplat.agent import experimenter as X
from rplat.station.snapshot import LOCAL_WORKSPACE_ID as WS

MINE = ("agent/fence.py", "agent/experimenter.py", "agent/grid.py", "cli/experiment.py")


def test_a_real_run_sends_every_arm_command_through_system0(tmp_path, monkeypatch):
    from rplat.cli.demo import _setup, starter_recipe
    from rplat.improve.round import start_station
    from rplat.safety import System0
    from rplat.station import loop

    monkeypatch.setenv("RPLAT_HOME", str(tmp_path / "home"))
    platform, member, ws = _setup(tmp_path / "home")
    start_station(
        platform,
        member_id=member,
        workspace_id=ws,
        recipe=starter_recipe(),
        episodes=2,
        episode_s=2.0,
        allow_fakes=True,
    )
    seen = {"sessions": 0, "starts": 0, "commands": 0}
    real_session, real_start, real_command = loop.run_sim_session, System0.start, System0.command

    def session(*a, **kw):
        seen["sessions"] += 1
        return real_session(*a, **kw)

    def start(self, *a, **kw):
        seen["starts"] += 1
        return real_start(self, *a, **kw)

    def command(self, *a, **kw):
        seen["commands"] += 1
        return real_command(self, *a, **kw)

    monkeypatch.setattr(loop, "run_sim_session", session)
    monkeypatch.setattr(System0, "start", start)
    monkeypatch.setattr(System0, "command", command)
    rep = X.start(
        platform,
        X.ExperimentSettings(
            budget=1, space={"steps": [50], "lr": [0.003]}, selection_episodes=1, pairs=1, episode_s=2.0
        ),
        member_id=member,
        workspace_id=WS,
        allow_fakes=True,
        agent=X.FakeExperimenterModel(),
    )
    # one baseline episode and one per round: every one a session through the station's checked path
    assert seen["sessions"] == 1 + 2
    assert seen["starts"] == seen["sessions"] and seen["commands"] > 0
    assert all(a["budget_used"] == 1 for a in rep["arms"].values()) and rep["finished"]
    assert all(r["status"] == "done" for a in rep["arms"].values() for r in a["rounds"])


def test_the_experimenter_never_reaches_a_robot_or_system0_itself():
    root = Path(rplat.__file__).parent
    for rel in MINE:
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                names = [a.name for a in node.names]
                assert not (mod or "").startswith(("rplat.adapters", "rplat.safety")), (rel, mod)
                assert "System0" not in names and "SimRobot" not in names, (rel, names)
