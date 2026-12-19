"""Builds what the A10 tests share: scripted sim6 sessions, a revision with norm stats, a trained checkpoint."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rplat.data.derive import RevisionRecipe, revise
from rplat.data.index import Index
from rplat.data.revision import Datasets
from rplat.improve.checkpoint import TrainRecipe
from rplat.platform import Platform
from rplat.schema import new_id
from rplat.station import snapshot as snap
from rplat.station.discovery import SimWiring
from rplat.station.loop import ensure_task, run_sim_session

WS = snap.LOCAL_WORKSPACE_ID
RATE = 30.0


def recipe_dict(**over: Any) -> dict[str, Any]:
    d = {
        "name": "bc-test",
        "trainer": "bc",
        "policy": "bc_mlp",
        "compute": "local",
        "max_seconds": 120,
        "execution": {"horizon": 10, "steps_per_call": 5},
        "train": {"seed": 0, "steps": 150, "batch_size": 64, "lr": 0.003, "hidden": [32, 32]},
    }
    for k, v in over.items():
        if k in ("horizon", "steps_per_call"):
            d["execution"][k] = v
        elif k in d["train"]:
            d["train"][k] = v
        else:
            d[k] = v
    return d


def recipe(**over: Any) -> TrainRecipe:
    return TrainRecipe.from_dict(recipe_dict(**over))


def record(
    platform: Platform,
    *,
    sessions: int,
    per_session: int,
    episode_s: float = 2.0,
    seed0: int = 0,
    threaded: bool = False,
) -> list[Any]:
    out = []
    for k in range(sessions):
        r = run_sim_session(
            platform,
            SimWiring(control_hz=RATE),
            episodes=per_session,
            workspace_id=WS,
            allow_fakes=True,
            sim_time=True,
            threaded=threaded,
            seed=seed0 + k * per_session,
            episode_s=episode_s,
            policy_name="scripted",
        )
        assert r.stopped is None, r.stopped
        out.append(r)
    return out


def datasets(platform: Platform) -> Datasets:
    return Datasets.from_platform(platform, index=Index(platform.home / "index"))


def build_revision(
    platform: Platform,
    session_ids: Sequence[str],
    *,
    name: str = "a10",
    steps: Sequence[dict] | None = None,
    held_out: dict | None = None,
    member: str | None = None,
):
    task = ensure_task(platform.meta, WS)
    steps = list(steps) if steps is not None else [{"step": "integrity"}, {"step": "curate"}, {"step": "stats"}]
    d = {"name": name, "task": task.id, "sessions": list(session_ids), "steps": steps}
    if held_out:
        d["held_out"] = held_out
    return revise(datasets(platform), RevisionRecipe.from_dict(d), member_id=member)


@dataclass
class Trained:
    platform: Platform
    sessions: list[Any]
    revised: Any
    outcome: Any
    member: str


def train_small(home: Path, *, sessions: int = 3, per_session: int = 1, **over: Any) -> Trained:
    from rplat.improve.checkpoint import train_checkpoint

    p = Platform.ephemeral(home)
    rs = record(p, sessions=sessions, per_session=per_session)
    rev = build_revision(p, [r.session_id for r in rs])
    member = new_id("mem")
    out = train_checkpoint(p, revision_id=rev.revision.id, recipe=recipe(**over), member_id=member)
    return Trained(p, rs, rev, out, member)


# ---------------------------------------------------------------- a control loop on sim6 with any policy


@dataclass
class Rig:
    loop: Any
    robot: Any
    s0: Any
    writer: Any
    path: Path
    clock: Any
    start: list


def loop_rig(
    dirpath: Path,
    policy: Any,
    checkpoint: Any,
    *,
    rate: float = RATE,
    steps_per_call: int | None = None,
    episode_s: float = 1.0,
    sim_latency_s: Any = 0.0,
    sensors: bool = False,
) -> Rig:
    """A ``ControlLoop`` on a fresh sim6 arm in sim time (inline calls), recording to a new session file."""
    from rplat import slots
    from rplat.adapters.robot.sim6 import HOME
    from rplat.data.session import SessionMeta, SessionWriter
    from rplat.safety import System0
    from rplat.station.limits import limits_from_profile, safety_profile
    from rplat.station.loop import ControlLoop, LoopSettings, SimClock

    clock = SimClock()
    robot = slots.create("robot", "sim6", role="follower", control_hz=rate, clock=clock.seconds)
    robot.connect()
    sens = None
    if sensors:
        sens = slots.create("sensors", "sim", robot=robot, rate_hz=rate, clock=clock.seconds)
        sens.open()
    profile = safety_profile(robot.equipment(), {"safe_pose": HOME})
    limits = limits_from_profile(profile, robot.equipment())
    path = Path(dirpath) / f"{new_id('ses')}.mcap"
    ses = new_id("ses")
    meta = SessionMeta(
        session_id=ses,
        workspace_id=WS,
        station_id=new_id("sta"),
        snapshot_id=new_id("snap"),
        snapshot_digest="0" * 64,
        mode="sim",
        planner_adapter="none",
        started_at_ns=clock.mono_ns() + clock.offset_ns,
    )
    writer = SessionWriter(path, meta, clock_ns=lambda: clock.mono_ns() + clock.offset_ns)
    holder: dict[str, Any] = {}
    s0 = System0(
        robot,
        limits,
        station_id=meta.station_id,
        workspace_id=WS,
        session_id=ses,
        clock_ns=clock.mono_ns,
        on_event=lambda e: holder["l"].on_system0_event(e) if "l" in holder else None,
    )
    spc = steps_per_call if steps_per_call is not None else checkpoint.execution.steps_per_call
    loop = ControlLoop(
        robot=robot,
        system0=s0,
        policy=policy,
        writer=writer,
        profile=profile,
        settings=LoopSettings(rate_hz=rate, steps_per_call=spc, episode_s=episode_s),
        clock=clock,
        checkpoint=checkpoint,
        sensors=sens,
        threaded=False,
        sim_latency_s=sim_latency_s,
    )
    holder["l"] = loop
    start = list(HOME)
    return Rig(loop, robot, s0, writer, path, clock, start)


def run_one(rig: Rig, seed: int, task_id: str | None = None) -> Any:
    from rplat.schema import InitialCondition

    ic = InitialCondition(seed=seed, arm_start={"follower": rig.start})
    return rig.loop.run_episode(ic, source="sim", task_id=task_id)


# ---------------------------------------------------------------- fixtures (imported by the conftests that use them)

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_stations():
    from rplat.safety import reset_stations

    reset_stations()
    yield
    reset_stations()


@pytest.fixture(scope="session")
def golden(tmp_path_factory) -> Trained:
    """One small trained checkpoint per test session: three one-episode scripted sim6 sessions, a revision with norm
    stats, 150 training steps."""
    from rplat.safety import reset_stations

    reset_stations()
    t = train_small(tmp_path_factory.mktemp("a10") / "home")
    reset_stations()
    return t


@pytest.fixture
def trained(golden, tmp_path) -> Trained:
    """The golden home copied: a test may tamper with its blobs and records without touching the others."""
    import shutil

    home = tmp_path / "home"
    shutil.copytree(golden.platform.home, home)
    return Trained(Platform.ephemeral(home), golden.sessions, golden.revised, golden.outcome, golden.member)
