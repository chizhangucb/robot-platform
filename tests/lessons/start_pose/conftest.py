import pytest

from rplat import slots
from rplat.adapters.robot.sim6 import HOME, SCRIPTED_SPEED, SCRIPTED_WAYPOINTS
from rplat.data.session import SessionMeta, SessionReader, SessionWriter
from rplat.safety import System0, reset_stations
from rplat.schema import new_id
from rplat.station.limits import limits_from_profile, safety_profile
from rplat.station.loop import ControlLoop, LoopSettings, SimClock, checkpoint_for

RATE = 50.0


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


class Bench:
    """A sim6 arm behind System 0 and a control loop running the scripted baseline, in sim time."""

    def __init__(self, tmp_path, *, auto_home=True, settings=None):
        self.clock = SimClock()
        self.robot = slots.create("robot", "sim6", control_hz=RATE, clock=self.clock.seconds)
        self.robot.connect()
        eq = self.robot.equipment()
        self.profile = safety_profile(eq, {"safe_pose": HOME, **(settings or {})})
        self.path = tmp_path / "s.mcap"
        meta = SessionMeta(session_id=new_id("ses"), workspace_id=new_id("ws"), station_id=new_id("sta"),
                           snapshot_id=new_id("snap"), snapshot_digest="0" * 64, mode="sim", planner_adapter="none",
                           started_at_ns=self.clock.ns + self.clock.offset_ns)
        self.writer = SessionWriter(self.path, meta, clock_ns=lambda: self.clock.ns + self.clock.offset_ns)
        self.s0 = System0(self.robot, limits_from_profile(self.profile, eq), station_id=meta.station_id,
                          workspace_id=meta.workspace_id, clock_ns=self.clock.mono_ns)
        self.policy = slots.create("policy", "scripted", waypoints=SCRIPTED_WAYPOINTS, speed=SCRIPTED_SPEED,
                                   dt=1 / RATE)
        ck = checkpoint_for(self.policy, "scripted", 5, task_id=new_id("task"), workspace_id=meta.workspace_id)
        self.loop = ControlLoop(robot=self.robot, system0=self.s0, policy=self.policy, writer=self.writer,
                                profile=self.profile, clock=self.clock, checkpoint=ck, threaded=False,
                                settings=LoopSettings(rate_hz=RATE, episode_s=0.3, auto_home=auto_home))
        self.loop.setup()

    def read(self):
        self.writer.close()
        return SessionReader(self.path)


@pytest.fixture
def bench(tmp_path):
    return lambda **kw: Bench(tmp_path, **kw)
