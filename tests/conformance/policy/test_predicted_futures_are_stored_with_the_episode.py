"""Predicted futures, stored with the episode (ADR 0011, B01): a policy that declares ``predicted_futures`` runs on
a station, and every chunk's predicted states and predicted camera frames are in the session file under the call
that made them, readable back through the normal reader: an episode's frames name their policy calls, and each call's
futures are found by its id, the frame bytes decode to the picture the policy predicted.

The policy runs in this process and behind the fake policy server (``policy:http``), so the remote path stores them
the same way. The station is the sim6 control loop rig of ``tests/station`` (sim time, real System 0).
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "station"))

from loop_kit import RATE, ROLE, rig  # noqa: E402

from rplat.adapters.policy.fake_remote import FakeRemoteServer  # noqa: E402
from rplat.adapters.policy.http import connect  # noqa: E402
from rplat.adapters.robot.sim6 import HOME  # noqa: E402
from rplat.data.session import PREDICTED_STATES, predicted_image_topic  # noqa: E402
from rplat.safety import reset_stations  # noqa: E402
from rplat.schema import ActionChunk, ActionPart, ActionSpec, InitialCondition, ObservationPart  # noqa: E402
from rplat.schema import PredictedFrame, PredictedStates  # noqa: E402
from rplat.slots import Policy, check_input  # noqa: E402

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CAM = "cam_overhead"
SIZE = (120, 160, 3)  # the sim sensors' default picture


def png(img) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(out, format="PNG")
    return out.getvalue()


def unpng(data: bytes):
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)))


class Foresight(Policy):
    """Holds HOME; predicts its own rows as states, and the overhead camera's next picture: the last one it saw
    with its call count written into the corner, so every predicted frame is a different picture."""

    CAPABILITIES = frozenset({"chunks", "language", "history", "predicted_futures"})
    HORIZON = 10
    horizon, dt = HORIZON, 1 / RATE  # what the rig's checkpoint states (loop_kit, checkpoint_for)

    def __init__(self):
        self.calls = 0
        self.predicted: list[bytes] = []

    def observation_spec(self):
        return (ObservationPart(key=f"{ROLE}/joint_states", kind="joint_state", role=ROLE, shape=(6,), history=2),
                ObservationPart(key=CAM, kind="image", role=CAM, shape=SIZE),
                ObservationPart(key="instruction", kind="language"))

    def action_spec(self):
        return ActionSpec(parts=[ActionPart(arm=ROLE, space="joint_position", reference="absolute", units="rad",
                                            components=JOINTS)])

    def load(self, artifact_path):
        pass

    def reset(self):
        self.calls = 0

    def infer(self, inp):
        check_input(self.observation_spec(), inp)
        self.calls += 1
        rows = np.tile(np.asarray(HOME, float), (self.HORIZON, 1))
        names = tuple(self.action_spec().names)
        data = tuple(float(x) for x in rows.ravel())
        img = np.array(inp.observations[CAM], copy=True)
        img[:4, :4, 0] = self.calls % 256
        img[:4, :4, 1] = len(self.predicted) % 256
        body = png(img)
        self.predicted.append(body)
        return ActionChunk(names=names, horizon=self.HORIZON, dt=1 / RATE, data=data,
                           predicted_states=PredictedStates(names=names, horizon=self.HORIZON, dt=1 / RATE, data=data),
                           predicted_frames=(PredictedFrame(role=CAM, offset=self.HORIZON - 1, format="png",
                                                            data=body),))


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


@pytest.fixture(params=["in_process", "http"])
def runs(request):
    """(the policy the station runs, the policy that predicts)."""
    policy = Foresight()
    if request.param == "in_process":
        yield policy, policy
        return
    with FakeRemoteServer(policy, address="unix") as server:
        client = connect(server.url)
        assert client.has("predicted_futures") and client.has("history") and client.has("language")
        assert client.horizon == policy.horizon  # the server states it (protocol 2)
        client.dt = policy.dt  # the rig's checkpoint reads it off the policy
        yield client, policy
        client.close()


def test_every_call_of_an_episode_has_its_futures_stored_and_readable(tmp_path, runs):
    station_policy, predictor = runs
    r = rig(tmp_path, station_policy, episode_s=0.3, sensors=True)
    for seed in (0, 1):
        r.loop.run_episode(InitialCondition(seed=seed, arm_start={ROLE: list(HOME)}))
    r.writer.close()
    rd = r.read()

    topics = {s.topic for s in rd.streams()}
    assert {PREDICTED_STATES, predicted_image_topic(CAM)} <= topics  # streams of the session: the index lists them

    chunks = {m.data["policy_call_id"]: m for m in rd.messages(["/policy/chunk"])}
    states = {m.data["policy_call_id"]: m for m in rd.messages([PREDICTED_STATES])}
    frames = {m.data["policy_call_id"]: m for m in rd.messages([predicted_image_topic(CAM)])}
    assert chunks and set(states) == set(chunks) == set(frames)

    by_episode: dict[str, set[str]] = {}
    for f in rd.frames():
        if f.episode_id and f.policy_call_id:
            by_episode.setdefault(f.episode_id, set()).add(f.policy_call_id)
    assert len(by_episode) == 2  # both episodes ran policy rows
    for episode, calls in by_episode.items():
        for call in calls:  # every call an episode ran has its futures, found by the call's id
            s, f, c = states[call], frames[call], chunks[call]
            assert s.data["data"] == c.data["data"] and s.data["names"] == c.data["names"]
            assert s.data["horizon"] == Foresight.HORIZON and s.log_time_ns == c.log_time_ns
            assert f.data["offset"] == Foresight.HORIZON - 1 and f.data["format"] == "png"
            assert f.data["dt"] == pytest.approx(1 / RATE)
            assert unpng(bytes(f.data["data"])).shape == SIZE

    stored = {bytes(f.data["data"]) for f in frames.values()}
    assert stored <= set(predictor.predicted)  # the bytes the policy predicted, unchanged by the wire or the file
    assert len(stored) == len(frames)  # one distinct picture per call
