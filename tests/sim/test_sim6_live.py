"""A04 live proof: 500 ticks of the scripted policy through System 0 on sim6, three camera PNGs, the judge's outcome.

    RPLAT_PROOF_DIR=docs/proofs/a04 uv run pytest tests/sim/test_sim6_live.py -s    # keeps the PNGs there

Pass: the ball is visible in every PNG and the judge reports the outcome. The three cameras are captured at tick 360,
and the overhead again at tick 500. The PNGs come from the MuJoCo renderer when
this machine has a GL context, else from the flat renderer.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from cells import ball_pixels
from PIL import Image
from sim6_loop import make_station, run_scripted

from rplat import slots
from rplat.safety import reset_stations
from rplat.slots import Evidence

TICKS = 500
SHOT_TICK = 360  # all three cameras see the ball here: the hand has put it in the tray and is coming away
SIZE = (480, 640)  # rows, columns


@pytest.fixture(autouse=True)
def clean_stations():
    reset_stations()
    yield
    reset_stations()


def test_500_ticks_under_the_scripted_policy_three_pngs_and_the_judge(tmp_path):
    out = Path(os.environ.get("RPLAT_PROOF_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    name = "mujoco" if slots.get("renderer", "mujoco").available()[0] else "flat"
    draw = slots.create("renderer", name)
    clock, robot, s0, policy = make_station()
    shots: dict[str, Path] = {}

    def save(cam: str, tick: int) -> Path:
        path = out / f"sim6_{cam}_tick{tick}.png"
        Image.fromarray(draw.render(robot, cam, SIZE[1], SIZE[0])).save(path, format="PNG")
        return path

    def on_tick(i: int) -> None:
        if i + 1 == SHOT_TICK:
            for cam in ("overhead", "front", "wrist"):
                shots[cam] = save(cam, SHOT_TICK)

    run_scripted(robot, s0, policy, clock, TICKS, {"seed": 1}, on_tick=on_tick)
    assert s0.counts["commands"] == TICKS and not s0.latched and robot.fault is None
    final = save("overhead", TICKS)  # the end state, arm back at rest

    visible = {}
    for cam, path in {**shots, "overhead_final": final}.items():
        back = np.asarray(Image.open(path))  # what a reader of the PNG sees
        assert back.shape == (SIZE[0], SIZE[1], 3)
        visible[cam] = int(ball_pixels(back).sum())
        assert visible[cam] >= 50, f"ball not visible in {cam}: {visible}"
    assert set(shots) == {"overhead", "front", "wrist"}

    verdict = slots.create("judge", "sim_truth").judge(Evidence("ep_0000000000000010", "ball_into_tray", robot.truth()))
    assert verdict.outcome == "success", verdict
    print(
        f"\nlive: {TICKS} ticks, {s0.counts['commands']} System 0 commands, clamps "
        f"{ {k: v for k, v in s0.counts.items() if k != 'commands'} }"
    )
    print(f"live: renderer {name}, ball pixels {visible}, PNGs in {out}")
    print(f"live: judge {verdict.outcome} (confidence {verdict.confidence}): {verdict.reason}")
