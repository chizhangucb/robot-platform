"""Lesson (frame provenance): control source and phase on every frame; pause, sync and blend frames never train,
the person's takeover frames do."""

from takeover_kit import ROLE, ScriptedOperator, rig, ticks

from rplat.data.loader import read_tracks
from rplat.schema.vocab import NON_TRAINING_PHASES

WANT = {
    "autonomous": {"policy", "scripted_skill"},  # scripted_skill: the auto-home tick before the episode opens
    "sync": {"scripted_skill"},
    "pause": {"scripted_skill"},
    "blend": {"human", "policy"},
    "takeover_start": {"human"},
    "correcting": {"human"},
    "handback": {"human"},
}


def test_every_frame_names_its_phase_and_source_and_only_takeover_frames_train(tmp_path):
    r = rig(tmp_path, operator=ScriptedOperator(1.0, 1.0), episode_s=5.0)
    r.run()
    rows = ticks(r.read())
    assert {x["phase"] for x in rows} == set(WANT)
    for x in rows:
        assert x["source"] in WANT[x["phase"]], x
        assert (x["call"] != "") == (x["source"] == "policy"), x  # a policy frame names its call; nothing else does
    arm = read_tracks(r.path).arms[ROLE]
    ok = arm.trainable(0, len(arm.phase))
    for phase, trains in zip(arm.phase, ok):
        assert bool(trains) == (phase not in NON_TRAINING_PHASES), phase
    assert {p for p, t in zip(arm.phase, ok) if t} == {"autonomous", "takeover_start", "correcting", "handback"}
    assert {p for p, t in zip(arm.phase, ok) if not t} == {"sync", "pause", "blend"}
