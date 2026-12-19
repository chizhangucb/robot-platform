"""Lesson: while a person pauses, syncs the leader to the follower, blends or rewinds, the arm is being moved
for the sake of the handover and not to show the task. A policy trained on those frames learns the handover."""
from rplat.data.loader import training_view
from rplat.data.stats import verify_stats
from rplat.schema.vocab import NON_TRAINING_PHASES


def test_a_takeover_with_every_handover_phase_trains_only_on_the_rest(world, spec):
    phases = dict(enumerate(["autonomous", "takeover_start", "pause", "sync", "blend", "correcting", "rewind",
                             "handback"]))
    world.add([spec(lead=0, move=8, trail=0, phases=phases)])
    done = world.revise([{"step": "curate"}, {"step": "split", "params": {"eval_fraction": 0.0}}, {"step": "stats"}])
    view = training_view(world.ds, done.revision)
    frames = list(view.frames())
    assert {f.takeover_phase for f in frames} == {"autonomous", "takeover_start", "correcting", "handback"}
    assert not {f.takeover_phase for f in frames} & NON_TRAINING_PHASES
    art = verify_stats(world.ds, done.stats, done.revision)
    assert art["count"][0] == len(frames) == 4  # the stats do not see them either
