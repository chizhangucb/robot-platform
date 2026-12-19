"""The training view and the model-free loader audit."""

import numpy as np
import pytest
from dataset_helpers import EpSpec, World

from rplat.data.loader import audit_view, training_view
from rplat.data.revision import RevisionRefused
from rplat.schema.vocab import NON_TRAINING_PHASES

N = 40  # steps of the default episode: 8 + 30 + 8 = 46


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_a_clean_episode_gives_every_step_as_one_frame(world):
    world.add([EpSpec(lead=4, move=10, trail=4)])
    view = training_view(world.ds, world.revise([{"step": "curate"}]).revision)
    frames = list(view.frames())
    assert len(frames) == len(view) == 18
    assert [f.step for f in frames] == sorted(f.step for f in frames) and len({f.step for f in frames}) == 18
    assert all(len(f.state) == 3 and len(f.action) == 3 for f in frames)


def test_pause_sync_blend_and_rewind_frames_never_reach_a_training_view(world):
    phases = {
        i: p for i, p in zip(range(2, 10), ["pause", "pause", "sync", "sync", "blend", "blend", "rewind", "rewind"])
    }
    assert set(phases.values()) == NON_TRAINING_PHASES
    world.add([EpSpec(lead=2, move=20, trail=2, phases=phases)])
    rev = world.revise([{"step": "curate"}]).revision
    view = training_view(world.ds, rev)
    frames = list(view.frames())
    assert len(frames) == 24 - 8
    assert not {f.takeover_phase for f in frames} & NON_TRAINING_PHASES
    assert audit_view(world.ds, rev).dropped_frames == 8


def test_frames_the_stop_latch_made_never_train(world):
    world.add([EpSpec(lead=0, move=10, trail=0, control={3: "safety_override", 4: "safety_override"}, latch=[3, 4, 5])])
    view = training_view(world.ds, world.revise([{"step": "curate"}]).revision)
    assert len(list(view.frames())) == 10 - 3


def test_the_view_holds_only_the_train_split_and_each_frame_carries_its_mix_weight(world):
    for _ in range(8):  # eight sessions: the split is by session
        world.add([EpSpec(source="sim")])
    rev = world.revise(
        [
            {"step": "mix", "params": {"weights": {"sim": 0.5}}},
            {"step": "split", "params": {"eval_fraction": 0.4, "seed": 5}},
        ]
    ).revision
    view = training_view(world.ds, rev)
    assert {e.id for e in view.episodes} == set(rev.episodes_in("train")) and rev.episodes_in("eval")
    assert {f.weight for f in view.frames()} == {0.5}
    assert not {f.episode_id for f in view.frames()} & set(rev.episodes_in("eval"))


def test_the_view_refuses_a_revision_with_a_held_out_episode(world):
    ids = world.add([EpSpec() for _ in range(4)])
    from rplat.data.revision import lock_held_out

    rev = world.revise([{"step": "curate"}]).revision
    lock_held_out(
        world.ds, workspace_id=rev.workspace_id, task_id=world.task, member_id=world.member, episode_ids=[ids[0]]
    )
    with pytest.raises(RevisionRefused, match="held-out"):
        training_view(world.ds, rev)
    report = audit_view(world.ds, rev)
    assert not report.ok and report.findings[0].check == "revision"


def test_a_clean_revision_passes_the_audit(world):
    for _ in range(5):
        world.add([EpSpec() for _ in range(2)])
    done = world.revise([{"step": "trim_idle"}, {"step": "curate"}, {"step": "split"}, {"step": "stats"}])
    from rplat.data.stats import stats_for

    report = audit_view(world.ds, done.revision, stats=stats_for(world.ds, done.revision), recompute_stats=True)
    assert report.ok, report.render()
    assert report.episodes == len(done.revision.episodes_in("train")) and report.frames > 0


def test_the_audit_reports_an_episode_it_cannot_read(world):
    world.add([EpSpec() for _ in range(3)])
    rev = world.revise([{"step": "curate"}]).revision
    (path,) = {str(p) for p in world.ds.paths.values()}
    world.ds.paths = {k: world.home / "gone.mcap" for k in world.ds.paths}
    report = audit_view(world.ds, rev)
    assert not report.ok and {f.check for f in report.findings} <= {"read", "revision"}
    assert path


def test_the_loader_reads_a_recording_the_frame_record_would_refuse(world, tmp_path):
    """A policy step with no call id breaks ``Frame``; the first sim6 recordings have exactly that."""
    from dataset_helpers import record_session

    from rplat.data.session import SessionReader

    spec = EpSpec(lead=0, move=6, trail=0, control={i: "policy" for i in range(6)})
    path, _ = record_session(tmp_path / "x.mcap", [spec])
    with pytest.raises(ValueError):
        list(SessionReader(path).frames())
    world.add([spec])
    view = training_view(world.ds, world.revise([{"step": "curate"}]).revision)
    frames = list(view.frames())
    assert [f.control_source for f in frames] == ["policy"] * 6
    assert np.isfinite([f.action for f in frames]).all()


def test_a_zero_weight_is_kept_and_a_source_missing_from_the_mix_is_an_error_not_one(world):
    from rplat.schema import DatasetRevision

    world.add([EpSpec(source="sim")])
    world.add([EpSpec(source="real")])
    rev = world.revise([{"step": "mix", "params": {"weights": {"sim": 1.0, "real": 0.0}}}]).revision
    assert rev.mix == {"sim": 1.0, "real": 0.0}  # the zero is stored; it is not "no weight"
    assert {world.ds.episode(e).source for e in rev.episode_ids} == {"sim"}  # a zero weight trains nothing
    bad = DatasetRevision.model_validate({**rev.model_dump(), "mix": {"real": 1.0}})
    view = training_view(world.ds, rev, check=False)
    view.revision = bad  # a mix with no weight for the sim source
    with pytest.raises(ValueError, match="no weight"):
        list(view.frames())


def test_the_view_reads_a_validity_flag_set_after_it_was_asked_for_without_a_refresh(world):
    for _ in range(3):
        world.add([EpSpec()])
    rev = world.revise([{"step": "curate"}]).revision
    training_view(world.ds, rev)
    world.index.add_label(rev.episode_ids[0], "validity_flag", "invalid")  # no ds.refresh()
    with pytest.raises(RevisionRefused, match="invalid"):
        training_view(world.ds, rev)
