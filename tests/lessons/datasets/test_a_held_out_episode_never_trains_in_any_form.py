"""Lesson: a score on episodes the model trained on is a lie. Once an episode is held out it must stay out of
training in every form it can come back in: itself, a trim of it, and a revision made before it was locked."""
import pytest

from rplat import slots
from rplat.data.loader import training_view
from rplat.data.revision import REFUSAL_EVENT, RevisionRefused, add_episodes, lock_held_out
from rplat.schema import Event


def test_the_episode_its_trim_and_an_older_revision_are_all_refused(world, spec):
    ids = [e for _ in range(4) for e in world.add([spec() for _ in range(2)])]  # four sessions, two episodes each
    older = world.revise([{"step": "curate"}]).revision  # made before anything was held out
    held = lock_held_out(world.ds, workspace_id=older.workspace_id, task_id=world.task, member_id=world.member,
                         episode_ids=ids[:1])
    assert set(held.episode_ids) == set(ids[:2])  # one episode held out holds its whole session out
    newer = world.revise([{"step": "curate"}, {"step": "split"}]).revision
    assert not set(held.episode_ids) & set(newer.episodes_in("train"))
    training_view(world.ds, newer)  # the new revision is fine, and the held-out ones are only scored

    with pytest.raises(RevisionRefused, match="held-out"):  # 1. the episode itself, added to a revision
        add_episodes(world.ds, newer, [ids[0]])
    files = {s.id: str(world.ds.session_path(s.id)) for s in world.index.sessions()}
    (trim,) = slots.create("pipeline_step", "trim_idle").run([world.ds.episode(ids[1])], {"sessions": files}).derived
    world.platform.meta.put(trim)
    with pytest.raises(RevisionRefused, match="held-out"):  # 2. a trim of it
        add_episodes(world.ds, newer, [trim.id])
    with pytest.raises(RevisionRefused, match="held-out"):  # 3. its sibling from the same session
        add_episodes(world.ds, newer, [ids[1]])
    with pytest.raises(RevisionRefused, match="held-out"):  # 4. the revision made before the lock
        training_view(world.ds, older)

    log = world.platform.meta.find(Event, type=REFUSAL_EVENT)
    assert len(log) == 3 and all(e.severity == "warn" for e in log)
