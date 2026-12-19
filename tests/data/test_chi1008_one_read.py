"""CHI-1008: the rights rule reads the stores once per call, not several times per episode.

On main ``licence_problem`` read the index about seven times per episode (each copy, its root, its licence row, its
decisions, each a fresh read of the whole table), and the per-read checks of a ``TrainingView`` repeated it, so the
cost grew with index size times episode count: at 40 episodes TrainingView, export and the A10 train job ran 1.4x
to 4.8x slower than without the rights check. Now ``rplat.data.rights.RightsRead`` makes each read once for one
call: a call over many episodes (``training_licence_problems``, a grant, an export pass) shares one, and each
per-episode check (``use_problem``, ``export_decision``) makes one of its own, so a refusal written between two
episodes still binds the next. These tests count the index reads the rights code makes.
"""

import inspect
from pathlib import Path

import pytest
from dataset_helpers import EpSpec, World
from export_helpers import allow

from rplat.data import rights as R
from rplat.data.export.base import export_decision
from rplat.data import index as I
from rplat.data.index import Index
from rplat.data.loader import training_view
from rplat.data.revision import RevisionRefused, training_licence_problems, use_problem

RIGHTS = str(Path(R.__file__))
INDEX = str(Path(I.__file__))


def _by_rights(stack) -> bool:
    """Whether a snapshot was asked for by ``rplat.data.rights`` itself: the first frame outside the index module.
    A rights frame further up (``settled`` wraps the export's own decision) does not make the export's reads its own."""
    return next((f.filename for f in stack if f.filename != INDEX), None) == RIGHTS


STEP_NS = 33_333_333


@pytest.fixture
def world(tmp_path):
    """Three sessions of two episodes, licensed and allowed, and a revision whose episodes derive from them."""
    w = World(tmp_path / "w")
    ids = []
    for k in range(3):
        ids += w.add([EpSpec(lead=6, move=30, trail=6) for _ in range(2)], name=f"s{k}", step_ns=STEP_NS)
    allow(w, ids, ("lerobot",))
    w.rev = w.revise([{"step": "trim_idle"}, {"step": "curate"}]).revision
    w.ids = ids
    assert all(w.ds.episode(e).derived_from for e in w.rev.episode_ids)  # every one walks a chain to its root
    return w


@pytest.fixture
def reads(monkeypatch):
    """Index table reads, split by who made them: ``rights`` for one made inside ``rplat.data.rights``."""
    got = {"rights": 0, "all": 0}
    real = Index.snapshot

    def counting(self, *a, **k):
        got["all"] += 1
        if _by_rights(inspect.stack(context=0)[1:8]):
            got["rights"] += 1
        return real(self, *a, **k)

    monkeypatch.setattr(Index, "snapshot", counting)
    got["reset"] = lambda: got.update(rights=0, all=0)
    return got


def test_training_licence_problems_reads_the_index_once_for_every_episode(world, reads):
    reads["reset"]()
    assert training_licence_problems(world.ds, world.rev) == []
    assert reads["rights"] == 1, reads  # main: 9 per episode


def test_one_licence_check_reads_the_index_once(world, reads):
    eid = world.rev.episode_ids[0]
    reads["reset"]()
    assert R.licence_problem(world.ds, eid) is None
    assert reads["rights"] == 1, reads


def test_a_per_read_check_reads_the_index_once_for_its_episodes_and_the_licence(world, reads):
    """``use_problem`` (every episode boundary of a ``TrainingView``) walks the chain and checks the licence from
    one read of the index."""
    eid = world.rev.episode_ids[0]
    reads["reset"]()
    assert use_problem(world.ds, world.rev, eid) is None
    assert reads["all"] == 1, reads  # main: 13


def test_a_training_view_reads_the_index_once_per_episode_check(world, reads):
    view = training_view(world.ds, world.rev)
    reads["reset"]()
    n = sum(1 for _ in view.frames())
    assert n > 0
    assert reads["all"] == 2 * len(view.episodes), reads  # one check before each episode and one after it


def test_a_grant_of_many_episodes_reads_the_rights_once(world, reads):
    admin, meta = _admin(world), world.platform.meta
    reads["reset"]()
    world.index.decide_export(world.ids[:1], "gr00t", allow=True, member_id=admin, meta=meta)
    one = reads["rights"]
    reads["reset"]()
    world.index.decide_export(world.ids, "rlds", allow=True, member_id=admin, meta=meta)
    assert one == reads["rights"] == 1, (one, reads)  # main: grows with the episodes granted


def test_one_export_decision_reads_the_rights_once_for_its_whole_chain(world, reads):
    eid = world.rev.episode_ids[0]
    reads["reset"]()
    d = export_decision(world.ds, eid, "lerobot")
    assert d["allowed"], d
    assert len(d["chain"]) == 2 and reads["rights"] == 1, reads  # main: 7 for a derived episode and its root


def test_an_export_makes_at_most_one_rights_read_per_call(world, monkeypatch, tmp_path):
    """Every call the export makes into the rights rule (each ``export_decision``, each ``use_problem``, the view's
    licence check) reads the index at most once, whatever the chain: never once per copy or per source."""
    import collections

    from rplat.data import revision
    from rplat.data.export import base, export_revision

    calls, made = collections.Counter(), collections.Counter()
    for name, mods in (
        ("export_decision", (base,)),
        ("use_problem", (revision, base)),
        ("training_licence_problems", (revision,)),
    ):
        real = getattr(revision if name != "export_decision" else base, name)

        def wrapped(*a, _real=real, _name=name, **k):
            calls[_name] += 1
            return _real(*a, **k)

        for mod in mods:  # the loader imports from revision at each call; base holds its own name
            monkeypatch.setattr(mod, name, wrapped)
    real_snap = Index.snapshot

    def counting(self, *a, **k):
        stack = inspect.stack(context=0)[1:12]
        if _by_rights(stack[:7]):
            caller = next(f.function for f in stack if f.filename != RIGHTS)
            made[caller] += 1
        return real_snap(self, *a, **k)

    monkeypatch.setattr(Index, "snapshot", counting)
    done = export_revision(world.ds, world.rev, "lerobot", tmp_path / "lr")
    assert done.episodes == len(world.rev.episode_ids)
    assert calls["export_decision"] >= 2 * done.episodes and calls["use_problem"] >= 2 * done.episodes, calls
    assert set(made) <= {"export_decision", "use_problem", "training_licence_problems"}, made
    for name, n in made.items():
        assert n <= calls[name], (name, made, calls)  # main: about 7 per export_decision of a derived episode


def test_a_refusal_written_between_two_episodes_still_binds_the_next(world):
    """One read per call, never one per view: a licence decision undone after the first episode refuses the second."""
    from export_helpers import side_door_license

    view = training_view(world.ds, world.rev)
    first, second = view.episodes[0], view.episodes[1]
    assert view.episode_frames(first)
    side_door_license(world.index, world.ds.episode(second.id).derived_from, "MIT", member_id="mem_nobody")
    with pytest.raises(RevisionRefused, match="has no recorded decision"):
        view.episode_frames(second)


def test_a_shared_read_never_passes_a_licence_row_written_after_it(world):
    """Grok self-check: a pass shares one read, but ``export_decision`` reads each copy fresh. A licence row written
    past ``add_label`` after the read was made (no record behind it) must refuse, as a fresh read does."""
    from export_helpers import side_door_license

    eid = world.rev.episode_ids[0]
    root = world.ds.episode(eid).derived_from
    read = R.RightsRead(world.ds)
    assert export_decision(world.ds, eid, "lerobot", read)["allowed"]  # the read is made and used
    side_door_license(world.index, root, "MIT", member_id="mem_someone")
    world.ds.refresh()
    fresh = export_decision(world.ds, eid, "lerobot")
    shared = export_decision(world.ds, eid, "lerobot", read)
    assert not fresh["allowed"] and "has no recorded decision" in fresh["reason"], fresh
    assert not shared["allowed"] and shared["reason"] == fresh["reason"], shared


def _admin(world):
    from export_helpers import admin_of

    return admin_of(world.platform.meta, world.ws)
