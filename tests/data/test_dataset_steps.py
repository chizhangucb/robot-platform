"""The pipeline steps: trim idle, curate, mix, split. Each is pure, accounts for every input, and drops the invalid."""

import pytest
from dataset_helpers import EpSpec, World

from rplat import slots
from rplat.schema import Episode, new_id


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def step(name):
    return slots.create("pipeline_step", name)


def sessions(world):
    return {s.id: str(world.ds.session_path(s.id)) for s in world.index.sessions()}


def test_trim_idle_cuts_the_still_ends_and_keeps_the_pad(world):
    (ep,) = world.add([EpSpec(lead=20, move=30, trail=12)])
    src = world.index.episode(ep)
    out = step("trim_idle").run([src], {"sessions": sessions(world), "pad_frames": 2})
    (d,) = out.derived
    assert out.kept == (ep,) and d.derived_from == ep and d.session_id == src.session_id
    assert d.num_frames == 30 + 2 * 2  # the moving steps plus the pad either side
    assert src.start_time_ns < d.start_time_ns and d.end_time_ns < src.end_time_ns
    assert src.num_frames == 20 + 30 + 12  # the source is not touched


def test_trim_idle_is_repeatable_and_its_id_names_the_source_and_the_settings(world):
    (ep,) = world.add([EpSpec()])
    src, files = world.index.episode(ep), sessions(world)
    a = step("trim_idle").run([src], {"sessions": files, "pad_frames": 2})
    b = step("trim_idle").run([src], {"sessions": files, "pad_frames": 2})
    c = step("trim_idle").run([src], {"sessions": files, "pad_frames": 3})
    assert a == b and a.derived[0].id != c.derived[0].id


def test_trim_idle_drops_an_episode_with_no_motion_and_names_why(world):
    still, moving = world.add([EpSpec(lead=20, move=0, trail=0), EpSpec()])
    eps = [world.index.episode(i) for i in (still, moving)]
    out = step("trim_idle").run(eps, {"sessions": sessions(world)})
    assert out.kept == (moving,) and "no motion" in out.dropped[still]


def test_trim_idle_keeps_every_validity_flag_and_refuses_an_unknown_setting(world):
    (ep,) = world.add([EpSpec()])
    src = world.index.episode(ep).model_copy(update={"validity_flags": ("needs_review",)})
    out = step("trim_idle").run([src], {"sessions": sessions(world)})
    assert out.derived[0].validity_flags == ("needs_review",)
    with pytest.raises(ValueError, match="unknown parameter"):
        step("trim_idle").run([src], {"sessions": sessions(world), "idle_spead": 1})


def test_trim_idle_drops_an_episode_whose_raw_file_it_was_not_given(world):
    (ep,) = world.add([EpSpec()])
    out = step("trim_idle").run([world.index.episode(ep)], {"sessions": {}})
    assert out.kept == () and "no raw file" in out.dropped[ep]


def episode(**kw):
    base = dict(
        workspace_id=new_id("ws"),
        session_id=new_id("ses"),
        station_id=new_id("sta"),
        index=0,
        num_frames=20,
        source="sim",
    )
    return Episode(**(base | kw))


def test_curate_applies_each_rule_and_names_it():
    eps = [
        episode(index=0, outcome="success"),
        episode(index=1, outcome="failure"),
        episode(index=2, num_frames=2, outcome="success"),
        episode(index=3, outcome="success", validity_flags=("incomplete",)),
        episode(index=4, source="real", outcome="success"),
    ]
    out = step("curate").run(eps, {"outcomes": ["success"], "min_frames": 5, "sources": ["sim"]})
    assert out.kept == (eps[0].id,)
    assert "outcome failure" in out.dropped[eps[1].id] and "fewer than 5" in out.dropped[eps[2].id]
    assert "incomplete" in out.dropped[eps[3].id] and "source real" in out.dropped[eps[4].id]


def test_mix_stores_the_weights_of_the_sources_present_and_drops_the_rest():
    eps = [episode(index=0, source="real"), episode(index=1, source="sim"), episode(index=2, source="generated")]
    out = step("mix").run(eps, {"weights": {"real": 1.0, "sim": 0.25}})
    assert out.kept == (eps[0].id, eps[1].id) and out.artifacts["mix"] == {"real": 1.0, "sim": 0.25}
    assert "no weight" in out.dropped[eps[2].id]


def sessions_of(n, per=3, trims=True):
    """n sessions of ``per`` captured episodes each, and a trim of each."""
    ids = [new_id("ses") for _ in range(n)]
    roots = [episode(index=i, session_id=ids[i // per]) for i in range(n * per)]
    out = list(roots)
    if trims:
        out += [episode(index=1000 + i, session_id=r.session_id, derived_from=r.id) for i, r in enumerate(roots)]
    return roots, out


def sides(out):
    side = {}
    for s in out.artifacts["splits"]:
        for e in s["episode_ids"]:
            side[e] = s["name"]
    return side


def test_split_puts_a_whole_session_on_one_side_trims_included():
    roots, eps = sessions_of(10)
    out = step("split").run(eps, {"eval_fraction": 0.3, "seed": 3})
    side = sides(out)
    by_session = {}
    for e in eps:
        by_session.setdefault(e.session_id, set()).add(side[e.id])
    assert all(len(v) == 1 for v in by_session.values())
    assert {"train", "eval"} == set(side.values())
    assert sum(1 for v in by_session.values() if v == {"eval"}) == 3
    assert out.artifacts["splits"] == step("split").run(eps, {"eval_fraction": 0.3, "seed": 3}).artifacts["splits"]


def test_split_refuses_train_and_eval_from_a_single_session_with_a_clear_message():
    _, eps = sessions_of(1)
    with pytest.raises(ValueError, match="unit of separation is the raw session"):
        step("split").run(eps, {"eval_fraction": 0.5})
    assert step("split").run(eps, {"eval_fraction": 0.0}).artifacts["eval"] == 0  # all train is fine
    assert step("split").run(eps, {"eval_fraction": 1.0}).artifacts["train"] == 0  # all eval is fine


@pytest.mark.parametrize("flag", ["invalid", "test_only", "forced_handoff"])
def test_split_refuses_invalid_test_only_and_forced_handoff_episodes(flag):
    ok, bad = episode(index=0), episode(index=1, validity_flags=(flag,))
    out = step("split").run([ok, bad], {"eval_fraction": 0.0})
    assert out.kept == (ok.id,) and flag in out.dropped[bad.id]
    assert bad.id not in {e for s in out.artifacts["splits"] for e in s["episode_ids"]}


def test_split_sets_held_out_episodes_aside_for_the_runner():
    ok, held = episode(index=0), episode(index=1)
    out = step("split").run([ok, held], {"eval_fraction": 0.0, "held_out": [held.id]})
    assert out.kept == (ok.id,) and "held out" in out.dropped[held.id]


def test_split_sets_a_held_out_session_aside_whole():
    ok, sib = episode(index=0), episode(index=1)  # sib is not itself held out, but its session is
    out = step("split").run([ok, sib], {"eval_fraction": 0.0, "held_sessions": [sib.session_id]})
    assert out.kept == (ok.id,) and "held out" in out.dropped[sib.id]
