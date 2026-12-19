"""Validity flags are facts about an episode. No derivation can drop them."""

import pytest
from pydantic import ValidationError

from rplat.schema import (
    SPLIT_ROLES,
    VALIDITY_FLAGS,
    DatasetRevision,
    Derivation,
    Episode,
    HeldOutSet,
    assert_disjoint,
    check_derivation,
    new_id,
)

WS = new_id("ws")


def episode(**kw):
    base = dict(workspace_id=WS, session_id=new_id("ses"), station_id=new_id("sta"), index=0)
    return Episode(**(base | kw))


def test_flag_vocabulary_has_the_named_flags():
    assert {"invalid", "test_only", "forced_handoff", "late_sample_dropped"} <= VALIDITY_FLAGS


def test_unknown_flag_is_refused():
    with pytest.raises(ValidationError, match="validity flag"):
        episode(validity_flags=["late_sample_droped"])


def test_derived_episode_keeps_every_flag():
    src = episode(validity_flags=["late_sample_dropped", "test_only"])
    out = src.derive(num_frames=10)
    assert out.id != src.id and out.derived_from == src.id
    assert {"late_sample_dropped", "test_only"} <= set(out.validity_flags)


def test_derivation_can_add_flags():
    src = episode(validity_flags=["late_sample_dropped"])
    out = src.derive(validity_flags=["late_sample_dropped", "recovered"])
    assert set(out.validity_flags) == {"late_sample_dropped", "recovered"}


def test_derivation_that_drops_a_flag_is_refused():
    src = episode(validity_flags=["late_sample_dropped", "invalid"])
    with pytest.raises(ValueError, match="late_sample_dropped"):
        src.derive(validity_flags=["invalid"])


def test_flags_survive_two_derivations_and_a_json_round_trip():
    src = episode(validity_flags=["forced_handoff", "late_sample_dropped"])
    mid = Episode.model_validate_json(src.derive().model_dump_json())
    out = Episode.model_validate_json(mid.derive(num_frames=3).model_dump_json())
    assert set(out.validity_flags) >= {"forced_handoff", "late_sample_dropped"}
    assert out.derived_from == mid.id and mid.derived_from == src.id


def test_check_derivation_catches_a_hand_built_copy_that_lost_flags():
    src = episode(validity_flags=["late_sample_dropped"])
    copy = episode(derived_from=src.id)  # built by hand, flags forgotten
    with pytest.raises(ValueError, match="late_sample_dropped"):
        check_derivation([src], [copy])
    check_derivation([src], [src.derive()])


def test_check_derivation_needs_the_source_of_every_derived_episode():
    src = episode()
    orphan = episode(derived_from=new_id("ep"))
    with pytest.raises(ValueError, match="source"):
        check_derivation([src], [orphan])


def test_derivation_record_names_its_sources_and_operation():
    a = new_id("ds")
    out = DatasetRevision(workspace_id=WS, name="trimmed", task_id=new_id("task"), episode_ids=[], parent_id=a)
    d = Derivation(workspace_id=WS, operation="trim_idle", source_ids=[a], output_id=out.id, params={"idle_s": 1.0})
    assert d.source_ids == (a,) and d.output_id == out.id


def test_dataset_revision_is_write_once_in_memory():
    r = DatasetRevision(workspace_id=WS, name="r1", task_id=new_id("task"), episode_ids=[])
    with pytest.raises(ValidationError):
        r.name = "r2"


def test_split_must_name_episodes_in_the_revision():
    e = new_id("ep")
    with pytest.raises(ValidationError, match="split"):
        DatasetRevision(
            workspace_id=WS,
            name="r",
            task_id=new_id("task"),
            episode_ids=[e],
            splits=[{"name": "train", "role": "train", "episode_ids": [new_id("ep")]}],
        )


def test_derive_refuses_another_workspace_or_a_fixed_field():
    src = episode(validity_flags=["invalid"])
    with pytest.raises(ValueError, match="workspace"):
        src.derive(workspace_id=new_id("ws"))
    for fixed in ("id", "derived_from", "created_at"):
        with pytest.raises(ValueError, match=fixed):
            src.derive(**{fixed: getattr(src, fixed)})
    assert src.derive(workspace_id=src.workspace_id).workspace_id == src.workspace_id


def test_check_derivation_refuses_a_reused_id_or_another_workspace():
    src = episode()
    with pytest.raises(ValueError):
        Episode.model_validate(src.model_dump() | {"derived_from": src.id})
    moved = episode(derived_from=src.id)
    with pytest.raises(ValueError, match="workspace"):
        check_derivation([src], [Episode.model_validate(moved.model_dump() | {"workspace_id": new_id("ws")})])


# ---- splits and the held-out set ----


def revision(**kw):
    return DatasetRevision(**({"workspace_id": WS, "name": "r", "task_id": TASK} | kw))


TASK = new_id("task")


def held_out(eps, **kw):
    return HeldOutSet(
        **({"workspace_id": WS, "name": "ho", "task_id": TASK, "episode_ids": eps, "locked_by": new_id("mem")} | kw)
    )


def test_split_roles_are_train_or_eval():
    assert SPLIT_ROLES == {"train", "eval"}
    e = new_id("ep")
    with pytest.raises(ValidationError, match="split role"):
        revision(episode_ids=[e], splits=[{"name": "t", "role": "test", "episode_ids": [e]}])


def test_an_episode_sits_in_one_split_only():
    e = new_id("ep")
    with pytest.raises(ValidationError, match="only one split"):
        revision(
            episode_ids=[e],
            splits=[
                {"name": "train", "role": "train", "episode_ids": [e]},
                {"name": "test", "role": "eval", "episode_ids": [e]},
            ],
        )
    with pytest.raises(ValidationError, match="only one split"):
        revision(episode_ids=[e], splits=[{"name": "train", "role": "train", "episode_ids": [e, e]}])
    with pytest.raises(ValidationError, match="names repeat"):
        revision(episode_ids=[e], splits=[{"name": "a", "role": "train"}, {"name": "a", "role": "eval"}])


def test_held_out_episode_in_a_training_split_is_refused():
    e, f = new_id("ep"), new_id("ep")
    ho = held_out([e])
    rev = revision(
        episode_ids=[e, f], held_out_set_id=ho.id, splits=[{"name": "train", "role": "train", "episode_ids": [e, f]}]
    )
    with pytest.raises(ValueError, match=e):
        assert_disjoint(rev, ho, {e: None, f: None})


def test_held_out_episode_outside_any_split_is_refused():
    e = new_id("ep")
    with pytest.raises(ValueError, match="could train"):
        assert_disjoint(revision(episode_ids=[e]), held_out([e]), {e: None})


def test_held_out_episode_only_in_an_eval_split_passes():
    e, f = new_id("ep"), new_id("ep")
    ho = held_out([e])
    rev = revision(
        episode_ids=[e, f],
        held_out_set_id=ho.id,
        splits=[
            {"name": "train", "role": "train", "episode_ids": [f]},
            {"name": "score", "role": "eval", "episode_ids": [e]},
        ],
    )
    assert_disjoint(rev, ho, {e: None, f: None})
    assert rev.episodes_in("train") == (f,)


def test_assert_disjoint_checks_the_pinned_set_and_workspace():
    e = new_id("ep")
    with pytest.raises(ValueError, match="pins"):
        assert_disjoint(revision(episode_ids=[], held_out_set_id=new_id("ho")), held_out([e]), {})
    with pytest.raises(ValueError, match="workspace"):
        assert_disjoint(revision(episode_ids=[]), held_out([e], workspace_id=new_id("ws")), {})
