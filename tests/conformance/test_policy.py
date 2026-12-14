"""Policy conformance: specs (ADR 0008), chunks that match them, inputs checked, capabilities honest."""
import dataclasses
import math

import numpy as np
import pytest
from harness import lacks, needs, slot_targets
from policy_inputs import zeros_for

from rplat.schema import ActionChunk, ActionSpec, ObservationPart
from rplat.slots import Unsupported

pytestmark = slot_targets("policy")


@pytest.fixture
def policy(adapter):
    adapter.load(None)
    adapter.reset()
    return adapter


def test_specs_are_well_formed(policy):
    obs = policy.observation_spec()
    assert obs and all(isinstance(p, ObservationPart) for p in obs)
    assert len({p.key for p in obs}) == len(obs)
    spec = policy.action_spec()
    assert isinstance(spec, ActionSpec) and spec.dim == len(spec.names)


def test_infer_returns_a_chunk_in_the_spec(policy):
    chunk = policy.infer(zeros_for(policy.observation_spec()))
    assert isinstance(chunk, ActionChunk)
    assert list(chunk.names) == policy.action_spec().names
    assert chunk.dt > 0 and all(math.isfinite(x) for x in chunk.data)
    if not policy.has("chunks"):
        assert chunk.horizon == 1


def test_same_input_after_reset_gives_the_same_chunk(policy):
    inp = zeros_for(policy.observation_spec())
    a = policy.infer(inp)
    policy.reset()
    assert policy.infer(inp) == a


def test_missing_observation_is_refused(policy):
    inp = zeros_for(policy.observation_spec())
    for key in inp.observations:
        less = dict(inp.observations)
        del less[key]
        with pytest.raises(ValueError):
            policy.infer(dataclasses.replace(inp, observations=less))


def test_wrong_shape_or_nan_is_refused(policy):
    inp = zeros_for(policy.observation_spec())
    for p in policy.observation_spec():
        if p.kind == "language" or not p.shape:
            continue
        bad = dict(inp.observations)
        bad[p.key] = np.zeros(tuple(n + 1 for n in p.shape), dtype=np.asarray(inp.observations[p.key]).dtype)
        with pytest.raises(ValueError):
            policy.infer(dataclasses.replace(inp, observations=bad))
        if np.asarray(inp.observations[p.key]).dtype.kind == "f":
            nan = dict(inp.observations)
            nan[p.key] = np.full(p.shape, np.nan, dtype=np.float32)
            with pytest.raises(ValueError):
                policy.infer(dataclasses.replace(inp, observations=nan))


def test_chunks(policy):
    needs(policy, "chunks")
    assert policy.infer(zeros_for(policy.observation_spec())).horizon >= 1


def test_language(policy):
    needs(policy, "language")
    assert any(p.kind == "language" for p in policy.observation_spec())
    spec = policy.observation_spec()
    assert policy.infer(zeros_for(spec, "go forward")) != policy.infer(zeros_for(spec, "go back"))


def test_save_and_load_round_trip(policy, tmp_path):
    needs(policy, "save")
    path = str(tmp_path / "ck")
    inp = zeros_for(policy.observation_spec())
    before = policy.infer(inp)
    policy.save(path)
    policy.load(path)
    policy.reset()
    assert policy.infer(inp) == before


def test_no_save_is_refused(policy, tmp_path):
    lacks(policy, "save")
    with pytest.raises(Unsupported):
        policy.save(str(tmp_path / "ck"))
