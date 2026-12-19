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
        lead = (p.history,) if p.history > 1 else ()
        bad[p.key] = np.zeros(lead + tuple(n + 1 for n in p.shape), dtype=np.asarray(inp.observations[p.key]).dtype)
        with pytest.raises(ValueError):
            policy.infer(dataclasses.replace(inp, observations=bad))
        if np.asarray(inp.observations[p.key]).dtype.kind == "f":
            nan = dict(inp.observations)
            nan[p.key] = np.full(lead + tuple(p.shape), np.nan, dtype=np.float32)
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


def test_predicted_futures(policy):
    needs(policy, "predicted_futures")
    chunk = policy.infer(zeros_for(policy.observation_spec()))
    assert chunk.predicted_states is not None or chunk.predicted_frames
    if chunk.predicted_states is not None:
        assert chunk.predicted_states.dt > 0 and all(math.isfinite(x) for x in chunk.predicted_states.data)
        assert all("/" in n for n in chunk.predicted_states.names)  # <role>/<name>, as in chunks
    for f in chunk.predicted_frames:
        assert f.offset < max(chunk.horizon, chunk.predicted_states.horizon if chunk.predicted_states else 1)


def test_no_predicted_futures_means_none_returned(policy):
    lacks(policy, "predicted_futures")
    chunk = policy.infer(zeros_for(policy.observation_spec()))
    assert chunk.predicted_states is None and chunk.predicted_frames == ()


def test_history(policy):
    needs(policy, "history")
    spec = policy.observation_spec()
    deep = [p for p in spec if p.history > 1]
    assert deep, "capability history needs an observation part with history above 1"
    inp = zeros_for(spec)
    for p in deep:  # one sample where the spec asks for several is refused
        short = dict(inp.observations)
        short[p.key] = np.asarray(inp.observations[p.key])[-1]
        with pytest.raises(ValueError):
            policy.infer(dataclasses.replace(inp, observations=short))
    older = dict(inp.observations)
    for p in deep:  # the older samples are read, not ignored
        a = np.array(inp.observations[p.key], copy=True)
        a[0] = 1
        older[p.key] = a
    assert policy.infer(dataclasses.replace(inp, observations=older)) != policy.infer(inp)


def test_no_history_means_one_sample(policy):
    lacks(policy, "history")
    assert all(p.history == 1 for p in policy.observation_spec())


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
