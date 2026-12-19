"""Skills conformance: a skill only proposes chunks in its spec, refuses bad starts, and finishes."""

import math

import numpy as np
import pytest
from harness import slot_targets
from policy_inputs import zeros_for

from rplat.slots import PolicyInput, SkillSpec, SkillStep

pytestmark = slot_targets("skills")
MAX_STEPS = 1000


def args_for(adapter, spec: SkillSpec) -> dict:
    dim = adapter.action_spec(spec.name).dim
    return {p: [0.05] * dim for p in spec.params}


def test_skills_are_listed_with_specs(adapter):
    skills = adapter.skills()
    assert skills and len({s.name for s in skills}) == len(skills)
    for s in skills:
        assert adapter.action_spec(s.name).dim >= 1 and adapter.observation_spec(s.name)


def test_unknown_skill_and_missing_args_are_refused(adapter):
    with pytest.raises(KeyError):
        adapter.start("no_such_skill", {})
    for s in adapter.skills():
        if s.params:
            with pytest.raises(ValueError):
                adapter.start(s.name, {})


def test_step_without_a_skill_is_refused(adapter):
    with pytest.raises(RuntimeError):
        adapter.step(PolicyInput(observations={}))


@pytest.mark.parametrize("which", range(4))
def test_each_skill_runs_to_done(adapter, which):
    skills = adapter.skills()
    if which >= len(skills):
        pytest.skip("fewer skills")
    s = skills[which]
    adapter.start(s.name, args_for(adapter, s))
    inp = zeros_for(adapter.observation_spec(s.name))
    key = next(iter(inp.observations))
    names = adapter.action_spec(s.name).names
    for _ in range(MAX_STEPS):
        st = adapter.step(inp)
        assert isinstance(st, SkillStep)
        if st.done:
            assert st.chunk is None and isinstance(st.ok, bool)
            return
        assert list(st.chunk.names) == names and all(math.isfinite(x) for x in st.chunk.data)
        last_row = np.asarray(st.chunk.row(st.chunk.horizon - 1), dtype=np.float32)
        if last_row.shape == np.asarray(inp.observations[key]).shape:
            inp = PolicyInput(observations={**inp.observations, key: last_row})
    pytest.fail(f"skill {s.name} did not finish in {MAX_STEPS} steps")
