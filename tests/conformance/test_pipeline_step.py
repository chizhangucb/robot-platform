"""Pipeline step conformance: pure, complete, never passes an invalid episode, derivations traced."""

import pytest
from harness import lacks, needs, slot_targets

from rplat.schema import Episode, new_id
from rplat.slots import StepOutput

pytestmark = slot_targets("pipeline_step")

WS = new_id("ws")


def inputs():
    ses, sta = new_id("ses"), new_id("sta")
    eps = [
        Episode(workspace_id=WS, session_id=ses, station_id=sta, index=i, num_frames=n, source="sim")
        for i, n in enumerate((10, 50, 1, 30))
    ]
    eps.append(
        Episode(workspace_id=WS, session_id=ses, station_id=sta, index=4, num_frames=40, validity_flags=("invalid",))
    )
    return eps


@pytest.fixture
def run(adapter):
    eps = inputs()
    before = [e.model_dump_json() for e in eps]
    out = adapter.run(eps, adapter.example_params())
    assert [e.model_dump_json() for e in eps] == before, "a step must not change its input"
    return eps, out


def test_operation_is_named(adapter):
    assert adapter.OPERATION and adapter.VERSION >= 1


def test_every_input_is_kept_or_dropped_with_a_reason(run):
    eps, out = run
    assert isinstance(out, StepOutput)
    ids = {e.id for e in eps}
    assert set(out.kept) | set(out.dropped) == ids
    assert not set(out.kept) & set(out.dropped)
    assert len(out.kept) == len(set(out.kept))
    assert all(isinstance(r, str) and r for r in out.dropped.values())


def test_invalid_episodes_never_go_on(run):
    eps, out = run
    invalid = {e.id for e in eps if "invalid" in e.validity_flags}
    assert not invalid & set(out.kept)
    assert not invalid & {d.derived_from for d in out.derived}


def test_same_input_same_output(adapter, run):
    eps, out = run
    assert adapter.run(eps, adapter.example_params()) == out


def test_derivations_are_traced(adapter, run):
    needs(adapter, "derives")
    eps, out = run
    ids = {e.id for e in eps}
    assert out.derived
    for d in out.derived:
        assert d.derived_from in ids and d.id not in ids and d.workspace_id == WS


def test_no_derivations_without_the_capability(adapter, run):
    lacks(adapter, "derives")
    assert run[1].derived == ()
