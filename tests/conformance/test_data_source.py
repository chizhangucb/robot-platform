"""Data source conformance: episodes respect the limit, times rise, words come from the vocabularies."""

import math

import pytest
from harness import lacks, needs, slot_targets

from rplat.schema.vocab import CONTROL_SOURCES, EPISODE_SOURCES
from rplat.slots import SourceEpisode

pytestmark = slot_targets("data_source")


def episodes(adapter, n=2):
    return list(adapter.episodes(n))


def test_limit_is_respected(adapter):
    assert len(episodes(adapter, 1)) <= 1
    assert episodes(adapter, 0) == []


def test_episodes_are_well_formed(adapter):
    eps = episodes(adapter)
    assert eps
    for ep in eps:
        assert isinstance(ep, SourceEpisode) and ep.source in EPISODE_SOURCES
        assert ep.frames
        times = [f.time_ns for f in ep.frames]
        assert all(b > a for a, b in zip(times, times[1:])), "frame times must rise"
        assert all(f.control_source in CONTROL_SOURCES for f in ep.frames)


def test_actions(adapter):
    needs(adapter, "actions")
    for ep in episodes(adapter):
        assert ep.action_names and len(set(ep.action_names)) == len(ep.action_names)
        for f in ep.frames:
            assert f.action is not None and len(f.action) == len(ep.action_names)
            assert all(math.isfinite(x) for x in f.action)


def test_no_actions_means_none(adapter):
    lacks(adapter, "actions")
    assert all(f.action is None for ep in episodes(adapter) for f in ep.frames)


def test_rights(adapter):
    needs(adapter, "rights")
    for ep in episodes(adapter):
        assert ep.rights.get("license") and ep.rights.get("origin")


def test_no_rights_claimed_without_the_capability(adapter):
    lacks(adapter, "rights")
    if any(ep.rights for ep in episodes(adapter)):
        pytest.fail("episodes carry rights but the manifest does not declare 'rights'")
