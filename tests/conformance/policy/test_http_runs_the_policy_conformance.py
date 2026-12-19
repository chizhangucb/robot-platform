"""The generic remote policy (``policy:http``) runs every section of the policy conformance test over the wire.

The registered ``http`` target in ``test_policy.py`` skips (it needs a running policy server). Here the same tests
run against the fake server (``fake_remote``) on a unix socket, one target per kind of served policy, so each
section runs where its capability is served and its ``lacks`` side runs where it is not:

- ``fake_futures``: chunks, language, history and predicted futures, all through the client;
- ``bc_mlp``: chunks only (``save`` never crosses the wire, so the client refuses it);
- ``scripted``: chunks only, a policy with state between calls (``reset`` must reach the server).
"""

import contextlib

import pytest
from harness import Target
from test_policy import *  # noqa: F403 - every section of the policy conformance test, run on the targets below

from rplat import slots
from rplat.adapters.policy.fake_remote import FakeRemoteServer
from rplat.adapters.policy.http import HttpPolicy, connect


def _served(name: str, **kw):
    @contextlib.contextmanager
    def factory(workdir):
        with FakeRemoteServer(slots.create("policy", name, **kw), address="unix") as server:
            client = connect(server.url)
            try:
                yield client
            finally:
                client.close()

    return factory


TARGETS = [
    Target("http_fake_futures", HttpPolicy, HttpPolicy.for_conformance, network=False, available=lambda: (True, "")),
    Target("http_bc_mlp", HttpPolicy, _served("bc_mlp"), network=False, available=lambda: (True, "")),
    Target(
        "http_scripted",
        HttpPolicy,
        _served("scripted", waypoints=[[0.0] * 6, [0.3] * 6]),
        network=False,
        available=lambda: (True, ""),
    ),
]

pytestmark = pytest.mark.parametrize("adapter", [pytest.param(t, id=t.id) for t in TARGETS], indirect=True)


SERVED = {
    "http_fake_futures": {"chunks", "language", "history", "predicted_futures"},
    "http_bc_mlp": {"chunks"},
    "http_scripted": {"chunks"},
}


def test_each_client_states_exactly_what_its_server_serves(adapter, request):
    assert set(type(adapter).CAPABILITIES) == SERVED[request.node.callspec.id] | {"remote"}
    assert adapter.manifest().flag_only == {"remote"}  # remote stays flag only (ADR 0010): no slot section for it
