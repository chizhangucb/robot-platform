"""The openpi and GR00T clients (B03) run every section of the policy conformance test over their vendor wires.

The registered ``openpi`` and ``gr00t`` targets in ``test_policy.py`` skip (each needs a running server). Here the
same tests run against the fake servers (``tests/adapters/fake_servers``), which speak the vendor wire formats with
rplat profile 1, one target per kind of served policy, so each section runs where its capability is served and its
``lacks`` side runs where it is not:

- ``fake_futures``: chunks, language (openpi ``prompt``, GR00T ``language.task``), history and an image; its
  predicted futures do not cross these wires, so the client lacks ``predicted_futures``;
- ``bc_mlp``: chunks only (``save`` never crosses the wire);
- ``scripted``: chunks only, a policy with state between calls (``reset`` must reach the server: openpi by a new
  connection, GR00T by its ``reset`` endpoint).

GR00T runs once with main's array encoding (msgpack_numpy) and once with the release tags' (``as_npy``).
"""

import contextlib

import pytest
from fake_servers.gr00t_server import FakeGr00tServer
from fake_servers.openpi_server import FakeOpenpiServer
from harness import Target
from test_policy import *  # noqa: F403 - every section of the policy conformance test, run on the targets below

from rplat import slots
from rplat.adapters.policy.gr00t import Gr00tPolicy
from rplat.adapters.policy.openpi import OpenpiPolicy

SERVED = {"fake_futures": {}, "bc_mlp": {}, "scripted": {"waypoints": [[0.0] * 6, [0.3] * 6]}}


def openpi_keys(spec):
    return {p.key: "prompt" if p.kind == "language" else f"observation/{p.key}" for p in spec}


def gr00t_keys(spec):
    mod = {"language": "language", "image": "video"}
    return {p.key: f"{mod.get(p.kind, 'state')}.{p.key.replace('/', '_')}" for p in spec}


def _policy(name):
    p = slots.create("policy", name, **SERVED[name])
    p.load(None)
    return p


def settings(p, keys):
    return {
        "observation_spec": p.observation_spec(),
        "action_spec": p.action_spec(),
        "horizon": p.horizon,
        "dt": getattr(p, "dt", None) or 0.05,
        "keys": keys,
    }


def _openpi(name):
    @contextlib.contextmanager
    def factory(workdir):
        p = _policy(name)
        keys = openpi_keys(p.observation_spec())
        with FakeOpenpiServer(p, keys) as server:
            client = OpenpiPolicy.connect(server.url, **settings(p, keys))
            try:
                yield client
            finally:
                client.close()

    return factory


def _gr00t(name, encoding):
    @contextlib.contextmanager
    def factory(workdir):
        p = _policy(name)
        keys, action_keys = gr00t_keys(p.observation_spec()), [["arm", 5], ["gripper", 1]]
        with FakeGr00tServer(p, keys, action_keys, encoding=encoding) as server:
            client = Gr00tPolicy.connect(server.url, action_keys=action_keys, **settings(p, keys))
            try:
                yield client
            finally:
                client.close()

    return factory


def _ready():
    return True, ""


TARGETS = [Target(f"openpi_{n}", OpenpiPolicy, _openpi(n), network=False, available=_ready) for n in SERVED]
TARGETS += [Target(f"gr00t_{n}", Gr00tPolicy, _gr00t(n, "nd"), network=False, available=_ready) for n in SERVED]
TARGETS += [
    Target("gr00t_as_npy_fake_futures", Gr00tPolicy, _gr00t("fake_futures", "as_npy"), network=False, available=_ready)
]

pytestmark = pytest.mark.parametrize("adapter", [pytest.param(t, id=t.id) for t in TARGETS], indirect=True)

STATED = {
    "fake_futures": {"chunks", "language", "history", "remote"},
    "bc_mlp": {"chunks", "remote"},
    "scripted": {"chunks", "remote"},
}


def test_each_client_states_exactly_what_its_specs_carry(adapter, request):
    served = request.node.callspec.id.split("_", 1)[1].removeprefix("as_npy_")
    assert set(type(adapter).CAPABILITIES) == STATED[served]
    assert adapter.manifest().flag_only == {"remote"}
    assert isinstance(adapter, (OpenpiPolicy, Gr00tPolicy))
