"""CHI-1121: an infer reply is checked for the session's shape before the schema reads it.

A stop waits for the interpreter lock, and a C call holds it from start to end (``rplat.stop_signals``). The schema
validates a reply in one C call whose work grows with every value it refuses: a reply at the cap made of 43,000 empty
texts took 55 ms to refuse on the builder's Mac, and rendering a schema error (``str``) built a repr of the whole
chunk only to cut it to 300 characters. So the client parses the JSON once, checks the keys, call, identity, names,
horizon and the exact count of values in Python (which hands the lock over), and only then lets the schema read it.

The timing of the worst replies is ``test_the_largest_reply_a_client_accepts_parses_well_inside_a_stop`` (a timing
module, so it runs alone on CI); these are the behaviours, which need no clock.
"""

import json

import pytest
from policy_inputs import zeros_for

from rplat import slots
from rplat.adapters.policy import fake_remote, http
from rplat.adapters.policy.fake_remote import FakeRemoteServer
from rplat.adapters.policy.http import RemotePolicyError, WrongReply, connect

SIX = [0.0, -0.4, 0.6, 0.2, 0.0, 0.0]


def largest_horizon(names: list[str]) -> int:
    """The most rows of ``names`` whose replies still fit the cap: the session whose accepted replies are largest."""
    return (http.MAX_REPLY_BYTES - http.ENVELOPE_BYTES - len(json.dumps(names))) // (len(names) * http.NUMBER_BYTES)


def scripted(horizon: int | None = None):
    p = slots.create(
        "policy",
        "scripted",
        waypoints=[SIX, [x + 0.3 for x in SIX]],
        speed=0.5,
        **({"horizon": horizon} if horizon else {}),
    )
    p.load(None)
    return p


def connect_at_cap():
    """A client for the session whose chunks are the largest the cap allows (``largest_horizon`` rows)."""
    names = list(scripted().action_spec().names)
    server = FakeRemoteServer(scripted(largest_horizon(names)), address="unix").start()
    c = connect(server.url)
    real_close = c.close

    def close():
        real_close()
        server.close()

    c.close = close
    assert http.MAX_REPLY_BYTES - 2 * len(names) * http.NUMBER_BYTES < c.infer_reply_limit <= http.MAX_REPLY_BYTES
    return c


def reply(c, **chunk) -> bytes:
    """A reply to call ``x`` from ``c``'s session: the right chunk of zeros, with ``chunk``'s fields in its place."""
    names = list(c.action_spec().names)
    good = {"names": names, "horizon": c.horizon, "dt": 0.02, "data": [0] * (c.horizon * len(names))}
    return json.dumps(
        {"call_id": "x", "identity": c.identity, "chunk": {**good, **chunk}}, separators=(",", ":")
    ).encode()


def worst_replies(c) -> dict[str, bytes]:
    """Replies as large as ``c`` accepts (near the cap) that cost the most to decode, each filled with the shortest
    JSON of its kind: the most numbers, values the schema would refuse one by one, objects, names or keys.
    ``accepted`` is the largest reply the session takes; every other one is refused."""
    names, h = list(c.action_spec().names), c.horizon
    env = b'{"call_id":"x","identity":"' + c.identity.encode() + b'","chunk":{'
    rows = b'"names":' + json.dumps(names, separators=(",", ":")).encode() + b',"horizon":%d,"dt":0.02,' % h

    def fill(pre: bytes, item: bytes, post: bytes) -> bytes:
        n = (c.infer_reply_limit - len(pre) - len(post) + 1) // (len(item) + 1)
        return pre + b",".join([item] * n) + post

    out = {
        "accepted": reply(c, data=[-1.2345678901234567e-30] * (h * len(names))),
        "right count, not numbers": reply(c, data=["x" * 22] * (h * len(names))),
        "keys": env + b",".join(b'"k%d":0' % i for i in range(12_000)) + b"}}",
        "names": fill(env + b'"names":[', b'""', b'],"horizon":%d,"dt":0.02,"data":[0]}}' % h),
        # numbers as long as a JSON parse takes (4,299 digits): a repr of a short list of them is quadratic
        "big numbers": fill(env + b'"names":[[', b"7" * 4299, b']],"horizon":%d,"dt":0.02,"data":[0]}}' % h),
    }
    for kind, item in (("numbers", b"0"), ("texts", b'""'), ("nulls", b"null"), ("lists", b"[]"), ("objects", b"{}")):
        out[kind] = fill(env + rows + b'"data":[', item, b"]}}")
    return out


@pytest.fixture
def at_cap():
    c = connect_at_cap()
    yield c
    c.close()


def test_the_worst_replies_are_at_the_cap_and_only_the_largest_good_one_is_accepted(at_cap):
    for kind, body in worst_replies(at_cap).items():
        assert at_cap.infer_reply_limit * 0.9 < len(body) <= at_cap.infer_reply_limit, (kind, len(body))
        if kind == "accepted":
            assert len(at_cap.decode_infer_reply(body, "x").data) == at_cap.horizon * 6
        else:
            with pytest.raises(RemotePolicyError):
                at_cap.decode_infer_reply(body, "x")


@pytest.mark.parametrize(
    "kind",
    ["numbers", "texts", "nulls", "lists", "objects", "names", "keys", "right count, not numbers", "big numbers"],
)
def test_a_reply_not_of_the_session_shape_is_refused_before_the_schema_reads_it(at_cap, monkeypatch, kind):
    body = worst_replies(at_cap)[kind]
    monkeypatch.setattr(http, "_reply_model", lambda: pytest.fail("the schema read a reply of the wrong shape"))
    with pytest.raises(RemotePolicyError) as e:
        at_cap.decode_infer_reply(body, "x")
    assert len(str(e.value)) < 600, str(e.value)


def test_a_schema_error_is_reported_without_the_reply(at_cap):
    """``str`` of a pydantic error renders each error's input (here the whole chunk) under the GIL, only to be cut to
    300 characters. The message names the problem and never the input."""
    with pytest.raises(RemotePolicyError, match="dt") as e:
        at_cap.decode_infer_reply(reply(at_cap, dt=-1), "x")
    assert "input_value" not in str(e.value) and "0, 0" not in str(e.value), str(e.value)


def test_a_schema_error_with_many_problems_gives_only_their_count():
    from pydantic import ValidationError

    from rplat.schema import ActionSpec

    with pytest.raises(ValidationError) as e:
        ActionSpec.model_validate({"parts": [{}] * 50})
    line = http.validation_line(e.value)
    assert line == f"{e.value.error_count()} validation errors for ActionSpec", line


@pytest.mark.parametrize("value", [True, "0.5", None, [0.5], {"v": 0.5}])
def test_a_value_that_is_not_a_json_number_is_refused(at_cap, value):
    """Fail closed: a joint value sent as a bool or as text is not a number. The schema read ``true`` as 1.0 and
    ``"0.5"`` as 0.5."""
    n = at_cap.horizon * 6
    with pytest.raises(RemotePolicyError, match="not a number"):
        at_cap.decode_infer_reply(reply(at_cap, data=[0] * (n - 1) + [value]), "x")


@pytest.mark.parametrize("dt", [True, "0.02", None, [0.02]])
def test_a_dt_that_is_not_a_json_number_is_refused(at_cap, dt):
    """Round 1 (Grok): the schema read ``true`` as 1.0 and ``"0.02"`` as 0.02 for the chunk's dt."""
    with pytest.raises(RemotePolicyError, match="dt"):
        at_cap.decode_infer_reply(reply(at_cap, dt=dt), "x")


@pytest.mark.parametrize("dt", [True, "0.02"])
def test_a_predicted_states_dt_that_is_not_a_json_number_is_refused(dt):
    with FakeRemoteServer(slots.create("policy", "fake_futures"), address="unix") as server:
        c = connect(server.url)
        try:
            good = json.loads(c.infer(zeros_for(c.observation_spec())).model_dump_json())
            assert good["predicted_states"] is not None
            ok = json.dumps({"call_id": "x", "identity": c.identity, "chunk": good}).encode()
            assert c.decode_infer_reply(ok, "x").predicted_states is not None
            good["predicted_states"]["dt"] = dt
            body = json.dumps({"call_id": "x", "identity": c.identity, "chunk": good}).encode()
            with pytest.raises(RemotePolicyError, match="predicted states' dt"):
                c.decode_infer_reply(body, "x")
        finally:
            c.close()


@pytest.mark.parametrize("as_sent", [float, str, lambda h: [h]])
def test_a_horizon_that_is_not_a_whole_number_is_refused(at_cap, as_sent):
    """The schema read ``832.0`` and ``"832"`` as 832."""
    with pytest.raises(RemotePolicyError, match="rows"):
        at_cap.decode_infer_reply(reply(at_cap, horizon=as_sent(at_cap.horizon)), "x")


def test_the_call_and_identity_are_checked_before_the_chunk(at_cap):
    body = worst_replies(at_cap)["lists"]
    with pytest.raises(WrongReply, match="call"):
        at_cap.decode_infer_reply(body, "y")
    with pytest.raises(WrongReply, match="identity"):
        at_cap.decode_infer_reply(body.replace(at_cap.identity.encode(), b"settings:" + b"0" * 64, 1), "x")


MARK = "PLANTED"


def _planted(c) -> dict[str, bytes]:
    """Replies refused at each check, each carrying ``MARK`` where the server's value goes."""
    names, n = list(c.action_spec().names), c.horizon * 6

    def env(**kw):
        return json.dumps({"call_id": "x", "identity": c.identity, **kw}).encode()

    return {
        "not an object": json.dumps([MARK]).encode(),
        "keys": json.dumps({MARK: 1}).encode(),
        "call": env(call_id=MARK, chunk={}),
        "identity": env(identity=MARK, chunk={}),
        "chunk": env(chunk=[MARK]),
        "chunk keys": env(chunk={MARK: 1}),
        "names": env(chunk={"names": [MARK] * 6, "horizon": c.horizon, "dt": 0.02, "data": [0] * n}),
        "horizon": env(chunk={"names": names, "horizon": MARK, "dt": 0.02, "data": [0] * n}),
        "data": env(chunk={"names": names, "horizon": c.horizon, "dt": 0.02, "data": MARK}),
        "values": env(chunk={"names": names, "horizon": c.horizon, "dt": 0.02, "data": [MARK] * n}),
        "schema": env(chunk={"names": names, "horizon": c.horizon, "dt": MARK, "data": [0] * n}),
    }


def test_no_refusal_echoes_what_the_server_sent(at_cap):
    """Round 1: a message names the field and the problem, and what was sent only by its type and size."""
    for kind, body in _planted(at_cap).items():
        with pytest.raises(RemotePolicyError) as e:
            at_cap.decode_infer_reply(body, "x")
        assert MARK not in str(e.value), (kind, str(e.value))


def test_a_reconnect_with_the_same_specs_written_another_way_is_accepted(monkeypatch):
    """Round 1: nulls left out and defaults not written are the same specs; a changed spec is still refused."""

    def lean(info):
        def drop(d):
            return {k: v for k, v in d.items() if v is not None and not (k == "history" and v == 1)}

        return {
            **info,
            "observation_spec": [drop(p) for p in info["observation_spec"]],
            "action_spec": {"parts": [drop(p) for p in info["action_spec"]["parts"]]},
        }

    with FakeRemoteServer(scripted(), address="unix") as server:
        c = connect(server.url)
        inp = zeros_for(c.observation_spec())
        c.infer(inp)
        real = http.info_for
        monkeypatch.setattr(fake_remote, "info_for", lambda *a, **k: lean(real(*a, **k)))
        assert lean(real(server.policy, server_version="v", artifact_sha256=None)) != real(
            server.policy, server_version="v", artifact_sha256=None
        )
        server.drop_next = True
        with pytest.raises(RemotePolicyError):
            c.infer(inp)
        c.infer(inp)  # the new connection's info, written another way, is the loaded policy's
        moved = lambda *a, **k: {
            **(i := lean(real(*a, **k))),  # noqa: E731
            "observation_spec": [{**i["observation_spec"][0], "kind": "other"}],
        }
        monkeypatch.setattr(fake_remote, "info_for", moved)
        server.drop_next = True
        with pytest.raises(RemotePolicyError):
            c.infer(inp)
        calls = server.calls
        with pytest.raises(WrongReply, match="specs differ"):
            c.infer(inp)
        assert server.calls == calls
        c.close()


def test_capabilities_that_are_not_text_are_refused_by_name(monkeypatch):
    """Round 1: ``set()`` of a list of lists raised TypeError, not a refusal with its reason."""
    from rplat.adapters.policy.http import ServerRefused

    real = http.info_for
    monkeypatch.setattr(fake_remote, "info_for", lambda *a, **k: {**real(*a, **k), "capabilities": [["chunks"]]})
    with FakeRemoteServer(scripted(), address="unix") as server:
        with pytest.raises(ServerRefused, match="capabilities"):
            connect(server.url)


def test_a_reconnect_whose_specs_differ_is_refused_before_the_schema_reads_them(monkeypatch):
    """A reconnect can come mid-episode. Specs that are not the loaded ones are refused as they are: the schema never
    reads 15,000 junk parts."""
    from rplat.schema import ActionSpec

    with FakeRemoteServer(scripted(), address="unix") as server:
        c = connect(server.url)
        inp = zeros_for(c.observation_spec())
        c.infer(inp)
        server.drop_next = True
        with pytest.raises(RemotePolicyError):
            c.infer(inp)
        real = http.info_for
        monkeypatch.setattr(
            fake_remote, "info_for", lambda *a, **k: {**real(*a, **k), "action_spec": {"parts": [{}] * 15_000}}
        )
        monkeypatch.setattr(ActionSpec, "model_validate", classmethod(lambda *a, **k: pytest.fail("schema read it")))
        calls = server.calls
        with pytest.raises(WrongReply, match="specs differ"):
            c.infer(inp)
        assert server.calls == calls
        c.close()
