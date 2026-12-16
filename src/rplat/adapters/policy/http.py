"""A generic remote policy: the station's client for a policy server that speaks rplat's policy protocol over HTTP.

The model runs somewhere else (a GPU box, another process); the station sends each ``PolicyInput`` and gets an
``ActionChunk`` back. Everything after that (the chunk executor, System 0, recording) is the same as for a policy in
this process. A fake server that serves any ``Policy`` object lives in ``fake_remote.py``.

Protocol ``rplat-policy-http/1`` (JSON bodies, HTTP/1.1 keep-alive, one connection per client):

- ``GET /v1/info``: ``{"protocol", "server_version", "adapter", "capabilities", "observation_spec", "action_spec",
  "artifact_sha256"}``. Specs are the ``rplat.schema`` models as JSON; capabilities are the served policy's, from
  ``chunks``, ``language``, ``history`` and ``predicted_futures``.
- ``POST /v1/reset``: clears the served policy's state (every episode start and handback).
- ``POST /v1/infer``: ``{"instruction", "time_ns", "observations": {key: {"dtype", "shape", "data": base64}}}`` ->
  the ``ActionChunk`` as JSON (predicted frames base64). An input the policy refuses is ``422`` with
  ``{"error": ...}``; the client raises ``ValueError`` for it, as an in-process policy does.

Fail closed. ``load`` reads ``/v1/info`` and refuses a server that speaks another protocol, reports another server
version or artifact than the one pinned, or serves capabilities other than the client's class states. A reply that
is late (``timeout_s``), malformed, or a chunk whose names are not the action spec's raises ``RemotePolicyError``;
nothing is guessed or retried into a different answer.

Capabilities. ``Adapter.has`` reads the class, so one client class cannot honestly speak for every server: the
registered ``http`` class states ``chunks`` and ``remote`` only, and refuses a server that serves more. ``connect``
reads the server first and returns a client whose class states exactly the server's capabilities plus ``remote``,
so a remote policy with language, history or predicted futures runs those through the same conformance sections and
the station records its futures like any other's.

Running a station's policy remotely (``host``, B01). A station config's ``policy: {adapter: http, ...}`` puts the
station's policy behind a server: ``url`` names a running server, or ``serve: fake_remote`` starts the fake server in
this process with the station's own verified policy (sim and tests only, needs ``allow_fakes``). Either way the
client must report the checkpoint's action spec, observation spec and artifact sha256, and its measured round trip
must fit in half the control period (the same budget as ``rplat.improve.latency``), or the run is refused.

Transport: ``http://host:port`` (TCP) or ``unix:///absolute/path`` (HTTP over a unix socket; the test suite blocks
TCP). Standard library only.
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import json
import math
import socket
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

from rplat.slots import Policy, PolicyInput, check_input, register

PROTOCOL = "rplat-policy-http/1"
#: capabilities a server may serve; ``remote`` is the client's own, ``save`` never crosses the wire
SERVED_CAPABILITIES = frozenset({"chunks", "language", "history", "predicted_futures"})
#: dtypes an observation may carry over the wire (anything else is refused, never cast)
DTYPES = frozenset({"uint8", "uint16", "int32", "int64", "float32", "float64", "bool"})
DEFAULT_TIMEOUT_S = 1.0
PROBE_CALLS = 200  # round trips timed before a station runs a remote policy
PROBE_WARMUP = 20
BUDGET_FRACTION = 0.5  # the round trip's p99 must fit in half the control period (as rplat.improve.latency)
HOST_KEYS = frozenset({"url", "serve", "timeout_s", "server_version"})


class RemotePolicyError(RuntimeError):
    """The server could not be reached, was late, or replied with something that is not a valid answer."""


class RemoteTimeout(RemotePolicyError, TimeoutError):
    """No complete reply within ``timeout_s``."""


class ServerRefused(ValueError):
    """The server is not the one this client may use: protocol, version, artifact, specs or capabilities differ."""


# ---------------------------------------------------------------- wire format (shared with fake_remote)


def encode_array(a: Any) -> dict[str, Any]:
    import numpy as np

    arr = np.ascontiguousarray(a)
    if arr.dtype.name not in DTYPES:
        raise ValueError(f"an observation of dtype {arr.dtype.name} cannot be sent; allowed: {sorted(DTYPES)}")
    return {"dtype": arr.dtype.name, "shape": list(arr.shape), "data": base64.b64encode(arr.tobytes()).decode()}


def decode_array(d: Any, key: str) -> Any:
    import numpy as np

    if not isinstance(d, Mapping) or set(d) != {"dtype", "shape", "data"}:
        raise ValueError(f"observation {key!r} must be {{dtype, shape, data}}")
    dtype, shape, data = d["dtype"], d["shape"], d["data"]
    if dtype not in DTYPES:
        raise ValueError(f"observation {key!r} has dtype {dtype!r}; allowed: {sorted(DTYPES)}")
    if not isinstance(shape, list) or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in shape):
        raise ValueError(f"observation {key!r} has shape {shape!r}, not a list of whole numbers >= 0")
    if not isinstance(data, str):
        raise ValueError(f"observation {key!r} data must be base64 text")
    raw = base64.b64decode(data.encode(), validate=True)
    want = math.prod(shape) * np.dtype(dtype).itemsize
    if len(raw) != want:
        raise ValueError(f"observation {key!r} has {len(raw)} bytes, {dtype} {shape} needs {want}")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def encode_input(inp: PolicyInput) -> bytes:
    body = {"instruction": inp.instruction, "time_ns": int(inp.time_ns),
            "observations": {str(k): encode_array(v) for k, v in inp.observations.items()}}
    return json.dumps(body, separators=(",", ":")).encode()


def decode_input(raw: bytes) -> PolicyInput:
    d = json.loads(raw)
    if not isinstance(d, dict) or set(d) != {"instruction", "time_ns", "observations"}:
        raise ValueError("an infer request is {instruction, time_ns, observations}")
    if not isinstance(d["instruction"], str):
        raise ValueError("instruction must be text")
    t = d["time_ns"]
    if isinstance(t, bool) or not isinstance(t, int) or t < 0:
        raise ValueError(f"time_ns must be a whole number >= 0, got {t!r}")
    obs = d["observations"]
    if not isinstance(obs, dict):
        raise ValueError("observations must be a mapping of key -> array")
    return PolicyInput(observations={k: decode_array(v, k) for k, v in obs.items()}, instruction=d["instruction"],
                       time_ns=t)


def served_capabilities(policy: Any) -> list[str]:
    """What a server says it serves: the policy's own capabilities that can cross the wire."""
    return sorted(frozenset(type(policy).CAPABILITIES) & SERVED_CAPABILITIES)


def info_for(policy: Any, *, server_version: str, artifact_sha256: str | None) -> dict[str, Any]:
    return {"protocol": PROTOCOL, "server_version": server_version,
            "adapter": getattr(type(policy), "ADAPTER_NAME", "") or type(policy).__name__,
            "capabilities": served_capabilities(policy),
            "observation_spec": [p.model_dump(mode="json") for p in policy.observation_spec()],
            "action_spec": policy.action_spec().model_dump(mode="json"), "artifact_sha256": artifact_sha256}


# ---------------------------------------------------------------- transport


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        try:
            s.connect(self._path)
        except BaseException:
            s.close()
            raise
        self.sock = s


class _TCPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        super().connect()
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # a request is never held for a delayed ack


def parse_url(url: Any) -> tuple[str, Any]:
    """``("tcp", (host, port))`` or ``("unix", path)``. Anything else is refused by name."""
    if not isinstance(url, str) or not url:
        raise ValueError(f"url must be http://host:port or unix:///path, got {url!r}")
    u = urlsplit(url)
    if u.scheme == "http":
        if not u.hostname or u.port is None or u.path not in ("", "/") or u.query or u.username:
            raise ValueError(f"url {url!r}: give http://host:port, nothing more")
        return "tcp", (u.hostname, u.port)
    if u.scheme == "unix":
        if u.netloc or not u.path.startswith("/"):
            raise ValueError(f"url {url!r}: give unix:///absolute/path/to/socket")
        return "unix", u.path
    raise ValueError(f"url {url!r}: the scheme must be http or unix")


class _Wire:
    """One keep-alive connection, used by one request at a time. Any failure drops it; the next request reconnects."""

    def __init__(self, url: str, timeout_s: float):
        self.kind, self.where = parse_url(url)
        self.timeout_s = timeout_s
        self._conn: http.client.HTTPConnection | None = None
        self._lock = threading.Lock()

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            if self.kind == "unix":
                self._conn = _UnixConnection(self.where, self.timeout_s)
            else:
                self._conn = _TCPConnection(*self.where, timeout=self.timeout_s)
        return self._conn

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None

    def request(self, method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
        """``(status, body)`` within ``timeout_s`` from the first byte sent to the last byte read. Each socket wait
        has the timeout, and a watchdog shuts the socket at the deadline: a reply that trickles in, each byte within
        the timeout, is still cut off at ``timeout_s`` (never waited out)."""
        with self._lock:
            deadline = time.monotonic() + self.timeout_s
            expired = threading.Event()
            c = self._connection()

            def cut() -> None:
                expired.set()
                sock = getattr(c, "sock", None)
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)

            watchdog = threading.Timer(self.timeout_s, cut)
            watchdog.daemon = True
            watchdog.start()
            try:
                c.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
                r = c.getresponse()
                data = r.read()
                status = r.status
            except (TimeoutError, socket.timeout) as e:
                self._drop()
                raise RemoteTimeout(f"policy server {self.kind}:{self.where}: no reply to {path} within "
                                    f"{self.timeout_s:g} s") from e
            except (OSError, http.client.HTTPException) as e:
                self._drop()
                if expired.is_set():
                    raise RemoteTimeout(f"policy server {self.kind}:{self.where}: the reply to {path} did not "
                                        f"finish within {self.timeout_s:g} s") from e
                raise RemotePolicyError(f"policy server {self.kind}:{self.where}: {path} failed: "
                                        f"{type(e).__name__}: {e}") from e
            finally:
                watchdog.cancel()
            if expired.is_set() or time.monotonic() > deadline:  # the socket may be shut: never reuse it
                self._drop()
                raise RemoteTimeout(f"policy server {self.kind}:{self.where}: the reply to {path} took longer than "
                                    f"{self.timeout_s:g} s")
            if r.will_close:
                self._drop()
            return status, data


def _json(status: int, data: bytes, what: str) -> Any:
    try:
        return json.loads(data)
    except (ValueError, UnicodeError) as e:
        raise RemotePolicyError(f"{what}: the server replied {status} with a body that is not JSON") from e


# ---------------------------------------------------------------- the client


@register("policy", "http")
class HttpPolicy(Policy):
    """A policy on a server that speaks rplat-policy-http/1 (a GPU box, another process). Needs the server."""

    CAPABILITIES = frozenset({"chunks", "remote"})
    REQUIRES = ("service:a policy server speaking rplat-policy-http/1",)
    BLOCKS = "running a station's policy on a policy server"

    def __init__(self, url: str = "", timeout_s: float = DEFAULT_TIMEOUT_S, server_version: str | None = None,
                 artifact_sha256: str | None = None):
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not (
                math.isfinite(timeout_s) and timeout_s > 0):
            raise ValueError(f"timeout_s must be a finite number of seconds > 0, got {timeout_s!r}")
        parse_url(url)
        self.url = url
        self.timeout_s = float(timeout_s)
        self.expect_version = server_version
        self.expect_artifact = artifact_sha256
        self._wire = _Wire(url, self.timeout_s)
        self._info: dict[str, Any] | None = None
        self._obs: tuple[Any, ...] = ()
        self._act: Any = None
        self._names: tuple[str, ...] = ()
        self.calls = 0

    # ------------------------------------------------------------ what the server says

    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            raise RuntimeError(f"policy:http {self.url}: not loaded (call load first)")
        return self._info

    @property
    def server_version(self) -> str:
        return self.info["server_version"]

    @property
    def artifact_sha256(self) -> str | None:
        """The artifact the server reports it serves (``None`` for a policy with none, such as a scripted one)."""
        return None if self._info is None else self._info["artifact_sha256"]

    def observation_spec(self):
        self.info  # noqa: B018 - refuses before load
        return self._obs

    def action_spec(self):
        self.info  # noqa: B018
        return self._act

    def load(self, artifact_path: str | None) -> None:
        """Read the server's info and check it (protocol, pinned version and artifact, capabilities, specs). The
        weights live on the server: an artifact path here is refused."""
        from pydantic import ValidationError

        from rplat.schema import ActionSpec, ObservationPart

        if artifact_path is not None:
            raise ValueError("a remote policy's weights live on its server; load takes no artifact here")
        status, data = self._wire.request("GET", "/v1/info")
        info = _json(status, data, "info")
        if status != 200 or not isinstance(info, dict):
            raise ServerRefused(f"policy server {self.url}: info replied {status}: {str(info)[:200]}")
        problems = []
        if info.get("protocol") != PROTOCOL:
            problems.append(f"it speaks {info.get('protocol')!r}, this client {PROTOCOL!r}")
        version = info.get("server_version")
        if not isinstance(version, str) or not version:
            problems.append("it states no server_version")
        elif self.expect_version is not None and version != self.expect_version:
            problems.append(f"it is version {version!r}, {self.expect_version!r} is pinned")
        sha = info.get("artifact_sha256")
        if sha is not None and not (isinstance(sha, str) and len(sha) == 64):
            problems.append(f"its artifact_sha256 {sha!r} is not a sha256")
        elif self.expect_artifact is not None and sha != self.expect_artifact:
            problems.append(f"it serves artifact {str(sha)[:12]}, {self.expect_artifact[:12]} is pinned")
        caps = info.get("capabilities")
        if not isinstance(caps, list) or not set(caps) <= SERVED_CAPABILITIES:
            problems.append(f"its capabilities {caps!r} are not a list from {sorted(SERVED_CAPABILITIES)}")
        elif frozenset(caps) | {"remote"} != type(self).CAPABILITIES:
            problems.append(f"it serves capabilities {sorted(caps)}, this client states "
                            f"{sorted(type(self).CAPABILITIES - {'remote'})} (use http.connect, which reads them)")
        try:
            obs = tuple(ObservationPart.model_validate(p) for p in info.get("observation_spec") or ())
            act = ActionSpec.model_validate(info.get("action_spec"))
        except (ValidationError, TypeError) as e:
            problems.append(f"its specs do not validate: {' '.join(str(e).split())[:300]}")
            obs, act = (), None
        if act is not None and not obs:
            problems.append("it states no observation spec")
        if problems:
            raise ServerRefused(f"policy server {self.url}: " + "; ".join(problems))
        self._info = {**info, "capabilities": sorted(caps)}
        self._obs, self._act, self._names = obs, act, tuple(act.names)

    def reset(self) -> None:
        """Done only when the server says so: 200 with ``{"ok": true}``. Anything else is an error, never a reset."""
        status, data = self._wire.request("POST", "/v1/reset", b"{}")
        if status != 200:
            raise RemotePolicyError(f"policy server {self.url}: reset replied {status}: {data[:200]!r}")
        try:
            body = json.loads(data)
        except (ValueError, UnicodeError):
            body = None
        if not (isinstance(body, dict) and body.get("ok") is True):
            raise RemotePolicyError(f"policy server {self.url}: reset replied 200 without ok: true: {data[:200]!r}")

    def infer(self, inp: PolicyInput):
        from pydantic import ValidationError

        from rplat.schema import ActionChunk

        check_input(self.observation_spec(), inp)  # refused here, as in process, before anything is sent
        status, data = self._wire.request("POST", "/v1/infer", encode_input(inp))
        self.calls += 1
        if status == 422:
            body = _json(status, data, "infer")
            raise ValueError(f"policy server {self.url} refused the input: {body.get('error') if isinstance(body, dict) else body}")
        if status != 200:
            raise RemotePolicyError(f"policy server {self.url}: infer replied {status}: {data[:200]!r}")
        try:
            chunk = ActionChunk.model_validate_json(data)
        except ValidationError as e:
            raise RemotePolicyError(f"policy server {self.url}: the reply is not an action chunk: "
                                    f"{' '.join(str(e).split())[:300]}") from None
        if tuple(chunk.names) != self._names:
            raise RemotePolicyError(f"policy server {self.url}: the chunk's columns {list(chunk.names)} are not the "
                                    f"action spec's {list(self._names)}")
        if not all(math.isfinite(x) for x in chunk.data):
            raise RemotePolicyError(f"policy server {self.url}: the chunk holds NaN or infinity")
        if not self.has("predicted_futures") and (chunk.predicted_states is not None or chunk.predicted_frames):
            raise RemotePolicyError(f"policy server {self.url}: the chunk carries predicted futures the server did not "
                                    "declare")
        return chunk

    def close(self) -> None:
        self._wire.close()

    # ------------------------------------------------------------ conformance and the station's host

    @classmethod
    @contextlib.contextmanager
    def for_conformance(cls, workdir: Path) -> Iterator["HttpPolicy"]:
        """The fake server (``fake_remote``) on a unix socket, serving the fake futures policy (language, history,
        predicted futures), and a client for it from ``connect``."""
        from rplat import slots
        from rplat.adapters.policy.fake_remote import FakeRemoteServer

        with FakeRemoteServer(slots.create("policy", "fake_futures"), address="unix") as server:
            client = connect(server.url)
            try:
                yield client
            finally:
                client.close()

    @classmethod
    def check_host_config(cls, d: Mapping[str, Any]) -> dict[str, Any]:
        """A station's ``policy:`` settings for this adapter (without ``adapter``), checked. Exactly one of ``url``
        and ``serve: fake_remote``; ``timeout_s`` a number of seconds > 0; ``server_version`` text to pin."""
        unknown = sorted(set(d) - HOST_KEYS)
        if unknown:
            raise ValueError(f"unknown keys {unknown}; known: {sorted(HOST_KEYS)}")
        if ("url" in d) == ("serve" in d):
            raise ValueError("give exactly one of url (a running policy server) and serve: fake_remote")
        out: dict[str, Any] = {}
        if "url" in d:
            parse_url(d["url"])
            out["url"] = d["url"]
        elif d["serve"] != "fake_remote":
            raise ValueError(f"serve must be fake_remote (the only server this process can start), got {d['serve']!r}")
        else:
            out["serve"] = "fake_remote"
        t = d.get("timeout_s", DEFAULT_TIMEOUT_S)
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not (math.isfinite(t) and t > 0):
            raise ValueError(f"timeout_s must be a finite number of seconds > 0, got {t!r}")
        out["timeout_s"] = float(t)
        if "server_version" in d:
            if not isinstance(d["server_version"], str) or not d["server_version"]:
                raise ValueError(f"server_version must be text, got {d['server_version']!r}")
            out["server_version"] = d["server_version"]
        return out

    @classmethod
    def host(cls, policy: Any, *, checkpoint: Any, config: Mapping[str, Any], rate_hz: float,
             allow_fakes: bool) -> "Hosted":
        """Run ``policy`` (the station's verified policy for ``checkpoint``) behind a server and return the client the
        station uses instead. Refused (``ServerRefused``) when the server does not serve this checkpoint or its
        round trip does not fit in half the control period. Close the result when the run ends."""
        from rplat.adapters.policy.fake_remote import FakeRemoteServer

        cfg = cls.check_host_config(config)
        server = None
        if cfg.get("serve") == "fake_remote":
            if allow_fakes is not True:
                raise ServerRefused("serve: fake_remote starts a fake policy server (sim and tests only); set "
                                    "allow_fakes to use it")
            server = FakeRemoteServer(policy, artifact_sha256=getattr(policy, "artifact_sha256", None)).start()
            url = server.url
        else:
            url = cfg["url"]
        client = None
        try:
            ex = checkpoint.execution
            want_sha = ex.extra.get("artifact_sha256")
            client = connect(url, timeout_s=cfg["timeout_s"], server_version=cfg.get("server_version"),
                             artifact_sha256=want_sha)
            problems = []
            if want_sha is None and client.artifact_sha256 is not None:
                problems.append(f"it serves artifact {client.artifact_sha256[:12]}, the checkpoint has none")
            if client.action_spec().sha256() != ex.action_spec_sha256:
                problems.append("its action spec is not the checkpoint's")
            if tuple(client.observation_spec()) != tuple(ex.observation_spec):
                problems.append("its observation spec is not the checkpoint's")
            if problems:
                raise ServerRefused(f"policy server {url} does not serve checkpoint {checkpoint.id}: "
                                    + "; ".join(problems))
            probe = round_trips(client, PROBE_CALLS, warmup=PROBE_WARMUP)
            budget_ms = BUDGET_FRACTION * 1000.0 / float(rate_hz)
            if probe["p99_ms"] > budget_ms:
                raise ServerRefused(f"policy server {url}: round trip p99 {probe['p99_ms']:.2f} ms over {probe['calls']} "
                                    f"calls does not fit in half the control period ({budget_ms:.2f} ms at "
                                    f"{rate_hz:g} Hz)")
            client.reset()
        except BaseException:
            if client is not None:
                client.close()
            if server is not None:
                server.close()
            raise
        return Hosted(client, server, {"adapter": "http", "url": url, "served_by": cfg.get("serve", "url"),
                                       "server_version": client.server_version,
                                       "artifact_sha256": client.artifact_sha256, "timeout_s": cfg["timeout_s"],
                                       **{k: probe[k] for k in ("calls", "p50_ms", "p99_ms")}})


@dataclass
class Hosted:
    """A station's policy behind a server: the client to run, the server this process started (if any), and what
    the run records about it."""

    policy: HttpPolicy
    server: Any
    facts: dict[str, Any] = field(default_factory=dict)

    def close(self) -> None:
        try:
            self.policy.close()
        finally:
            if self.server is not None:
                self.server.close()


_BOUND: dict[frozenset[str], type] = {}
_BOUND_LOCK = threading.Lock()


def client_class(capabilities: Sequence[str]) -> type:
    """The client class that states ``capabilities`` (from ``SERVED_CAPABILITIES``) plus ``remote``. One class per
    set, made once: ``has`` reads the class, so each client says exactly what its server serves."""
    caps = frozenset(capabilities)
    if not caps <= SERVED_CAPABILITIES:
        raise ServerRefused(f"capabilities {sorted(caps - SERVED_CAPABILITIES)} cannot be served over the wire")
    full = caps | {"remote"}
    if full == HttpPolicy.CAPABILITIES:
        return HttpPolicy
    with _BOUND_LOCK:
        if full not in _BOUND:
            _BOUND[full] = type(f"HttpPolicy[{','.join(sorted(caps))}]", (HttpPolicy,),
                                {"CAPABILITIES": full, "__doc__": HttpPolicy.__doc__, "__module__": __name__})
        return _BOUND[full]


def connect(url: str, *, timeout_s: float = DEFAULT_TIMEOUT_S, server_version: str | None = None,
            artifact_sha256: str | None = None) -> HttpPolicy:
    """A loaded client for the server at ``url`` whose class states the server's capabilities (see the module doc).
    Every check of ``load`` runs; the server's capabilities are read once and must not change in between."""
    probe = HttpPolicy(url, timeout_s=timeout_s)
    try:
        status, data = probe._wire.request("GET", "/v1/info")
    finally:
        probe.close()
    info = _json(status, data, "info")
    caps = info.get("capabilities") if isinstance(info, dict) else None
    if status != 200 or not isinstance(caps, list):
        raise ServerRefused(f"policy server {url}: info replied {status} without a capabilities list")
    client = client_class(caps)(url, timeout_s=timeout_s, server_version=server_version,
                                artifact_sha256=artifact_sha256)
    try:
        client.load(None)
    except BaseException:
        client.close()
        raise
    return client


def round_trips(policy: Any, calls: int, *, warmup: int = 0, seed: int = 0) -> dict[str, Any]:
    """Time ``calls`` inference calls (after ``warmup`` untimed ones) on sample inputs of the policy's own spec; the
    policy is reset before and after. ``{calls, p50_ms, p99_ms, max_ms}``."""
    import numpy as np

    from rplat.improve.latency import sample_inputs

    inputs = sample_inputs(policy, warmup + calls, seed)
    policy.reset()
    for inp in inputs[:warmup]:
        policy.infer(inp)
    times = np.empty(calls)
    for i, inp in enumerate(inputs[warmup:]):
        a = time.perf_counter_ns()
        policy.infer(inp)
        times[i] = (time.perf_counter_ns() - a) / 1e6
    policy.reset()
    return {"calls": calls, "p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99)),
            "max_ms": float(times.max())}
