"""What the clients for vendor policy servers (``openpi.py``, ``gr00t.py``) share: the settings a station pins, how
every reply is bound to its call and to the served model, the chunk a reply becomes, and hosting a station's policy
behind such a server.

Neither vendor wire has a call id or names the model it serves (F04: openpi sends an opaque metadata dict on
connect, GR00T has no handshake at all). The B01 bar holds anyway: every reply is tied to its call and to the server
identity the session recorded. So both clients speak **rplat profile 1** on top of the vendor wire:

- The server states the identity of what it serves, in the form of B01's ``served_identity`` (``artifact:<sha256>``
  or ``settings:<sha256>``), in its handshake: ``rplat/identity`` in openpi's metadata frame, or the reply of a
  GR00T ``rplat_info`` endpoint. It may state ``rplat/server_version`` there too.
- Every action request carries ``rplat/call_id``; every reply echoes it and states ``rplat/identity`` again.

A vendor server as shipped has neither and is refused at load, by name (fail closed); ``docs/NEEDS.md`` has the
few lines of wrapper that make a real server speak the profile. The identity read at load (or pinned by the caller)
is the only one accepted: a reply that echoes another call's id or states another identity raises ``WrongReply``.
Every new connection re-runs the handshake checks before its next call and must find exactly what was loaded.

One call at a time per client (a lock), each within ``timeout_s`` from the first byte sent to the last byte read, a
new connection's handshake included. Any failure drops the connection: a stream that may be out of step is never
read again. Replies are size-bounded before any parse (the transport's job, see each client), with the budgets of
B01 (``http.HEAD_LIMIT``, ``INFO_LIMIT``, ``MAX_REPLY_BYTES``).

Specs come from the station, not the server: the checkpoint's observation spec, action spec, horizon and ``dt``
(vendor servers do not state them), and ``keys``, which names the vendor key of every observation part. A reply
must hold exactly ``horizon`` rows of the action spec's width, finite; its chunk gets the checkpoint's ``dt``.
Capabilities follow the specs: ``chunks`` and ``remote`` always, ``language`` with a language part, ``history`` with
a part of history above 1. ``connect`` returns a client whose class states exactly those (``Adapter.has`` reads the
class); predicted futures never cross these wires.
"""
from __future__ import annotations

import contextlib
import functools
import math
import secrets
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from rplat.adapters.policy.http import (
    _IDENTITY,
    BUDGET_FRACTION,
    DEFAULT_TIMEOUT_S,
    DTYPES,
    MAX_CALL_ID,
    PROBE_CALLS,
    PROBE_WARMUP,
    Hosted,
    RemotePolicyError,
    RemoteTimeout,
    ServerRefused,
    WrongReply,
    _error_line,
    round_trips,
    served_identity,
)
from rplat.slots import Policy, PolicyInput, check_input

PROFILE = "rplat-profile/1"
CALL_ID_KEY = "rplat/call_id"
IDENTITY_KEY = "rplat/identity"
VERSION_KEY = "rplat/server_version"
HOST_KEYS = frozenset({"url", "timeout_s", "server_version", "keys"})
MAX_DIMS = 8  # an array on the wire has at most this many dimensions


@functools.cache
def wire_dtypes() -> dict[str, Any]:
    """Little-endian dtype strings an array may carry over a vendor wire (B01's ``DTYPES``), to their dtype. Any
    other (big-endian, object, structured, complex) is refused, never cast."""
    import numpy as np

    out = {}
    for name in DTYPES:
        dt = np.dtype(name)
        dt = dt if dt.byteorder == "|" else dt.newbyteorder("<")
        out[dt.str] = dt
    return out


def array_from(raw: Any, dtype_str: Any, shape: Any, what: str) -> Any:
    """``raw`` bytes as an array of ``dtype_str`` and ``shape``, checked: a dtype from ``wire_dtypes``, a shape of
    whole numbers, exactly the bytes that shape needs. Anything else is a ``ValueError`` naming ``what``."""
    import numpy as np

    if isinstance(dtype_str, bytes):
        dtype_str = dtype_str.decode("ascii", "replace")
    dt = wire_dtypes().get(dtype_str) if isinstance(dtype_str, str) else None
    if dt is None:
        raise ValueError(f"{what}: dtype {str(dtype_str)[:40]!r} is not one of {sorted(wire_dtypes())}")
    if (not isinstance(shape, (list, tuple)) or len(shape) > MAX_DIMS
            or any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in shape)):
        raise ValueError(f"{what}: shape {str(shape)[:80]} is not up to {MAX_DIMS} whole numbers >= 0")
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError(f"{what}: data is {type(raw).__name__}, not bytes")
    want = math.prod(shape) * dt.itemsize
    if len(raw) != want:
        raise ValueError(f"{what}: {len(raw)} bytes, {dt.str} {list(shape)} needs {want}")
    return np.frombuffer(bytes(raw), dtype=dt).reshape(tuple(shape))


def plain_text(v: Any, limit: int = 200) -> bool:
    """Text a person can read, as stated: not blank, no space around it, nothing unprintable, at most ``limit``."""
    return isinstance(v, str) and 0 < len(v) <= limit and v == v.strip() and v.isprintable()


def capabilities_for(observation_spec: Sequence[Any]) -> frozenset[str]:
    """What a client for these specs can honestly state: chunks and remote, plus language and history from the
    observation spec. Never predicted futures, which neither vendor wire carries."""
    caps = {"chunks", "remote"}
    if any(p.kind == "language" for p in observation_spec):
        caps.add("language")
    if any(p.history > 1 for p in observation_spec):
        caps.add("history")
    return frozenset(caps)


def _seconds(v: Any, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"{what} must be a finite number of seconds > 0, got {v!r}")
    return float(v)


def check_keys(observation_spec: Sequence[Any], keys: Any) -> dict[str, str]:
    """``keys`` (our observation key -> the server's key) checked against the spec: every part named, nothing else,
    each vendor key text, distinct, and not in the ``rplat/`` namespace the profile uses."""
    if not isinstance(keys, Mapping):
        raise ValueError(f"keys must map each observation key to the server's key, got {type(keys).__name__}")
    ours = [p.key for p in observation_spec]
    missing = [k for k in ours if k not in keys]
    extra = sorted(str(k) for k in keys if k not in ours)
    if missing:
        raise ValueError(f"keys names no server key for observation {missing}: nothing is guessed from names")
    if extra:
        raise ValueError(f"keys names observations not in the spec: {extra}")
    out = {}
    for k in ours:
        v = keys[k]
        if not isinstance(v, str) or not v.strip() or v != v.strip():
            raise ValueError(f"keys[{k!r}] must be the server's key as text, got {v!r}")
        if v.startswith("rplat/"):
            raise ValueError(f"keys[{k!r}] = {v!r} is in the rplat/ namespace the profile uses")
        out[k] = v
    if len(set(out.values())) != len(out):
        raise ValueError(f"keys maps two observations to one server key: {sorted(out.values())}")
    return out


class VendorPolicy(Policy):
    """Base of the vendor clients (not registered). Subclasses give the transport: ``_parse_url``, ``_open``,
    ``_call``, ``_reset_remote``, ``_drop`` and ``_shutdown``."""

    CAPABILITIES = frozenset({"chunks", "remote"})
    WIRE: ClassVar[str] = ""  # what the server speaks, for messages and the run's facts
    EXTRA_HOST_KEYS: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, url: str = "", *, observation_spec: Sequence[Any] = (), action_spec: Any = None,
                 horizon: int | None = None, dt: float | None = None, keys: Mapping[str, str] | None = None,
                 timeout_s: float = DEFAULT_TIMEOUT_S, identity: str | None = None,
                 server_version: str | None = None):
        from pydantic import ValidationError

        from rplat.schema import ActionSpec, ObservationPart

        self.target = self._parse_url(url)
        self.url = url
        self.timeout_s = _seconds(timeout_s, "timeout_s")
        try:
            obs = tuple(p if isinstance(p, ObservationPart) else ObservationPart.model_validate(p)
                        for p in observation_spec or ())
            act = action_spec if isinstance(action_spec, ActionSpec) else ActionSpec.model_validate(action_spec)
        except (ValidationError, TypeError) as e:
            raise ValueError(f"the specs do not validate: {_error_line(e)}") from None
        if not obs:
            raise ValueError("observation_spec is empty: a remote policy reads at least one observation")
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError(f"horizon must be a whole number >= 1 (rows per chunk), got {horizon!r}")
        self.dt = _seconds(dt, "dt")
        if identity is not None and not (isinstance(identity, str) and _IDENTITY.match(identity)):
            raise ValueError(f"identity must be artifact:<sha256> or settings:<sha256>, got {str(identity)[:80]!r}")
        if server_version is not None and not plain_text(server_version):
            raise ValueError(f"server_version must be printable text with no space around it, got {server_version!r}")
        caps = capabilities_for(obs)
        if frozenset(type(self).CAPABILITIES) != caps:
            raise ValueError(f"this client class states {sorted(type(self).CAPABILITIES)}, these specs need "
                             f"{sorted(caps)}: use {type(self).__name__}.connect, which picks the class")
        self._obs, self._act, self._horizon = obs, act, horizon
        self._names = tuple(act.names)
        self.keys = self._check_keys(obs, keys)
        self.expect_identity, self.expect_version = identity, server_version
        self._lock = threading.Lock()
        self._loaded: dict[str, Any] | None = None  # the handshake facts the session loaded
        self._session = False  # the current connection passed the handshake checks
        self._nonce = secrets.token_hex(8)
        self.calls = 0

    # ------------------------------------------------------------ transport hooks

    @classmethod
    def _parse_url(cls, url: Any) -> Any:
        raise NotImplementedError

    def _check_keys(self, obs: Sequence[Any], keys: Any) -> dict[str, str]:
        return check_keys(obs, keys)

    def _open(self, deadline: float) -> dict[str, Any]:
        """Connect and run the handshake by ``deadline``; return its facts (at least ``identity`` and
        ``server_version``, as the server stated them, unchecked, and ``handshake_sha256``, the hash of what the
        handshake checked, recorded with the run)."""
        raise NotImplementedError

    def _call(self, inp: PolicyInput, call_id: str, deadline: float) -> tuple[Any, Any, Any]:
        """One action request on the open connection: ``(echoed call id, stated identity, rows)``."""
        raise NotImplementedError

    def _reset_remote(self, deadline: float) -> None:
        raise NotImplementedError

    def _drop(self) -> None:
        """Close the current connection (any state); the next call opens a new one."""
        raise NotImplementedError

    def _shutdown(self) -> None:
        """Release everything the client holds, after ``_drop``."""

    # ------------------------------------------------------------ what the client reads

    @property
    def loaded(self) -> dict[str, Any]:
        if self._loaded is None:
            raise RuntimeError(f"policy:{self.ADAPTER_NAME} {self.url}: not loaded (call load first)")
        return self._loaded

    @property
    def identity(self) -> str:
        """What the server serves, as loaded: every reply must state exactly this."""
        return self.loaded["identity"]

    @property
    def server_version(self) -> str | None:
        return self.loaded["server_version"]

    @property
    def horizon(self) -> int:
        return self._horizon

    def observation_spec(self):
        return self._obs

    def action_spec(self):
        return self._act

    # ------------------------------------------------------------ the session

    def _where(self) -> str:
        return f"{self.WIRE} server {self.url}"

    def _accept(self, facts: dict[str, Any]) -> None:
        """Check one connection's handshake facts. At load: against the pins, then kept. Later: they must equal
        what was loaded, or no call is sent on that connection (``WrongReply``)."""
        loaded = self._loaded is not None
        refuse = WrongReply if loaded else ServerRefused
        where = self._where()
        ident, version = facts.get("identity"), facts.get("server_version")
        if not (isinstance(ident, str) and _IDENTITY.match(ident)):
            raise refuse(f"{where}: its handshake states no {IDENTITY_KEY} (artifact:<sha256> or settings:<sha256>), "
                         f"got {str(ident)[:80]!r}: it does not speak {PROFILE} (see docs/NEEDS.md), so its replies "
                         "cannot be tied to what it serves")
        if version is not None and not plain_text(version):
            raise refuse(f"{where}: its {VERSION_KEY} {str(version)[:80]!r} is not printable text with no space "
                         "around it")
        if self.expect_identity is not None and ident != self.expect_identity:
            raise refuse(f"{where}: it serves identity {ident[:21]}, {self.expect_identity[:21]} is pinned")
        if self.expect_version is not None and version != self.expect_version:
            raise refuse(f"{where}: it is version {version!r}, {self.expect_version!r} is pinned")
        if loaded:
            changed = sorted(k for k in set(facts) | set(self._loaded) if facts.get(k) != self._loaded.get(k))
            if changed:
                raise WrongReply(f"{where}: on a new connection it serves another policy ({', '.join(changed)} "
                                 f"differ; identity {ident[:21]}, the session loaded {self._loaded['identity'][:21]}): "
                                 "no call sent")
            return
        self._loaded = dict(facts)

    def _ensure(self, deadline: float) -> None:
        if self._session:
            return
        self._drop()
        facts = self._open(deadline)
        self._accept(facts)
        self._session = True

    def _drop_session(self) -> None:
        self._session = False
        with contextlib.suppress(Exception):
            self._drop()

    def load(self, artifact_path: str | None) -> None:
        """Connect, run the handshake and check it (identity, pinned version, the transport's own checks). The
        weights live on the server: an artifact path here is refused. A second load must find exactly what the
        first one did."""
        if artifact_path is not None:
            raise ValueError("a remote policy's weights live on its server; load takes no artifact here")
        with self._lock:
            self._drop_session()
            try:
                self._ensure(time.monotonic() + self.timeout_s)
            except BaseException:
                self._drop_session()
                raise

    def reset(self) -> None:
        """Clears the served policy's state; done only when the server confirms it (see each client)."""
        with self._lock:
            self.loaded  # noqa: B018 - refuses before load
            try:
                self._reset_remote(time.monotonic() + self.timeout_s)
            except BaseException:
                self._drop_session()
                raise

    def infer(self, inp: PolicyInput):
        check_input(self._obs, inp)  # refused here, as in process, before anything is sent
        if any(p.kind == "language" for p in self._obs) and not isinstance(inp.instruction, str):
            raise ValueError(f"the instruction must be text, got {type(inp.instruction).__name__} "
                             f"{str(inp.instruction)[:80]!r}")  # "" is PolicyInput's own "no instruction"
        with self._lock:
            self.loaded  # noqa: B018
            deadline = time.monotonic() + self.timeout_s
            call_id = f"{self._nonce}-{secrets.token_hex(8)}"  # never predictable from earlier ones
            try:
                self._ensure(deadline)
                echo, ident, rows = self._call(inp, call_id, deadline)
                self.calls += 1
                return self._chunk(echo, ident, rows, call_id)
            except BaseException:
                self._drop_session()  # a stream that may be out of step is never read again
                raise

    def _check_bound(self, echo: Any, ident: Any, call_id: str) -> None:
        """A reply is this call's, from what the session loaded, or ``WrongReply``. Checked before anything else
        in the reply is looked at."""
        where = self._where()
        if echo != call_id:
            raise WrongReply(f"{where}: the reply answers call {str(echo)[:MAX_CALL_ID]!r}, not this call {call_id!r}")
        if ident != self.identity:
            raise WrongReply(f"{where}: the reply comes from identity {str(ident)[:21]!r}, the session loaded "
                             f"{self.identity[:21]!r}")

    def _chunk(self, echo: Any, ident: Any, rows: Any, call_id: str):
        """The reply to ``call_id`` as a chunk, checked: this call's id, the loaded identity, ``horizon`` rows of
        the action spec's width, floats, finite. The chunk's ``dt`` is the checkpoint's."""
        import numpy as np

        from rplat.schema import ActionChunk

        where = self._where()
        self._check_bound(echo, ident, call_id)
        want = (self._horizon, len(self._names))
        if not isinstance(rows, np.ndarray) or rows.dtype.kind != "f":
            raise RemotePolicyError(f"{where}: the actions are not an array of floats")
        if rows.shape != want:
            raise RemotePolicyError(f"{where}: the actions have shape {rows.shape}, the checkpoint's horizon and "
                                    f"action spec need {want}")
        if not np.all(np.isfinite(rows)):
            raise RemotePolicyError(f"{where}: the actions hold NaN or infinity")
        return ActionChunk(names=self._names, horizon=self._horizon, dt=self.dt,
                           data=tuple(rows.astype(np.float64).ravel().tolist()))

    def close(self) -> None:
        with self._lock:
            self._drop_session()
            self._shutdown()

    # ------------------------------------------------------------ making clients and hosting a station's policy

    @classmethod
    def connect(cls, url: str, **settings: Any) -> "VendorPolicy":
        """A loaded client for the server at ``url`` whose class states exactly what ``settings``' specs need."""
        from rplat.schema import ObservationPart

        obs = tuple(p if isinstance(p, ObservationPart) else ObservationPart.model_validate(p)
                    for p in settings.get("observation_spec") or ())
        client = client_class(cls, capabilities_for(obs))(url, **{**settings, "observation_spec": obs})
        try:
            client.load(None)
        except BaseException:
            client.close()
            raise
        return client

    @classmethod
    def _check_extra_host(cls, d: Mapping[str, Any]) -> dict[str, Any]:
        return {}

    @classmethod
    def check_host_config(cls, d: Mapping[str, Any]) -> dict[str, Any]:
        """A station's ``policy:`` settings for this adapter (without ``adapter``), checked: ``url`` (a running
        server; this process starts none), ``keys`` (our observation key -> the server's key), ``timeout_s``
        seconds > 0, ``server_version`` text to pin, plus the client's own (``EXTRA_HOST_KEYS``)."""
        allowed = HOST_KEYS | cls.EXTRA_HOST_KEYS
        unknown = sorted(set(map(str, d)) - allowed)
        if unknown:
            raise ValueError(f"unknown keys {unknown}; known: {sorted(allowed)}")
        if "url" not in d:
            raise ValueError(f"url is required: a running {cls.WIRE} server (this process starts none)")
        cls._parse_url(d["url"])
        out: dict[str, Any] = {"url": d["url"], "timeout_s": _seconds(d.get("timeout_s", DEFAULT_TIMEOUT_S),
                                                                      "timeout_s")}
        keys = d.get("keys")
        if not isinstance(keys, Mapping) or not keys:
            raise ValueError("keys must map each observation key to the server's key (nothing is guessed)")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in keys.items()):
            raise ValueError("keys must map text to text")
        out["keys"] = dict(keys)
        if "server_version" in d:
            if not isinstance(d["server_version"], str) or not d["server_version"]:
                raise ValueError(f"server_version must be text, got {d['server_version']!r}")
            out["server_version"] = d["server_version"]
        out.update(cls._check_extra_host(d))
        return out

    @classmethod
    def host(cls, policy: Any, *, checkpoint: Any, config: Mapping[str, Any], rate_hz: float,
             allow_fakes: bool) -> Hosted:
        """The client the station runs instead of ``policy`` (its verified policy for ``checkpoint``), for the
        server at the config's ``url``. Pinned to the checkpoint: its specs, horizon and ``dt``, its server version
        (config and checkpoint must agree), and the identity of the station's own policy (the checkpoint's artifact,
        or its settings), so every reply must come from exactly that. Refused (``ServerRefused``) when the server
        does not serve it or its round trip does not fit in half the control period. Whatever fails (Ctrl-C
        included) closes the client. Close the result when the run ends."""
        cfg = cls.check_host_config(config)
        ex = checkpoint.execution
        want_sha = ex.extra.get("artifact_sha256")
        own_sha = getattr(policy, "artifact_sha256", None)
        if own_sha != want_sha:
            raise ServerRefused(f"the station's policy holds artifact {str(own_sha)[:12]}, checkpoint {checkpoint.id} "
                                f"states {str(want_sha)[:12]}: nothing to pin")
        identity = served_identity(policy, want_sha)
        pins = [v for v in (cfg.get("server_version"), ex.server_version) if v is not None]
        if len(set(pins)) > 1:
            raise ServerRefused(f"the config pins server version {pins[0]!r}, checkpoint {checkpoint.id} was built "
                                f"for {pins[1]!r}")
        stated = {k: v for k, v in ex.key_map.items() if k in {p.key for p in ex.observation_spec}}
        differ = sorted(k for k, v in stated.items() if cfg["keys"].get(k) != v)
        if differ:
            raise ServerRefused(f"the config's keys for {differ} differ from checkpoint {checkpoint.id}'s key_map")
        extra = {k: cfg[k] for k in cls.EXTRA_HOST_KEYS if k in cfg}
        client = None
        try:
            try:
                client = cls.connect(cfg["url"], observation_spec=ex.observation_spec, action_spec=ex.action_spec,
                                     horizon=ex.horizon, dt=ex.dt, keys=cfg["keys"], timeout_s=cfg["timeout_s"],
                                     identity=identity, server_version=pins[0] if pins else None, **extra)
            except ServerRefused as e:
                raise ServerRefused(f"checkpoint {checkpoint.id} is not served: {e}") from None
            except ValueError as e:
                raise ServerRefused(f"checkpoint {checkpoint.id} cannot run on {cls.WIRE}: {e}") from None
            probe = round_trips(client, PROBE_CALLS, warmup=PROBE_WARMUP)
            budget_ms = BUDGET_FRACTION * 1000.0 / float(rate_hz)
            if probe["p99_ms"] > budget_ms:
                raise ServerRefused(f"{cls.WIRE} server {cfg['url']}: round trip p99 {probe['p99_ms']:.2f} ms over "
                                    f"{probe['calls']} calls does not fit in half the control period ({budget_ms:.2f} "
                                    f"ms at {rate_hz:g} Hz)")
            client.reset()
        except BaseException:
            if client is not None:
                client.close()
            raise
        return Hosted(client, None, {"adapter": cls.ADAPTER_NAME, "wire": cls.WIRE, "profile": PROFILE,
                                     "url": cfg["url"], "served_by": "url",
                                     "server_version": client.server_version, "artifact_sha256": want_sha,
                                     "identity": client.identity, "timeout_s": cfg["timeout_s"],
                                     "handshake_sha256": client.loaded["handshake_sha256"],
                                     **{k: probe[k] for k in ("calls", "p50_ms", "p99_ms")}})


_BOUND: dict[tuple[type, frozenset[str]], type] = {}
_BOUND_LOCK = threading.Lock()


def client_class(base: type, capabilities: frozenset[str]) -> type:
    """The subclass of ``base`` that states ``capabilities``; one per set, made once (``has`` reads the class)."""
    if capabilities == frozenset(base.CAPABILITIES):
        return base
    with _BOUND_LOCK:
        key = (base, capabilities)
        if key not in _BOUND:
            _BOUND[key] = type(f"{base.__name__}[{','.join(sorted(capabilities - {'chunks', 'remote'}))}]", (base,),
                               {"CAPABILITIES": capabilities, "__doc__": base.__doc__, "__module__": base.__module__})
        return _BOUND[key]


def left_s(deadline: float, where: str, what: str, timeout_s: float) -> float:
    """Seconds left before ``deadline``; none left is a ``RemoteTimeout``."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise RemoteTimeout(f"{where}: no reply to {what} within {timeout_s:g} s")
    return left
