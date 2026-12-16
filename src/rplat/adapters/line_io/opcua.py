"""OPC UA line I/O: a PLC's signals as variables on an OPC UA server (extra ``opcua``, asyncua).

``opcua`` talks to a real PLC. It never states ``FAKE`` and names its hardware, so System 0 needs a start token
from a person at the station before it writes an output, and conformance never writes to it (ADR 0005).
``opcua_testserver`` runs the same code against a local OPC UA server it starts itself on 127.0.0.1: it states
``FAKE`` and its backend is checked live.

Signal map, one entry per signal, nothing defaulted::

    endpoint: opc.tcp://plc.local:4840/
    signals:
      cycle_start: {direction: in, type: bool, node: "ns=2;s=Line.CycleStart"}
      done: {direction: out, type: bool, node: "ns=2;s=Line.Done"}

bool is an OPC UA Boolean, int an Int32, float a Double. A value the server returns in another type is refused,
never converted. Every output write is read back.
"""
from __future__ import annotations

import threading
from typing import Any, Mapping

from rplat.adapters.line_io._common import LOCAL_HOST, candidate_ports, parse_signals, typed
from rplat.slots import LineIO, SignalSpec, fake_backend, register

INT32 = (-(2**31), 2**31 - 1)
NAMESPACE = "urn:rplat:line"


def _node(name: str, v: Any) -> str:
    if not isinstance(v, str) or not v.strip() or "=" not in v:
        raise ValueError(f"line_io opcua: signal {name!r}: node must be an OPC UA node id such as "
                         f"'ns=2;s=Line.Done', got {v!r}")
    return v.strip()


def _variant(spec_type: str) -> Any:
    from asyncua import ua

    return {"bool": ua.VariantType.Boolean, "int": ua.VariantType.Int32, "float": ua.VariantType.Double}[spec_type]


def _check_type(spec: SignalSpec, value: Any) -> Any:
    """What the server returned, if it is exactly the signal's type; else ConnectionError naming it."""
    ok = {"bool": type(value) is bool, "int": type(value) is int,
          "float": type(value) is float}[spec.type]
    if not ok:
        raise ConnectionError(f"line_io opcua: signal {spec.name!r} is a {spec.type}, the server returned "
                              f"{type(value).__name__} {value!r}")
    return value


@register("line_io", "opcua")
class OpcUaLine(LineIO):
    """A PLC over OPC UA: inputs read, outputs written and read back. Real hardware; needs the extra."""

    REQUIRES = ("hardware:opcua_plc", "pkg:asyncua")
    BLOCKS = "line signals (cycle start and done) from an OPC UA PLC"

    def __init__(self, endpoint: str, *, signals: Mapping[str, Any], timeout_s: float = 2.0):
        if not isinstance(endpoint, str) or not endpoint.startswith("opc.tcp://"):
            raise ValueError(f"line_io opcua: endpoint must be an opc.tcp:// address, got {endpoint!r}")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 0 < timeout_s <= 30:
            raise ValueError(f"line_io opcua: timeout_s must be more than 0 and at most 30, got {timeout_s!r}")
        parsed = parse_signals(signals, "opcua", {"node": _node})
        self._specs = {n: s for n, (s, _) in parsed.items()}
        self._nodes = {n: loc["node"] for n, (_, loc) in parsed.items()}
        dup = {v for v in self._nodes.values() if list(self._nodes.values()).count(v) > 1}
        if dup:
            raise ValueError(f"line_io opcua: two signals share node {sorted(dup)}")
        self.endpoint, self.timeout_s = endpoint, float(timeout_s)
        self._client: Any = None
        self._io = threading.Lock()

    def _open_client(self) -> Any:
        from asyncua.sync import Client

        self._made = Client(self.endpoint, timeout=self.timeout_s)
        return self._made

    def connect(self) -> None:
        with self._io:
            if self._client is not None:
                return
            client = self._open_client()
            try:
                client.connect()
            except Exception as e:  # noqa: BLE001
                try:
                    client.tloop.stop()
                except Exception:  # noqa: BLE001,S110 (best effort: the connect failure is what is raised)
                    pass
                raise ConnectionError(f"line_io opcua: cannot reach {self.endpoint}: {type(e).__name__}: {e}") from None
            self._client = client

    def disconnect(self) -> None:
        with self._io:
            client, self._client = self._client, None
            if client is not None:
                client.disconnect()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def signals(self) -> tuple[SignalSpec, ...]:
        return tuple(self._specs.values())

    def _spec(self, signal: str) -> SignalSpec:
        if self._client is None:
            raise RuntimeError("line I/O is not connected")
        if signal not in self._specs:
            raise KeyError(f"no signal {signal!r}")
        return self._specs[signal]

    def _read_raw(self, signal: str) -> Any:
        c = self._client
        if c is None:
            raise RuntimeError("line I/O is not connected")
        try:
            return c.get_node(self._nodes[signal]).read_value()
        except Exception as e:  # noqa: BLE001
            raise ConnectionError(f"line_io opcua: reading {signal!r} failed: {type(e).__name__}: {e}") from None

    def read(self, signal: str) -> Any:
        spec = self._spec(signal)
        with self._io:
            return _check_type(spec, self._read_raw(signal))

    def write_output(self, signal: str, value: Any) -> None:
        spec = self._spec(signal)
        if spec.direction != "out":
            raise PermissionError(f"{signal!r} is an input: the line sets it")
        v = typed(spec, value)
        if spec.type == "int" and not INT32[0] <= v <= INT32[1]:
            raise ValueError(f"signal {signal!r} is an Int32, got {v}")
        from asyncua import ua

        with self._io:
            c = self._client
            if c is None:
                raise RuntimeError("line I/O is not connected")
            try:
                c.get_node(self._nodes[signal]).write_value(ua.DataValue(ua.Variant(v, _variant(spec.type))))
            except Exception as e:  # noqa: BLE001
                raise ConnectionError(f"line_io opcua: writing {signal!r} failed: {type(e).__name__}: {e}") from None
            back = _check_type(spec, self._read_raw(signal))
        if back != v:
            raise ConnectionError(f"line_io opcua: wrote {signal!r} = {v!r}, the server reads back {back!r}")


TEST_SIGNALS = {
    "part_present": {"direction": "in", "type": "bool", "node": "ns=2;s=part_present"},
    "cycle_start": {"direction": "in", "type": "bool", "node": "ns=2;s=cycle_start"},
    "done": {"direction": "out", "type": "bool", "node": "ns=2;s=done"},
    "fault": {"direction": "out", "type": "bool", "node": "ns=2;s=fault"},
    "count": {"direction": "out", "type": "int", "node": "ns=2;s=count"},
}
_START = {"bool": False, "int": 0, "float": 0.0}


class LocalOpcUaServer:
    """An asyncua server on 127.0.0.1 with one variable per signal. Inputs are not writable by clients."""

    def __init__(self, specs: Mapping[str, SignalSpec]):
        self.specs = dict(specs)
        self.server: Any = None
        self.vars: dict[str, Any] = {}
        self.port = 0
        self.ns = -1  # the namespace index the server gave NAMESPACE
        self.running = False

    def start(self) -> "LocalOpcUaServer":
        from asyncua import ua
        from asyncua.sync import Server

        last: Exception | None = None
        for port in candidate_ports():
            srv = Server()
            try:
                srv.set_endpoint(f"opc.tcp://{LOCAL_HOST}:{port}/rplat/")
                srv.set_security_policy([ua.SecurityPolicyType.NoSecurity])
                idx = srv.register_namespace(NAMESPACE)
                obj = srv.nodes.objects.add_object(idx, "line")
                made = {}
                for name, spec in self.specs.items():
                    v = obj.add_variable(ua.NodeId(name, idx), name, _START[spec.type], varianttype=_variant(spec.type))
                    if spec.direction == "out":
                        v.set_writable()
                    made[name] = v
                srv.start()
            except Exception as e:  # noqa: BLE001 (a port in use: try the next)
                last = e
                try:
                    srv.tloop.stop()
                except Exception:  # noqa: BLE001,S110
                    pass
                continue
            self.server, self.vars, self.port, self.ns, self.running = srv, made, port, idx, True
            return self
        raise OSError(f"no free local port for the OPC UA test server: {last}")

    @property
    def endpoint(self) -> str:
        return f"opc.tcp://{LOCAL_HOST}:{self.port}/rplat/"

    def set(self, name: str, value: Any, spec_type: str) -> None:
        from asyncua import ua

        self.vars[name].write_value(ua.DataValue(ua.Variant(value, _variant(spec_type))))

    def stop(self) -> None:
        srv, self.server, self.running = self.server, None, False
        if srv is not None:
            srv.stop()


def _testserver_problem(dev: Any) -> str:
    d = vars(dev)
    if type(dev).__dict__.get("_open_client") is not _TEST_OPENER or "_open_client" in d:
        return "its client opener is not the test server's own"
    if d.get("_client") is None:
        return ""  # not connected: it reaches nothing
    srv = d.get("_server")
    if type(srv) is not LocalOpcUaServer or not srv.running:
        return "its local test server is not running"
    if d.get("endpoint") != srv.endpoint:
        return f"its client points at {d.get('endpoint')}, not the test server at {srv.endpoint}"
    client = d.get("_client")
    if client is not d.get("_made"):
        return "its client is not the one its test opener made"
    from asyncua.sync import Client

    url = getattr(getattr(client, "aio_obj", None), "server_url", None)
    if type(client) is not Client or url is None or url.geturl() != srv.endpoint:
        return f"its client does not reach the test server at {srv.endpoint}"
    return ""


@register("line_io", "opcua_testserver")
@fake_backend(_testserver_problem)
class OpcUaTestServerLine(OpcUaLine):
    """The opcua adapter's own code on a local OPC UA test server it starts (127.0.0.1). Tests only."""

    FAKE = True
    REQUIRES = ("pkg:asyncua",)
    CAPABILITIES = frozenset({"inject"})

    def __init__(self, *, signals: Mapping[str, Any] | None = None, timeout_s: float = 2.0):
        super().__init__(f"opc.tcp://{LOCAL_HOST}:1/rplat/", signals=TEST_SIGNALS if signals is None else signals,
                         timeout_s=timeout_s)
        self._server: Any = None
        self._made: Any = None  # the client the test opener made: the backend check holds the writer to it

    def _open_client(self) -> Any:
        from asyncua.sync import Client

        if self._server is None or not self._server.running:
            self._server = LocalOpcUaServer(self._specs).start()
            self.endpoint = self._server.endpoint
            # the test server's node ids: the namespace index it gave, one string id per signal
            self._nodes = {n: f"ns={self._server.ns};s={n}" for n in self._specs}
        self._made = Client(self.endpoint, timeout=self.timeout_s)
        return self._made

    def disconnect(self) -> None:
        try:
            super().disconnect()
        finally:
            srv, self._server = self._server, None
            if srv is not None:
                srv.stop()

    def inject(self, signal: str, value: Any) -> None:
        spec = self._spec(signal)
        if spec.direction != "in":
            raise PermissionError(f"{signal!r} is an output: only write_output sets it")
        v = typed(spec, value)
        if spec.type == "int" and not INT32[0] <= v <= INT32[1]:
            raise ValueError(f"signal {signal!r} is an Int32, got {v}")
        self._server.set(signal, v, spec.type)


_TEST_OPENER = OpcUaTestServerLine.__dict__["_open_client"]  # captured at import: a patched method is not it
