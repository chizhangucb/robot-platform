"""Modbus TCP line I/O: a PLC's signals as coils, discrete inputs and registers (extra ``modbus``).

``modbus`` talks to a real PLC. It never states ``FAKE`` and names its hardware, so System 0 needs a start token
from a person at the station before it writes an output, and conformance never writes to it (ADR 0005).
``modbus_testserver`` runs the same code against a local test server it starts itself on 127.0.0.1
(``_modbus_server``): it states ``FAKE`` and its backend is checked live, so a client pointed anywhere else is
refused by name, never read as a fake.

Signal map, one entry per signal, nothing defaulted::

    signals:
      cycle_start: {direction: in, type: bool, address: 0}    # discrete input 0 (the line sets it)
      part_present: {direction: in, type: bool, address: 1}
      done: {direction: out, type: bool, address: 0}          # coil 0 (we set it)
      count: {direction: out, type: int, address: 0}          # holding register 0

Inputs are discrete inputs (bool) or input registers (int); outputs are coils (bool) or holding registers (int).
An int is one unsigned 16-bit register, 0 to 65535. Floats are refused at load: a PLC's float layout (word order)
is not standard, so none is guessed. Every output write is read back; a PLC that does not hold the value written
raises.
"""
from __future__ import annotations

import threading
from typing import Any, Mapping

from rplat.adapters.line_io._common import LOCAL_HOST, parse_signals, typed
from rplat.slots import LineIO, SignalSpec, fake_backend, register

#: (direction, type) -> Modbus table: co coils, di discrete inputs, hr holding registers, ir input registers
TABLE = {("in", "bool"): "di", ("in", "int"): "ir", ("out", "bool"): "co", ("out", "int"): "hr"}
REGISTER_MAX = 0xFFFF


def _address(name: str, v: Any) -> int:
    if type(v) is not int or not 0 <= v <= 0xFFFF:
        raise ValueError(f"line_io modbus: signal {name!r}: address must be a whole number 0 to 65535, got {v!r}")
    return v


def _layout(signals: Mapping[str, tuple[SignalSpec, dict[str, Any]]]) -> dict[str, tuple[str, int]]:
    """name -> (table, address). Floats and two signals at one address are refused."""
    out: dict[str, tuple[str, int]] = {}
    seen: dict[tuple[str, int], str] = {}
    for name, (spec, loc) in signals.items():
        if spec.type == "float":
            raise ValueError(f"line_io modbus: signal {name!r} is a float: not supported (no standard register "
                             "layout for floats); use an int register and scale it")
        key = (TABLE[(spec.direction, spec.type)], loc["address"])
        if key in seen:
            raise ValueError(f"line_io modbus: signals {seen[key]!r} and {name!r} share {key[0]} address {key[1]}")
        seen[key] = name
        out[name] = key
    return out


@register("line_io", "modbus")
class ModbusLine(LineIO):
    """A PLC over Modbus TCP: inputs read, outputs written and read back. Real hardware; needs the extra."""

    REQUIRES = ("hardware:modbus_plc", "pkg:pymodbus")
    BLOCKS = "line signals (cycle start and done) from a Modbus PLC"

    def __init__(self, host: str, *, signals: Mapping[str, Any], port: int = 502, device_id: int = 1,
                 timeout_s: float = 1.0):
        if not isinstance(host, str) or not host.strip():
            raise ValueError(f"line_io modbus: host must be a non-empty string, got {host!r}")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(f"line_io modbus: port must be 1 to 65535, got {port!r}")
        if type(device_id) is not int or not 0 <= device_id <= 247:
            raise ValueError(f"line_io modbus: device_id must be 0 to 247, got {device_id!r}")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not 0 < timeout_s <= 30:
            raise ValueError(f"line_io modbus: timeout_s must be more than 0 and at most 30, got {timeout_s!r}")
        parsed = parse_signals(signals, "modbus", {"address": _address})
        self._specs = {n: s for n, (s, _) in parsed.items()}
        self._where = _layout(parsed)
        self.host, self.port, self.device_id, self.timeout_s = host, port, device_id, float(timeout_s)
        self._client: Any = None
        self._io = threading.Lock()

    # ------------------------------------------------------------ connection

    def _open_client(self) -> Any:
        from pymodbus.client import ModbusTcpClient

        return ModbusTcpClient(self.host, port=self.port, timeout=self.timeout_s, retries=0)

    def connect(self) -> None:
        with self._io:
            if self._client is not None:
                return
            client = self._open_client()
            if not client.connect():
                client.close()
                raise ConnectionError(f"line_io modbus: cannot reach the PLC at {self.host}:{self.port}")
            self._client = client

    def disconnect(self) -> None:
        with self._io:
            client, self._client = self._client, None
            if client is not None:
                client.close()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def signals(self) -> tuple[SignalSpec, ...]:
        return tuple(self._specs.values())

    # ------------------------------------------------------------ reads and writes

    def _spec(self, signal: str) -> SignalSpec:
        if self._client is None:
            raise RuntimeError("line I/O is not connected")
        if signal not in self._specs:
            raise KeyError(f"no signal {signal!r}")
        return self._specs[signal]

    def _read_raw(self, table: str, address: int) -> int:
        """One value, or ConnectionError naming the PLC's answer. Caller holds ``_io``."""
        c = self._client
        if c is None:
            raise RuntimeError("line I/O is not connected")
        call = {"co": c.read_coils, "di": c.read_discrete_inputs, "hr": c.read_holding_registers,
                "ir": c.read_input_registers}[table]
        try:
            r = call(address, count=1, device_id=self.device_id)
        except Exception as e:  # noqa: BLE001 (any client failure is named, never a value)
            raise ConnectionError(f"line_io modbus: reading {table} {address} failed: {type(e).__name__}: {e}") from None
        if r.isError():
            raise ConnectionError(f"line_io modbus: the PLC refused reading {table} {address}: {r}")
        if table in ("co", "di"):
            bits = list(getattr(r, "bits", None) or [])
            if not bits:
                raise ConnectionError(f"line_io modbus: the PLC answered {table} {address} with no value")
            return 1 if bits[0] else 0
        regs = list(getattr(r, "registers", None) or [])
        if len(regs) != 1 or type(regs[0]) is not int or not 0 <= regs[0] <= REGISTER_MAX:
            raise ConnectionError(f"line_io modbus: the PLC answered {table} {address} with {regs!r}")
        return regs[0]

    def read(self, signal: str) -> Any:
        spec = self._spec(signal)
        table, address = self._where[signal]
        with self._io:
            raw = self._read_raw(table, address)
        return bool(raw) if spec.type == "bool" else raw

    def write_output(self, signal: str, value: Any) -> None:
        spec = self._spec(signal)
        if spec.direction != "out":
            raise PermissionError(f"{signal!r} is an input: the line sets it")
        v = typed(spec, value)
        if spec.type == "int" and not 0 <= v <= REGISTER_MAX:
            raise ValueError(f"signal {signal!r} is one 16-bit register: 0 to {REGISTER_MAX}, got {v}")
        table, address = self._where[signal]
        with self._io:
            c = self._client
            if c is None:
                raise RuntimeError("line I/O is not connected")
            try:
                r = (c.write_coil(address, bool(v), device_id=self.device_id) if table == "co"
                     else c.write_register(address, int(v), device_id=self.device_id))
            except Exception as e:  # noqa: BLE001
                raise ConnectionError(f"line_io modbus: writing {signal!r} failed: {type(e).__name__}: {e}") from None
            if r.isError():
                raise ConnectionError(f"line_io modbus: the PLC refused writing {signal!r}: {r}")
            back = self._read_raw(table, address)
        if back != int(v):
            raise ConnectionError(f"line_io modbus: wrote {signal!r} = {v!r}, the PLC reads back {back!r}")


#: the default test map: the fake PLC's signals, at the first addresses of each table
TEST_SIGNALS = {
    "part_present": {"direction": "in", "type": "bool", "address": 0},
    "cycle_start": {"direction": "in", "type": "bool", "address": 1},
    "done": {"direction": "out", "type": "bool", "address": 0},
    "fault": {"direction": "out", "type": "bool", "address": 1},
    "count": {"direction": "out", "type": "int", "address": 0},
}


def _testserver_problem(dev: Any) -> str:
    """"" when ``dev`` runs on the local test server it started itself, right now; else why not."""
    from rplat.adapters.line_io._modbus_server import LocalModbusServer, ModbusStore

    d = vars(dev)
    srv, store = d.get("_server"), d.get("_store")
    if type(store) is not ModbusStore:
        return "its store is not the local test store"
    if type(dev).__dict__.get("_open_client") is not _TEST_OPENER or "_open_client" in d:
        return "its client opener is not the test server's own"
    if d.get("_client") is None:
        return ""  # not connected: it reaches nothing
    if type(srv) is not LocalModbusServer or not srv.running or vars(srv).get("store") is not store:
        return "its local test server is not running on its own store"
    if d.get("host") != LOCAL_HOST or d.get("port") != srv.port:
        return f"its client points at {d.get('host')}:{d.get('port')}, not the test server at {LOCAL_HOST}:{srv.port}"
    return _client_problem(d.get("_client"), d.get("_made"), srv.port)


def _client_problem(client: Any, made: Any, port: int) -> str:
    """The client that writes is the one the test opener made, a pymodbus TCP client aimed at the test server."""
    from pymodbus.client import ModbusTcpClient

    if client is not made:
        return "its client is not the one its test opener made"
    params = getattr(client, "comm_params", None)
    if type(client) is not ModbusTcpClient or getattr(params, "host", None) != LOCAL_HOST \
            or getattr(params, "port", None) != port:
        return f"its client does not reach the test server at {LOCAL_HOST}:{port}"
    return ""


@register("line_io", "modbus_testserver")
@fake_backend(_testserver_problem)
class ModbusTestServerLine(ModbusLine):
    """The modbus adapter's own code on a local Modbus TCP test server it starts (127.0.0.1). Tests only."""

    FAKE = True
    REQUIRES = ("pkg:pymodbus",)
    CAPABILITIES = frozenset({"inject"})

    def __init__(self, *, signals: Mapping[str, Any] | None = None, device_id: int = 1, timeout_s: float = 1.0):
        super().__init__(LOCAL_HOST, signals=TEST_SIGNALS if signals is None else signals, port=1,
                         device_id=device_id, timeout_s=timeout_s)
        from rplat.adapters.line_io._modbus_server import ModbusStore

        layout: dict[str, set[int]] = {}
        for table, address in self._where.values():
            layout.setdefault(table, set()).add(address)
        self._store = ModbusStore(layout)
        self._server: Any = None
        self._made: Any = None  # the client the test opener made: the backend check holds the writer to it

    def _open_client(self) -> Any:
        from pymodbus.client import ModbusTcpClient

        from rplat.adapters.line_io._modbus_server import LocalModbusServer

        if self._server is None or not self._server.running:
            self._server = LocalModbusServer(self._store, unit_id=self.device_id).start()
            self.port = self._server.port
        self._made = ModbusTcpClient(LOCAL_HOST, port=self._server.port, timeout=self.timeout_s, retries=0)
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
        if spec.type == "int" and not 0 <= v <= REGISTER_MAX:
            raise ValueError(f"signal {signal!r} is one 16-bit register: 0 to {REGISTER_MAX}, got {v}")
        table, address = self._where[signal]
        self._store.set(table, address, int(v))


_TEST_OPENER = ModbusTestServerLine.__dict__["_open_client"]  # captured at import: a patched method is not it
