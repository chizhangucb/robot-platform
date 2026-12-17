"""A small Modbus TCP server for tests: the line side of ``modbus_testserver``, on 127.0.0.1 only.

Standard library only, written from the Modbus application protocol (MBAP header, function codes 1 to 6), so the
real ``modbus`` adapter's pymodbus client is checked against the wire protocol and not against pymodbus's own
server. Four tables, each a map of address to value: coils (``co``, ours to write), discrete inputs (``di``, the
line's), holding registers (``hr``, ours) and input registers (``ir``, the line's). Only declared addresses exist:
anything else is a Modbus exception (illegal data address), never a zero. A request for another unit id is
refused with exception 0x0B (gateway target failed to respond).
"""
from __future__ import annotations

import socket
import socketserver
import struct
import threading
from typing import Any

from rplat.adapters.line_io._common import LOCAL_HOST, candidate_ports

TABLES = ("co", "di", "hr", "ir")
READS = {1: "co", 2: "di", 3: "hr", 4: "ir"}
BITS = frozenset({"co", "di"})
ILLEGAL_FUNCTION, ILLEGAL_ADDRESS, ILLEGAL_VALUE, GATEWAY_NO_RESPONSE = 0x01, 0x02, 0x03, 0x0B


class ModbusStore:
    """The four tables, one lock. ``set`` is the line's side (any table); the wire writes only ``co`` and ``hr``."""

    def __init__(self, layout: dict[str, set[int]]):
        unknown = set(layout) - set(TABLES)
        if unknown:
            raise ValueError(f"unknown Modbus tables {sorted(unknown)}")
        self._lock = threading.Lock()
        self._t: dict[str, dict[int, int]] = {t: {a: 0 for a in layout.get(t, ())} for t in TABLES}

    def get(self, table: str, address: int) -> int:
        with self._lock:
            return self._t[table][address]

    def set(self, table: str, address: int, value: int) -> None:
        with self._lock:
            if address not in self._t[table]:
                raise KeyError(f"no {table} address {address}")
            self._t[table][address] = int(value)

    def read(self, table: str, start: int, count: int) -> list[int] | None:
        with self._lock:
            t = self._t[table]
            if any(a not in t for a in range(start, start + count)):
                return None
            return [t[a] for a in range(start, start + count)]

    def write(self, table: str, address: int, value: int) -> bool:
        with self._lock:
            if address not in self._t[table]:
                return False
            self._t[table][address] = value
            return True


def _pdu(store: ModbusStore, pdu: bytes) -> bytes:
    """One request PDU to its response PDU."""
    fc = pdu[0] if pdu else 0

    def err(code: int) -> bytes:
        return bytes([fc | 0x80, code])

    if fc in READS:
        if len(pdu) != 5:
            return err(ILLEGAL_VALUE)
        start, count = struct.unpack(">HH", pdu[1:5])
        table = READS[fc]
        if not 1 <= count <= (2000 if table in BITS else 125):
            return err(ILLEGAL_VALUE)
        vals = store.read(table, start, count)
        if vals is None:
            return err(ILLEGAL_ADDRESS)
        if table in BITS:
            packed = bytearray((count + 7) // 8)
            for i, v in enumerate(vals):
                if v:
                    packed[i // 8] |= 1 << (i % 8)
            return bytes([fc, len(packed)]) + bytes(packed)
        return bytes([fc, 2 * count]) + struct.pack(f">{count}H", *vals)
    if fc in (5, 6):
        if len(pdu) != 5:
            return err(ILLEGAL_VALUE)
        address, raw = struct.unpack(">HH", pdu[1:5])
        if fc == 5:
            if raw not in (0xFF00, 0x0000):
                return err(ILLEGAL_VALUE)
            ok = store.write("co", address, 1 if raw == 0xFF00 else 0)
        else:
            ok = store.write("hr", address, raw)
        return pdu if ok else err(ILLEGAL_ADDRESS)
    return err(ILLEGAL_FUNCTION)


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: LocalModbusServer = self.server.owner  # type: ignore[attr-defined]
        sock: socket.socket = self.request
        while not srv.stopping.is_set():
            head = _recv(sock, 7)
            if head is None:
                return
            tid, proto, length, unit = struct.unpack(">HHHB", head)
            if proto != 0 or not 2 <= length <= 254:
                return  # not Modbus TCP: drop the connection
            pdu = _recv(sock, length - 1)
            if pdu is None:
                return
            if unit != srv.unit_id:
                out = bytes([(pdu[0] if pdu else 0) | 0x80, GATEWAY_NO_RESPONSE])
            else:
                out = _pdu(srv.store, pdu)
            sock.sendall(struct.pack(">HHHB", tid, 0, len(out) + 1, unit) + out)


def _recv(sock: socket.socket, n: int) -> bytes | None:
    buf = b""
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except OSError:
            return None
        if not chunk:
            return None
        buf += chunk
    return buf


class _TCP(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


class LocalModbusServer:
    """Serves ``store`` on 127.0.0.1 at a test port (``RPLAT_TEST_PORTS`` or one the OS picks) until ``stop``."""

    def __init__(self, store: ModbusStore, unit_id: int = 1):
        self.store, self.unit_id = store, unit_id
        self.stopping = threading.Event()
        self._tcp: _TCP | None = None
        self._thread: threading.Thread | None = None
        self.host, self.port = LOCAL_HOST, 0

    def start(self) -> "LocalModbusServer":
        last: OSError | None = None
        for port in candidate_ports():
            try:
                tcp = _TCP((LOCAL_HOST, port), _Handler)
            except OSError as e:
                last = e
                continue
            tcp.owner = self  # type: ignore[attr-defined]
            self._tcp, self.port = tcp, tcp.server_address[1]
            self._thread = threading.Thread(target=tcp.serve_forever, kwargs={"poll_interval": 0.05},
                                            name=f"modbus-test-server:{self.port}", daemon=True)
            self._thread.start()
            return self
        raise OSError(f"no free local port for the Modbus test server: {last}")

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self.stopping.is_set()

    def stop(self) -> None:
        self.stopping.set()
        tcp, self._tcp = self._tcp, None
        if tcp is not None:
            tcp.shutdown()
            tcp.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def facts(self) -> dict[str, Any]:
        return {"host": self.host, "port": self.port, "unit_id": self.unit_id}
