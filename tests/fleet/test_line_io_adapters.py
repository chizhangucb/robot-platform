"""C03 the Modbus TCP and OPC UA line adapters: settings refused by name, fake backends checked live, writes read back.

Conformance (tests/conformance/test_line_io.py) runs the slot contract on modbus_testserver and opcua_testserver.
These are the adapter's own rules beside it.
"""

import socket
import struct

import pytest

from rplat import slots
from rplat.adapters.line_io import _common
from rplat.adapters.line_io._modbus_server import LocalModbusServer, ModbusStore
from rplat.adapters.line_io.modbus import TEST_SIGNALS, ModbusLine, ModbusTestServerLine
from rplat.safety import SafetyLimits, System0
from rplat.slots import FakeDeviceRefused

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

SIG = {
    "cycle_start": {"direction": "in", "type": "bool", "address": 0},
    "done": {"direction": "out", "type": "bool", "address": 0},
}


@pytest.fixture
def server():
    store = ModbusStore({"di": {0, 1}, "co": {0, 1}, "hr": {0}, "ir": {0}})
    srv = LocalModbusServer(store).start()
    yield srv
    srv.stop()


@pytest.fixture
def testline():
    line = ModbusTestServerLine()
    line.connect()
    yield line
    line.disconnect()


# ---------------------------------------------------------------- settings


@pytest.mark.parametrize(
    "signals,why",
    [
        (None, "non-empty mapping"),
        ({}, "non-empty mapping"),
        ({"Done": {"direction": "out", "type": "bool", "address": 0}}, "lower case"),
        ({"done": {"direction": "out", "type": "bool"}}, r"missing \['address'\]"),
        ({"done": {"direction": "out", "type": "bool", "address": 0, "unit": 1}}, r"unknown \['unit'\]"),
        ({"done": {"direction": "both", "type": "bool", "address": 0}}, "direction"),
        ({"done": {"direction": "out", "type": "str", "address": 0}}, "type"),
        ({"done": {"direction": "out", "type": "bool", "address": -1}}, "address"),
        ({"done": {"direction": "out", "type": "bool", "address": 65536}}, "address"),
        ({"done": {"direction": "out", "type": "bool", "address": True}}, "address"),
        ({"done": {"direction": "out", "type": "bool", "address": "0"}}, "address"),
        ({"speed": {"direction": "out", "type": "float", "address": 0}}, "float"),
        (
            {
                "a": {"direction": "out", "type": "bool", "address": 3},
                "b": {"direction": "out", "type": "bool", "address": 3},
            },
            "share co address 3",
        ),
    ],
)
def test_modbus_settings_are_refused_by_name(signals, why):
    with pytest.raises(ValueError, match=why):
        ModbusLine("plc.local", signals=signals)


def test_an_input_and_an_output_may_share_a_number_in_different_tables():
    ModbusLine("plc.local", signals=SIG)  # discrete input 0 and coil 0 are different places


@pytest.mark.parametrize(
    "kw",
    [
        {"host": ""},
        {"host": None},
        {"port": 0},
        {"port": 70000},
        {"port": "502"},
        {"device_id": 300},
        {"timeout_s": 0},
        {"timeout_s": True},
    ],
)
def test_modbus_connection_settings_are_refused(kw):
    args = {"host": "plc.local", **kw}
    host = args.pop("host")
    with pytest.raises(ValueError):
        ModbusLine(host, signals=SIG, **args)


def test_the_real_adapters_name_their_hardware_and_are_not_fakes():
    for name in ("modbus", "opcua"):
        cls = slots.adapters("line_io")[name]
        assert not slots.is_fake(cls) and any(r.startswith("hardware:") for r in cls.REQUIRES)
        assert not cls.available()[0]


@pytest.mark.parametrize("raw", ["x", "20100", "20199-20100", "80-90", "20100-70000"])
def test_a_test_port_range_that_does_not_parse_is_refused(monkeypatch, raw):
    monkeypatch.setenv(_common.TEST_PORTS_ENV, raw)
    with pytest.raises(ValueError, match=_common.TEST_PORTS_ENV):
        _common.candidate_ports()


def test_test_servers_bind_inside_the_given_range(monkeypatch):
    monkeypatch.setenv(_common.TEST_PORTS_ENV, "20100-20199")
    srv = LocalModbusServer(ModbusStore({"co": {0}})).start()
    try:
        assert 20100 <= srv.port <= 20199 and srv.host == "127.0.0.1"
    finally:
        srv.stop()


# ---------------------------------------------------------------- the real adapter's code on the wire


@pytest.fixture(autouse=True)
def _nothing_left_armed():
    """``s0_with`` starts System 0 and a test ends with it armed: stop it, since one left armed makes every later
    ``run_if_none_armed`` in this process (an episode's heap thaw, an agent motion's dry run) refuse."""
    from rplat.safety import system0

    before = set(system0._ALL.copy())
    yield
    for k, ref in system0._ALL.copy().items():
        s = ref()
        if k not in before and s is not None and s.armed:
            s.stop()


def s0_with(line):
    """System 0 on a fake arm with this line attached, started: the one way to write a line output."""
    robot = slots.create("robot", "fake")
    robot.connect()
    lim = SafetyLimits.from_equipment(robot.equipment(), watchdog_s=2, max_step=0.05)
    s0 = System0(robot, lim, line=line, clock_ns=lambda: 1_000_000_000)
    s0.start()
    return s0


def test_reads_land_from_the_plc_tables(server):
    line = ModbusLine("127.0.0.1", port=server.port, signals=TEST_SIGNALS)
    line.connect()
    try:
        server.store.set("di", 1, 1)
        assert line.read("cycle_start") is True and line.read("part_present") is False
        server.store.set("hr", 0, 65535)
        assert line.read("count") == 65535
    finally:
        line.disconnect()


def test_writes_through_system_0_land_in_the_plc_tables(testline):
    s0 = s0_with(testline)
    s0.line_output("done", True)
    s0.line_output("count", 65535)
    assert testline._store.get("co", 0) == 1 and testline._store.get("hr", 0) == 65535
    assert testline.read("done") is True and testline.read("count") == 65535


@pytest.mark.parametrize("value", [65536, -1])
def test_an_int_outside_one_register_is_refused_and_holds(testline, value):
    s0 = s0_with(testline)
    with pytest.raises(ValueError, match="0 to 65535"):
        s0.line_output("count", value)
    assert s0.latched and testline._store.get("hr", 0) == 0


def test_a_plc_that_does_not_hold_the_write_is_caught_and_holds(testline, monkeypatch):
    s0 = s0_with(testline)
    monkeypatch.setattr(testline._store, "write", lambda table, address, value: True)  # acks, keeps nothing
    with pytest.raises(ConnectionError, match="reads back"):
        s0.line_output("done", True)
    assert s0.latched


def test_another_unit_id_is_refused_not_read_as_zero(server):
    line = ModbusLine("127.0.0.1", port=server.port, signals=TEST_SIGNALS, device_id=7)
    line.connect()
    try:
        with pytest.raises(ConnectionError, match="refused"):
            line.read("cycle_start")
    finally:
        line.disconnect()


def test_an_address_the_plc_does_not_have_is_refused_not_read_as_zero(server):
    sig = {
        "cycle_start": {"direction": "in", "type": "bool", "address": 9},
        "done": {"direction": "out", "type": "bool", "address": 0},
    }
    line = ModbusLine("127.0.0.1", port=server.port, signals=sig)
    line.connect()
    try:
        with pytest.raises(ConnectionError, match="refused"):
            line.read("cycle_start")
    finally:
        line.disconnect()


def test_no_plc_at_the_address_is_a_named_connection_error():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]  # closed again: nothing listens there
    line = ModbusLine("127.0.0.1", port=port, signals=SIG, timeout_s=0.5)
    with pytest.raises(ConnectionError, match="cannot reach the PLC"):
        line.connect()
    assert not line.connected


def test_the_test_server_answers_the_wire_protocol(server):
    """Function codes it does not have and malformed requests get a Modbus exception, never a value."""
    with socket.create_connection(("127.0.0.1", server.port), timeout=2) as s:

        def ask(pdu, unit=1):
            s.sendall(struct.pack(">HHHB", 7, 0, len(pdu) + 1, unit) + pdu)
            head = s.recv(7)
            _, _, length, _ = struct.unpack(">HHHB", head)
            return s.recv(length - 1)

        assert ask(bytes([16, 0, 0, 0, 1])) == bytes([0x90, 0x01])  # write multiple registers: not here
        assert ask(struct.pack(">BHH", 1, 0, 0)) == bytes([0x81, 0x03])  # count 0
        assert ask(struct.pack(">BHH", 5, 0, 0x1234)) == bytes([0x85, 0x03])  # a coil is on or off
        assert ask(struct.pack(">BHH", 2, 0, 2)) == bytes([2, 1, 0])  # two inputs, both off
        assert ask(struct.pack(">BHH", 2, 0, 3)) == bytes([0x82, 0x02])  # address 2 does not exist
        assert ask(struct.pack(">BHH", 3, 0, 1), unit=9) == bytes([0x83, 0x0B])


# ---------------------------------------------------------------- the fake backend, asked live


def test_the_test_server_line_is_a_fake_only_on_its_own_server(testline, server):
    assert slots.is_fake(testline)
    testline.port = server.port  # pointed at another server: neither fake nor real
    with pytest.raises(FakeDeviceRefused, match="not the test server"):
        slots.is_fake(testline)


def test_a_replaced_client_is_not_the_test_servers(testline, server):
    """The check looks at the client that writes, not only at the host and port fields."""
    from pymodbus.client import ModbusTcpClient

    old = testline._client
    testline._client = ModbusTcpClient("127.0.0.1", port=server.port, timeout=1, retries=0)
    try:
        with pytest.raises(FakeDeviceRefused, match="not the one its test opener made"):
            slots.is_fake(testline)
        testline._made = testline._client  # even claimed as made: it reaches another server
        with pytest.raises(FakeDeviceRefused, match="does not reach the test server"):
            slots.is_fake(testline)
    finally:
        testline._client.close()
        testline._client = testline._made = old


def test_a_patched_opener_is_not_the_test_servers(testline):
    testline._open_client = lambda: None
    with pytest.raises(FakeDeviceRefused, match="opener"):
        slots.is_fake(testline)


def test_a_stopped_test_server_is_not_a_fake_backend(testline):
    testline._server.stop()
    with pytest.raises(FakeDeviceRefused, match="not running"):
        slots.is_fake(testline)


def test_a_disconnected_test_server_line_reaches_nothing_and_stops_its_server():
    line = ModbusTestServerLine()
    line.connect()
    srv = line._server
    line.disconnect()
    assert not srv.running and slots.is_fake(line)
    with pytest.raises(RuntimeError, match="not connected"):
        line.read("cycle_start")


def test_inject_refuses_outputs_and_bad_values(testline):
    with pytest.raises(PermissionError):
        testline.inject("done", True)
    with pytest.raises(TypeError):
        testline.inject("cycle_start", 1)
    with pytest.raises(KeyError):
        testline.inject("nope", True)


# ---------------------------------------------------------------- OPC UA


def _opcua():
    pytest.importorskip("asyncua", reason="line_io:opcua needs the opcua extra (pkg:asyncua)")
    from rplat.adapters.line_io import opcua

    return opcua


@pytest.mark.parametrize(
    "kw,why",
    [
        ({"endpoint": "http://plc:4840"}, "opc.tcp"),
        ({"signals": {"done": {"direction": "out", "type": "bool", "node": "Done"}}}, "node id"),
        (
            {
                "signals": {
                    "done": {"direction": "out", "type": "bool", "node": "ns=2;s=a"},
                    "fault": {"direction": "out", "type": "bool", "node": "ns=2;s=a"},
                }
            },
            "share node",
        ),
        ({"timeout_s": 0}, "timeout_s"),
    ],
)
def test_opcua_settings_are_refused_by_name(kw, why):
    from rplat.adapters.line_io.opcua import OpcUaLine

    args = {
        "endpoint": "opc.tcp://plc:4840/",
        "signals": {"done": {"direction": "out", "type": "bool", "node": "ns=2;s=Done"}},
        **kw,
    }
    with pytest.raises(ValueError, match=why):
        OpcUaLine(args.pop("endpoint"), **args)


def test_opcua_refuses_a_value_of_another_type():
    opcua = _opcua()
    line = opcua.OpcUaTestServerLine()
    line.connect()
    try:
        # the server's done is a Boolean; read it as if the map said int: refused, never converted
        line._specs["done"] = slots.SignalSpec("done", "out", "int")
        with pytest.raises(ConnectionError, match="is a int, the server returned bool"):
            line.read("done")
    finally:
        line.disconnect()


def test_opcua_test_server_line_is_a_fake_only_on_its_own_server():
    opcua = _opcua()
    line = opcua.OpcUaTestServerLine()
    line.connect()
    try:
        assert slots.is_fake(line)
        line.endpoint = "opc.tcp://127.0.0.1:1/rplat/"
        with pytest.raises(FakeDeviceRefused, match="not the test server"):
            slots.is_fake(line)
        line.endpoint = line._server.endpoint
        made, line._client = line._client, object()  # a client the opener did not make
        try:
            with pytest.raises(FakeDeviceRefused, match="not the one its test opener made"):
                slots.is_fake(line)
        finally:
            line._client = made
        assert slots.is_fake(line)
    finally:
        line.disconnect()
