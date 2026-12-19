"""Line I/O conformance: typed signals, outputs only writable, inputs only set by the line."""

import pytest
from harness import assert_may_move, lacks, needs, needs_motion, slot_targets

from rplat.safety.conformance import fake_write_output
from rplat.slots import SignalSpec, Unsupported
from rplat.slots.ops import SIGNAL_TYPES

# the test-server adapters (modbus_testserver, opcua_testserver) talk TCP to a server they start on 127.0.0.1 only
pytestmark = [slot_targets("line_io"), pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]

SAMPLE = {"bool": True, "int": 3, "float": 1.5}
WRONG = {"bool": "yes", "int": "3", "float": "1.5"}


@pytest.fixture
def line(adapter):
    adapter.connect()
    yield adapter
    adapter.disconnect()


@pytest.fixture
def writable(line):
    """Outputs move conveyors and grippers: conformance writes them on fakes only (ADR 0005)."""
    needs_motion(line)
    assert_may_move(line)
    return line


def test_signals_are_declared(line):
    sigs = line.signals()
    assert sigs and all(isinstance(s, SignalSpec) for s in sigs)
    assert len({s.name for s in sigs}) == len(sigs)


def test_reads_are_typed(line):
    for s in line.signals():
        assert isinstance(line.read(s.name), SIGNAL_TYPES[s.type])


def test_outputs_take_their_type_only(writable):
    outs = [s for s in writable.signals() if s.direction == "out"]
    for s in outs:
        fake_write_output(writable, s.name, SAMPLE[s.type])
        assert writable.read(s.name) == SAMPLE[s.type]
        with pytest.raises(TypeError):
            fake_write_output(writable, s.name, WRONG[s.type])


def test_inputs_cannot_be_written(writable):
    for s in writable.signals():
        if s.direction == "in":
            with pytest.raises(PermissionError):
                fake_write_output(writable, s.name, SAMPLE[s.type])


def test_unknown_signal_is_key_error(line):
    with pytest.raises(KeyError):
        line.read("no_such_signal")


def test_unknown_output_is_key_error(writable):
    with pytest.raises(KeyError):
        fake_write_output(writable, "no_such_signal", True)


def test_a_real_line_names_its_hardware(adapter):
    if not adapter.FAKE:
        assert any(r.startswith("hardware:") for r in adapter.REQUIRES)


def test_not_connected_is_refused(adapter):
    with pytest.raises(RuntimeError):
        adapter.read(adapter.signals()[0].name)


def test_inject(line):
    needs(line, "inject")
    for s in line.signals():
        if s.direction == "in":
            line.inject(s.name, SAMPLE[s.type])
            assert line.read(s.name) == SAMPLE[s.type]
        else:
            with pytest.raises(PermissionError):
                line.inject(s.name, SAMPLE[s.type])


def test_no_inject_is_refused(line):
    lacks(line, "inject")
    with pytest.raises(Unsupported):
        line.inject(line.signals()[0].name, True)
