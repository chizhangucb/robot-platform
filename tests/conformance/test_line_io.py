"""Line I/O conformance: typed signals, outputs only writable, inputs only set by the line."""
import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import SignalSpec, Unsupported
from rplat.slots.ops import SIGNAL_TYPES

pytestmark = slot_targets("line_io")

SAMPLE = {"bool": True, "int": 3, "float": 1.5}
WRONG = {"bool": "yes", "int": "3", "float": "1.5"}


@pytest.fixture
def line(adapter):
    adapter.connect()
    yield adapter
    adapter.disconnect()


def test_signals_are_declared(line):
    sigs = line.signals()
    assert sigs and all(isinstance(s, SignalSpec) for s in sigs)
    assert len({s.name for s in sigs}) == len(sigs)


def test_reads_are_typed(line):
    for s in line.signals():
        assert isinstance(line.read(s.name), SIGNAL_TYPES[s.type])


def test_outputs_take_their_type_only(line):
    outs = [s for s in line.signals() if s.direction == "out"]
    for s in outs:
        line.write(s.name, SAMPLE[s.type])
        assert line.read(s.name) == SAMPLE[s.type]
        with pytest.raises(TypeError):
            line.write(s.name, WRONG[s.type])


def test_inputs_cannot_be_written(line):
    for s in line.signals():
        if s.direction == "in":
            with pytest.raises(PermissionError):
                line.write(s.name, SAMPLE[s.type])


def test_unknown_signal_is_key_error(line):
    with pytest.raises(KeyError):
        line.read("no_such_signal")
    with pytest.raises(KeyError):
        line.write("no_such_signal", True)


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
