"""Sensors conformance: declared modalities are delivered with their shape, dtype and capture times."""

import numpy as np
import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import ModalitySpec, Unsupported

pytestmark = slot_targets("sensors")


@pytest.fixture
def opened(adapter):
    adapter.open()
    yield adapter
    adapter.close()


def test_modalities_are_declared_and_unique(adapter):
    mods = adapter.modalities()
    assert mods and all(isinstance(m, ModalitySpec) for m in mods)
    assert len({m.key for m in mods}) == len(mods)
    assert all(m.serial.strip() for m in mods), "bind by unique id, never OS index"


def test_read_delivers_every_modality_as_declared(opened):
    for _ in range(3):
        got = opened.read()
        for m in opened.modalities():
            s = got[m.key]
            a = np.asarray(s.data)
            assert tuple(a.shape) == m.shape and a.dtype == np.dtype(m.dtype), m.key
            assert 0 < s.capture_time_ns <= s.receive_time_ns


def test_capture_times_never_go_back(opened):
    last: dict[str, int] = {}
    for _ in range(5):
        for k, s in opened.read().items():
            assert s.capture_time_ns >= last.get(k, 0)
            last[k] = s.capture_time_ns


def test_reference_image(opened):
    needs(opened, "reference_image")
    cams = [m.key for m in opened.modalities() if m.kind == "image"]
    assert cams and all(isinstance(opened.reference_image(k), bytes) for k in cams)
    with pytest.raises(KeyError):
        opened.reference_image("no-such-camera")


def test_no_reference_image_is_refused(opened):
    lacks(opened, "reference_image")
    with pytest.raises(Unsupported):
        opened.reference_image(opened.modalities()[0].key)
