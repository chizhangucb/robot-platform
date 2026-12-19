"""Metrics conformance: write and query by name, tags and time; NaN refused."""

import math

import pytest
from harness import slot_targets

pytestmark = slot_targets("metrics")


def test_write_and_query(adapter):
    adapter.write("lat_ms", 3.0, {"station": "a"}, t=10.0)
    adapter.write("lat_ms", 1.0, {"station": "a", "arm": "l"}, t=5.0)
    adapter.write("lat_ms", 7.0, {"station": "b"}, t=20.0)
    adapter.write("other", 9.0, {"station": "a"}, t=1.0)
    assert [(t, v) for t, v, _ in adapter.query("lat_ms")] == [(5.0, 1.0), (10.0, 3.0), (20.0, 7.0)]
    assert [v for _, v, _ in adapter.query("lat_ms", {"station": "a"})] == [1.0, 3.0]
    assert [v for _, v, _ in adapter.query("lat_ms", since=10.0)] == [3.0, 7.0]
    assert adapter.query("lat_ms", {"station": "a", "arm": "l"})[0][2] == {"station": "a", "arm": "l"}
    assert adapter.query("missing") == []


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_is_refused(adapter, bad):
    with pytest.raises(ValueError):
        adapter.write("x", bad, {})
    assert adapter.query("x") == []
