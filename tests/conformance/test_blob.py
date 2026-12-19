"""Blob conformance: what every blob adapter (local, S3 under moto, real S3 or R2, fake) must do."""

import pytest
from harness import lacks, needs, slot_targets

from rplat.slots import Unsupported

pytestmark = slot_targets("blob")

ALL_BYTES = bytes(range(256)) * 4


def test_round_trip_any_bytes(adapter):
    adapter.put("a/b/c.bin", ALL_BYTES)
    assert adapter.get("a/b/c.bin") == ALL_BYTES
    adapter.put("empty", b"")
    assert adapter.get("empty") == b""


def test_overwrite_replaces(adapter):
    adapter.put("k", b"one")
    adapter.put("k", b"two")
    assert adapter.get("k") == b"two"


def test_missing_key_is_key_error(adapter):
    with pytest.raises(KeyError):
        adapter.get("nope/never")
    assert adapter.exists("nope/never") is False


def test_exists_and_delete(adapter):
    adapter.put("x/y", b"1")
    assert adapter.exists("x/y") is True
    adapter.delete("x/y")
    assert adapter.exists("x/y") is False
    adapter.delete("x/y")  # deleting a missing key is not an error
    with pytest.raises(KeyError):
        adapter.get("x/y")


def test_list_is_sorted_and_filtered_by_prefix(adapter):
    for k in ("s/2", "s/1", "t/1", "s/sub/3"):
        adapter.put(k, b"v")
    assert adapter.list("s/") == ["s/1", "s/2", "s/sub/3"]
    assert adapter.list("t/") == ["t/1"]
    assert adapter.list("none/") == []
    assert set(adapter.list()) >= {"s/1", "s/2", "s/sub/3", "t/1"}


def test_sizes_match_content(adapter):
    adapter.put("z/one", b"abc")
    adapter.put("z/two", b"")
    adapter.put("y/three", ALL_BYTES)
    assert adapter.sizes("z/") == {"z/one": 3, "z/two": 0}
    assert adapter.sizes("none/") == {}
    assert adapter.sizes()["y/three"] == len(ALL_BYTES)


@pytest.mark.parametrize("bad", ["", "/abs", "a/../b", "..", "a//b", "./a", "a/", "a\\b", "a\x00b"])
def test_bad_keys_are_refused_everywhere(adapter, bad):
    for call in (
        lambda: adapter.put(bad, b"x"),
        lambda: adapter.get(bad),
        lambda: adapter.exists(bad),
        lambda: adapter.delete(bad),
    ):
        with pytest.raises(ValueError):
            call()


def test_files_round_trip(adapter, tmp_path):
    src = tmp_path / "in.bin"
    src.write_bytes(ALL_BYTES)
    adapter.put_file("f/in.bin", str(src))
    out = adapter.get_file("f/in.bin", str(tmp_path / "deep" / "out.bin"))
    assert open(out, "rb").read() == ALL_BYTES


def test_local_path(adapter):
    needs(adapter, "local_path")
    adapter.put("p/q", b"data")
    assert open(adapter.path("p/q"), "rb").read() == b"data"


def test_no_local_path_is_refused(adapter):
    lacks(adapter, "local_path")
    with pytest.raises(Unsupported):
        adapter.path("p/q")
