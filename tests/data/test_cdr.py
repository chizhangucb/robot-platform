import struct

import pytest

from rplat.data import msgs
from rplat.data.cdr import CDR_LE_HEADER, Codec, parse_schema


def test_known_bytes_for_a_joint_state():
    """Alignment is counted from after the 4 byte encapsulation header, as ROS 2 writes it."""
    m = {"header": msgs.header(1_000_000_002, "a"), "name": ["x"], "position": [1.5], "velocity": [], "effort": []}
    sch = msgs.schema(msgs.JOINT_STATE)
    body = (
        struct.pack("<iI", 1, 2)
        + struct.pack("<I", 2)
        + b"a\x00"
        + b"\x00\x00"  # stamp, frame_id, pad to 4
        + struct.pack("<I", 1)
        + struct.pack("<I", 2)
        + b"x\x00"
        + b"\x00\x00"  # name[0], pad to 4
        + struct.pack("<I", 1)
        + struct.pack("<d", 1.5)  # position, 8 aligned
        + struct.pack("<I", 0)
        + struct.pack("<I", 0)
    )  # velocity, effort
    assert sch.encode(m) == CDR_LE_HEADER + body
    assert sch.decode(sch.encode(m)) == m


@pytest.mark.parametrize("name", sorted(msgs.ROS2_SCHEMAS))
def test_every_schema_parses_and_its_dependencies_are_written_out(name):
    text = msgs.ros2_schema_text(name)
    defs = parse_schema(name, text)
    assert name in defs and "std_msgs/msg/Header" in defs and "builtin_interfaces/msg/Time" in defs
    Codec(name, text)


def test_a_message_missing_a_field_is_refused():
    with pytest.raises(ValueError, match="missing field"):
        msgs.schema("rplat_msgs/msg/Event").encode({"header": msgs.header(1), "type": "x"})


def test_arrays_of_numbers_keep_their_alignment():
    s = msgs.schema("rplat_msgs/msg/WriteTimes")
    m = {
        "header": msgs.header(5),
        "topics": ["a", "bb", "ccc"],
        "topic_index": [0, 1, 2],
        "log_time": [2**62, 7],
        "sequence": [1, 2, 3],
        "write_time": [-1, 2**40],
    }
    assert s.decode(s.encode(m)) == m


def test_compressed_image_round_trips_and_names_its_schema():
    c = msgs.schema(msgs.COMPRESSED_IMAGE)
    m = {
        "timestamp": 1_800_000_000_123_456_789,
        "frame_id": "cam_top_optical_frame",
        "data": b"\xff\xd8z\xff\xd9",
        "format": "jpeg",
    }
    assert c.decode(c.encode(m)) == m
    assert (c.schema_encoding, c.message_encoding) == ("protobuf", "protobuf")
    files = [dict(msgs._fields(v)) for n, v in msgs._fields(c.data) if n == 1]
    assert [f[1] for f in files] == [b"google/protobuf/timestamp.proto", b"foxglove/CompressedImage.proto"]
    assert files[1][2] == b"foxglove"
