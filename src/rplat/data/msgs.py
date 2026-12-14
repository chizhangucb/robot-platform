"""Message schemas of the raw session file (ADR 0007, research note 07).

Joints and actions use ROS 2 ``sensor_msgs/msg/JointState``, cameras use ``foxglove.CompressedImage`` (protobuf), and
the few things no standard schema covers are ``rplat_msgs`` ros2msg types. ``codec(name)`` gives the schema as MCAP
wants it (encodings plus schema bytes) and the functions that turn a message dict into bytes and back.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from rplat.data.cdr import SEPARATOR, Codec

TIME = "builtin_interfaces/msg/Time"
HEADER = "std_msgs/msg/Header"

_DEFS: dict[str, str] = {
    TIME: "int32 sec\nuint32 nanosec\n",
    HEADER: "builtin_interfaces/Time stamp\nstring frame_id\n",
    "sensor_msgs/msg/JointState": (
        "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort\n"
    ),
    "rplat_msgs/msg/ControlStep": (
        "std_msgs/Header header\nuint64 step\nstring control_source\nstring takeover_phase\n"
        "string policy_call_id\nint32 chunk_offset\nstring[] flags\nbuiltin_interfaces/Time applied_time\n"
    ),
    "rplat_msgs/msg/ActionChunk": (
        "std_msgs/Header header\nstring policy_call_id\nstring checkpoint_id\nstring[] names\nuint32 horizon\n"
        "float64 dt\nfloat64[] data\nbuiltin_interfaces/Time request_time\nbuiltin_interfaces/Time response_time\n"
        "string[] obs_topics\nint64[] obs_log_time\nuint32[] obs_sequence\n"
    ),
    "rplat_msgs/msg/PredictedStates": (
        "std_msgs/Header header\nstring policy_call_id\nstring[] names\nuint32 horizon\nfloat64 dt\nfloat64[] data\n"
    ),
    "rplat_msgs/msg/PredictedFrame": (
        "std_msgs/Header header\nstring policy_call_id\nuint32 offset\nfloat64 dt\nstring format\nuint8[] data\n"
    ),
    "rplat_msgs/msg/Event": "std_msgs/Header header\nstring type\nstring episode_id\nstring data_json\n",
    "rplat_msgs/msg/WriteTimes": (
        "std_msgs/Header header\nstring[] topics\nuint16[] topic_index\nint64[] log_time\nuint32[] sequence\n"
        "int64[] write_time\n"
    ),
}

JOINT_STATE = "sensor_msgs/msg/JointState"
COMPRESSED_IMAGE = "foxglove.CompressedImage"
ROS2_SCHEMAS = frozenset(_DEFS) - {TIME, HEADER}


def _deps(name: str, seen: dict[str, None]) -> None:
    from rplat.data.cdr import parse_fields

    for f in parse_fields(_DEFS[name]):
        if f.type in _DEFS and f.type not in seen:
            seen[f.type] = None
            _deps(f.type, seen)


def ros2_schema_text(name: str) -> str:
    """The ``ros2msg`` schema data: the message, then each dependency after an 80 ``=`` line and ``MSG: <name>``."""
    seen: dict[str, None] = {}
    _deps(name, seen)
    parts = [_DEFS[name]]
    for dep in seen:  # named as the fields name them (``std_msgs/Header``), as rosbag2 writes them
        parts.append(f"{SEPARATOR}\nMSG: {dep.replace('/msg/', '/')}\n{_DEFS[dep]}")
    return "".join(parts)


# ---------------------------------------------------------------- minimal protobuf for foxglove.CompressedImage


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field(num: int, wire: int, payload: bytes) -> bytes:
    return _varint(num << 3 | wire) + payload


def _ld(num: int, data: bytes) -> bytes:
    return _field(num, 2, _varint(len(data)) + data)


def _read_varint(buf: bytes, i: int) -> tuple[int, int]:
    n = shift = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if not b & 0x80:
            return n, i
        shift += 7


def _fields(buf: bytes):
    i = 0
    while i < len(buf):
        key, i = _read_varint(buf, i)
        num, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _read_varint(buf, i)
        elif wire == 2:
            n, i = _read_varint(buf, i)
            v, i = buf[i:i + n], i + n
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield num, v


def encode_compressed_image(msg: dict) -> bytes:
    """``timestamp`` is int ns since the epoch, ``frame_id`` str, ``data`` bytes, ``format`` str (``jpeg``)."""
    sec, nanos = divmod(int(msg["timestamp"]), 1_000_000_000)
    ts = (_field(1, 0, _varint(sec)) if sec else b"") + (_field(2, 0, _varint(nanos)) if nanos else b"")
    return (_ld(1, ts) + (_ld(2, msg["frame_id"].encode()) if msg["frame_id"] else b"")
            + (_ld(3, bytes(msg["data"])) if msg["data"] else b"")
            + (_ld(4, msg["format"].encode()) if msg["format"] else b""))


def decode_compressed_image(buf: bytes) -> dict:
    out: dict[str, Any] = {"timestamp": 0, "frame_id": "", "data": b"", "format": ""}
    for num, v in _fields(buf):
        if num == 1:
            sec = nanos = 0
            for n2, v2 in _fields(v):
                sec, nanos = (v2, nanos) if n2 == 1 else (sec, v2)
            out["timestamp"] = sec * 1_000_000_000 + nanos
        elif num == 2:
            out["frame_id"] = v.decode()
        elif num == 3:
            out["data"] = bytes(v)
        elif num == 4:
            out["format"] = v.decode()
    return out


def _field_desc(name: str, number: int, type_: int, json_name: str, type_name: str = "") -> bytes:
    body = _ld(1, name.encode()) + _field(3, 0, _varint(number)) + _field(4, 0, _varint(1))  # label optional
    body += _field(5, 0, _varint(type_))
    if type_name:
        body += _ld(6, type_name.encode())
    return _ld(2, body + _ld(10, json_name.encode()))


def compressed_image_descriptor_set() -> bytes:
    """A binary ``FileDescriptorSet`` with imports, as ``protoc --include_imports --descriptor_set_out`` writes it,
    for ``foxglove/CompressedImage.proto`` (fields: timestamp 1, frame_id 2, data 3, format 4)."""
    int64, int32, string, message, bytes_ = 3, 5, 9, 11, 12
    timestamp = (_ld(1, b"google/protobuf/timestamp.proto") + _ld(2, b"google.protobuf")
                 + _ld(4, _ld(1, b"Timestamp") + _field_desc("seconds", 1, int64, "seconds")
                       + _field_desc("nanos", 2, int32, "nanos")) + _ld(12, b"proto3"))
    image = (_ld(1, b"foxglove/CompressedImage.proto") + _ld(2, b"foxglove")
             + _ld(3, b"google/protobuf/timestamp.proto")
             + _ld(4, _ld(1, b"CompressedImage")
                   + _field_desc("timestamp", 1, message, "timestamp", ".google.protobuf.Timestamp")
                   + _field_desc("frame_id", 2, string, "frameId") + _field_desc("data", 3, bytes_, "data")
                   + _field_desc("format", 4, string, "format"))
             + _ld(12, b"proto3"))
    return _ld(1, timestamp) + _ld(1, image)


# ---------------------------------------------------------------- the registry


@dataclass(frozen=True)
class Schema:
    """One MCAP schema plus the functions for its messages. ``encode`` takes a dict, ``decode`` gives one."""

    name: str
    schema_encoding: str
    message_encoding: str
    data: bytes
    encode: Callable[[dict], bytes]
    decode: Callable[[bytes], dict]


_CACHE: dict[str, Schema] = {}


def schema(name: str) -> Schema:
    if name not in _CACHE:
        if name in ROS2_SCHEMAS:
            text = ros2_schema_text(name)
            c = Codec(name, text)
            _CACHE[name] = Schema(name, "ros2msg", "cdr", text.encode(), c.encode, c.decode)
        elif name == COMPRESSED_IMAGE:
            _CACHE[name] = Schema(name, "protobuf", "protobuf", compressed_image_descriptor_set(),
                                  encode_compressed_image, decode_compressed_image)
        else:
            raise KeyError(f"no raw session schema named {name!r}")
    return _CACHE[name]


def decoder_for(name: str, schema_encoding: str, data: bytes) -> Callable[[bytes], dict] | None:
    """The decoder for a schema read from a file, or None for a schema this version does not know."""
    if name in ROS2_SCHEMAS or name == COMPRESSED_IMAGE:
        return schema(name).decode
    return None


def stamp(ns: int) -> dict:
    """A ``builtin_interfaces/Time`` from ns since the epoch."""
    sec, nanosec = divmod(int(ns), 1_000_000_000)
    return {"sec": sec, "nanosec": nanosec}


def stamp_ns(t: dict) -> int:
    return t["sec"] * 1_000_000_000 + t["nanosec"]


def header(ns: int, frame_id: str = "") -> dict:
    return {"stamp": stamp(ns), "frame_id": frame_id}
