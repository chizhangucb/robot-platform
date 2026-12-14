"""A small ROS 2 message codec: parse ``.msg`` text, then encode and decode CDR (little endian).

Raw session files carry ``ros2msg`` schemas with ``cdr`` messages (ADR 0007), the encoding Rerun and Foxglove read
for ``sensor_msgs/msg/JointState``. Writing the codec here keeps the file format independent of any ROS install, and
one parser serves the writer and the reader, so the schema text and the bytes cannot drift apart.

Supported: primitives, ``string``, nested messages, unbounded arrays (``T[]``) and fixed arrays (``T[N]``).
Constants are skipped. Messages are plain dicts. ``uint8[]`` and ``byte[]`` are ``bytes``.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass

CDR_LE_HEADER = b"\x00\x01\x00\x00"
SEPARATOR = "=" * 80

_PRIMS: dict[str, tuple[str, int]] = {
    "bool": ("?", 1), "byte": ("B", 1), "char": ("b", 1), "int8": ("b", 1), "uint8": ("B", 1),
    "int16": ("h", 2), "uint16": ("H", 2), "int32": ("i", 4), "uint32": ("I", 4),
    "int64": ("q", 8), "uint64": ("Q", 8), "float32": ("f", 4), "float64": ("d", 8),
}
_LINE = re.compile(r"^(?P<type>[A-Za-z_][\w/]*)(?P<arr>\[(?P<n>\d*)\])?\s+(?P<name>[A-Za-z_]\w*)\s*(?:=.*)?$")


@dataclass(frozen=True)
class Field:
    name: str
    type: str  # a primitive, "string", or a full message name such as "builtin_interfaces/msg/Time"
    array: bool = False
    fixed: int | None = None


def _full(name: str) -> str:
    """``pkg/Name`` and ``pkg/msg/Name`` are the same message: always ``pkg/msg/Name``."""
    parts = name.split("/")
    if len(parts) == 2:
        return f"{parts[0]}/msg/{parts[1]}"
    return name


def parse_fields(text: str) -> list[Field]:
    fields = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = _LINE.match(line)
        if m is None:
            raise ValueError(f"cannot read message definition line {raw!r}")
        if "=" in line.split("#")[0] and not m.group("arr") and m.group("name").isupper():
            continue  # a constant
        t = m.group("type")
        if t not in _PRIMS and t != "string":
            t = _full(t)
        n = m.group("n")
        fields.append(Field(m.group("name"), t, array=m.group("arr") is not None and not n,
                            fixed=int(n) if n else None))
    return fields


def parse_schema(name: str, data: str) -> dict[str, list[Field]]:
    """Every message in a ``ros2msg`` schema text, by full name. The first section is ``name``."""
    out: dict[str, list[Field]] = {}
    sections = re.split(rf"^{re.escape(SEPARATOR)}\nMSG: (\S+)\n", data, flags=re.M)
    out[_full(name)] = parse_fields(sections[0])
    for dep, body in zip(sections[1::2], sections[2::2]):
        out[_full(dep)] = parse_fields(body)
    return out


class Codec:
    """Encode and decode the messages of one ``ros2msg`` schema."""

    def __init__(self, name: str, data: str):
        self.name = _full(name)
        self.defs = parse_schema(name, data)
        for fields in self.defs.values():
            for f in fields:
                if f.type not in _PRIMS and f.type != "string" and f.type not in self.defs:
                    raise ValueError(f"{name}: no definition for {f.type}")

    # ---------------------------------------------------------------- encode
    def encode(self, msg: dict) -> bytes:
        buf = bytearray()
        self._enc(buf, self.name, msg)
        return CDR_LE_HEADER + bytes(buf)

    def _enc(self, buf: bytearray, type_: str, msg: dict) -> None:
        for f in self.defs[type_]:
            if f.name not in msg:
                raise ValueError(f"{type_}: missing field {f.name!r}")
            v = msg[f.name]
            if f.array or f.fixed is not None:
                self._enc_array(buf, f, v)
            else:
                self._enc_one(buf, f.type, v)

    @staticmethod
    def _align(buf: bytearray, n: int) -> None:
        pad = (-len(buf)) % n
        if pad:
            buf.extend(b"\x00" * pad)

    def _enc_one(self, buf: bytearray, t: str, v) -> None:
        if t in _PRIMS:
            code, size = _PRIMS[t]
            self._align(buf, size)
            buf.extend(struct.pack("<" + code, v))
        elif t == "string":
            raw = v.encode("utf-8") + b"\x00"
            self._align(buf, 4)
            buf.extend(struct.pack("<I", len(raw)))
            buf.extend(raw)
        else:
            self._enc(buf, t, v)

    def _enc_array(self, buf: bytearray, f: Field, v) -> None:
        n = len(v)
        if f.fixed is not None and n != f.fixed:
            raise ValueError(f"{f.name}: expected {f.fixed} values, got {n}")
        if f.fixed is None:
            self._align(buf, 4)
            buf.extend(struct.pack("<I", n))
        if f.type in _PRIMS:
            code, size = _PRIMS[f.type]
            if n:
                self._align(buf, size)
                if size == 1 and isinstance(v, (bytes, bytearray, memoryview)):
                    buf.extend(v)
                else:
                    buf.extend(struct.pack(f"<{n}{code}", *v))
        else:
            for x in v:
                self._enc_one(buf, f.type, x)

    # ---------------------------------------------------------------- decode
    def decode(self, data: bytes) -> dict:
        if data[:4] != CDR_LE_HEADER:
            raise ValueError("not little endian CDR (expected header 00 01 00 00)")
        view = memoryview(data)[4:]
        msg, _ = self._dec(view, 0, self.name)
        return msg

    def _dec(self, view, off: int, type_: str) -> tuple[dict, int]:
        out = {}
        for f in self.defs[type_]:
            if f.array or f.fixed is not None:
                out[f.name], off = self._dec_array(view, off, f)
            else:
                out[f.name], off = self._dec_one(view, off, f.type)
        return out, off

    def _dec_one(self, view, off: int, t: str):
        if t in _PRIMS:
            code, size = _PRIMS[t]
            off += (-off) % size
            return struct.unpack_from("<" + code, view, off)[0], off + size
        if t == "string":
            off += (-off) % 4
            (n,) = struct.unpack_from("<I", view, off)
            off += 4
            return bytes(view[off:off + n - 1]).decode("utf-8") if n else "", off + n
        return self._dec(view, off, t)

    def _dec_array(self, view, off: int, f: Field):
        if f.fixed is None:
            off += (-off) % 4
            (n,) = struct.unpack_from("<I", view, off)
            off += 4
        else:
            n = f.fixed
        if f.type in _PRIMS:
            code, size = _PRIMS[f.type]
            if not n:
                return (b"" if size == 1 and code == "B" else []), off
            off += (-off) % size
            if size == 1 and code == "B":
                return bytes(view[off:off + n]), off + n
            return list(struct.unpack_from(f"<{n}{code}", view, off)), off + n * size
        items = []
        for _ in range(n):
            x, off = self._dec_one(view, off, f.type)
            items.append(x)
        return items, off
