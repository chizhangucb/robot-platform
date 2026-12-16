"""The only module that touches the ``mcap`` library. ``rplat.data`` reads and writes raw session files through it.

Vendor SDKs are imported under ``rplat.adapters`` only (tests/rules), so the file format library sits here and the
session writer, reader and recovery code above it stay free of it. Nothing here knows what a session is.
"""
from __future__ import annotations

import io
import os
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from mcap.exceptions import EndOfFile
from mcap.reader import make_reader
from mcap.records import Channel, Chunk, Message, Metadata, Schema
from mcap.stream_reader import StreamReader, breakup_chunk
from mcap.writer import CompressionType, Writer

from rplat import stop_signals

MAGIC = b"\x89MCAP0\r\n"
# The library closes a chunk when it passes this size. Ours is never reached: the session writer closes chunks
# itself (ADR 0007), so the library never closes one between a message and its WriteTimes record.
NEVER = 1 << 40


@dataclass(frozen=True)
class RawChannel:
    id: int
    topic: str
    schema_name: str
    schema_encoding: str
    schema_data: bytes
    message_encoding: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class RawMessage:
    channel: RawChannel
    log_time: int
    publish_time: int
    sequence: int
    data: bytes


@dataclass(frozen=True)
class RawChunk:
    """One chunk of an unsealed file (``RawFile.iter_chunks``): its messages on known channels and, when some had
    no channel record, why they were left out and the log time span they cover."""
    index: int
    messages: tuple[RawMessage, ...]
    problem: str | None
    gap: tuple[int, int] | None = None  # first and last log time of the messages left out


class _Limited(io.RawIOBase):
    """The first ``limit`` bytes of a file, so a reader sees a clean end where the last whole record ends."""

    def __init__(self, f, limit: int):
        self._f, self._left = f, limit

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        data = self._f.read(min(len(b), self._left))
        b[:len(data)] = data
        self._left -= len(data)
        return len(data)


class FileWriter:
    """Writes one new MCAP file. The file is created exclusively: an existing file is never opened for writing."""

    def __init__(self, path: Path, profile: str = ""):
        self.path = Path(path)
        self._f = open(self.path, "xb")
        try:  # a file this constructor created and could not start is removed: nothing half made is left behind
            self._w = Writer(self._f, chunk_size=NEVER, compression=CompressionType.ZSTD)
            self._w.start(profile=profile, library="rplat")
            self._schemas: dict[tuple[str, str, bytes], int] = {}
            self._f.flush()
        except BaseException:
            try:
                self._f.close()
            finally:
                self.path.unlink(missing_ok=True)  # even when the close itself fails
            raise
        self._footer = False
        #: the library's footer write failed part way: it is never written again, the file stays unsealed
        self.footer_failed = False
        self._finished = False

    def metadata(self, name: str, data: dict[str, str]) -> None:
        self._w.add_metadata(name, data)

    def channel(self, topic: str, schema_name: str, schema_encoding: str, schema_data: bytes,
                message_encoding: str, metadata: dict[str, str]) -> int:
        key = (schema_name, schema_encoding, schema_data)
        if key not in self._schemas:
            self._schemas[key] = self._w.register_schema(schema_name, schema_encoding, schema_data)
        return self._w.register_channel(topic, message_encoding, self._schemas[key], metadata)

    def add(self, channel_id: int, log_time: int, publish_time: int, sequence: int, data: bytes) -> None:
        self._w.add_message(channel_id, log_time, data, publish_time, sequence)

    def close_chunk(self) -> None:
        """End the chunk in progress and hand it to the OS. This is the only way a chunk ends."""
        self._w.flush()

    def sync(self) -> None:
        self._f.flush()
        os.fsync(self._f.fileno())

    def finish(self) -> None:
        """Write the footer and summary (the file is now sealed), fsync and close. Safe to call again: once it has
        finished it does nothing, and a stop signal (Ctrl-C) that comes while it runs latches at once but is raised
        only once it is done (``rplat.stop_signals``), so the library never writes half a footer that a second call
        would write after."""
        if self._finished:
            return
        with stop_signals.held():
            if not self._footer:  # written once: a retry after a failed fsync only syncs and closes
                if self.footer_failed:
                    raise RuntimeError(f"{self.path}: writing the footer failed earlier; the library's state is "
                                       "unknown, so it is never written again: leave the file unsealed")
                try:
                    self._w.finish()
                except BaseException:
                    self.footer_failed = True
                    raise
                self._footer = True
            self.sync()
            self._f.close()
            self._finished = True

    def leave_unsealed(self) -> None:
        """Close the file without a footer, with every byte already handed to the file flushed and synced first
        (best effort): what a crash would leave, for ``recover_unsealed``. Nothing more goes through the library."""
        try:
            self._f.flush()
            os.fsync(self._f.fileno())
        except OSError:
            pass  # the disk refused: what reached it is what recovery gets
        finally:
            try:
                self._f.close()
            except OSError:
                pass

    def abandon(self) -> None:
        """Close the file without a footer, as a crash would leave it. Used by tests only."""
        self._f.close()


def _channel(c: Channel, schemas: dict[int, Schema]) -> RawChannel:
    s = schemas.get(c.schema_id)
    return RawChannel(c.id, c.topic, s.name if s else "", s.encoding if s else "", s.data if s else b"",
                      c.message_encoding, dict(c.metadata))


class RawFile:
    """A read view of an MCAP file, sealed or not.

    A sealed file has a footer and summary, and ``iter_messages`` gives messages in ``log_time`` order. An unsealed
    file (a crash left it) is read by streaming its records: every chunk that reached the disk whole is read, in
    file order, and a torn tail chunk is ignored. ``torn`` says whether anything was left over.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.sealed = False
        self.torn = False
        self.metadata: list[tuple[str, dict[str, str]]] = []
        self.channels: dict[int, RawChannel] = {}
        self.message_counts: dict[int, int] = {}
        self._scan_header_and_summary()

    def _scan_header_and_summary(self) -> None:
        size = self.path.stat().st_size
        with open(self.path, "rb") as f:
            head = f.read(len(MAGIC))
            if head != MAGIC:
                raise ValueError(f"{self.path} is not an MCAP file")
            if size >= 2 * len(MAGIC):
                f.seek(-len(MAGIC), os.SEEK_END)
                tail = f.read(len(MAGIC))
            else:
                tail = b""
            if tail == MAGIC:
                try:
                    f.seek(0)
                    r = make_reader(f)
                    summary = r.get_summary()
                    if summary is not None and summary.statistics is not None:
                        self.sealed = True
                        self.channels = {i: _channel(c, summary.schemas) for i, c in summary.channels.items()}
                        self.message_counts = dict(summary.statistics.channel_message_counts)
                        f.seek(0)
                        self.metadata = [(m.name, dict(m.metadata)) for m in make_reader(f).iter_metadata()]
                except Exception:
                    self.sealed = False
        if not self.sealed:
            self._scan_stream()

    def _records(self, chunks: bool = False) -> Iterator[object]:
        """Every whole top level record of an unsealed file, read as a stream: one record in memory at a time
        (a chunk is the biggest). A torn or corrupt tail is not read and sets ``torn``. With ``chunks`` a chunk comes
        as itself, not as the records inside it."""
        with open(self.path, "rb") as f:
            end = len(MAGIC)
            size = os.fstat(f.fileno()).st_size
            f.seek(end)
            while end + 9 <= size:  # find where the last whole record ends, reading 9 bytes per record
                head = f.read(9)
                (n,) = struct.unpack_from("<Q", head, 1)
                if end + 9 + n > size:
                    break
                end += 9 + n
                f.seek(end)
            self.torn = end < size
            f.seek(0)
            try:
                yield from StreamReader(_Limited(f, end), skip_magic=False, emit_chunks=chunks).records
            except EndOfFile:
                pass  # the stream stops at a record boundary: there is no footer to stop it
            except Exception:
                self.torn = True  # a whole record that does not decode: nothing after it is trusted

    def _scan_stream(self) -> None:
        schemas: dict[int, Schema] = {}
        self.channels, self.message_counts, self.metadata = {}, {}, []
        for rec in self._records():
            if isinstance(rec, Schema):
                schemas[rec.id] = rec
            elif isinstance(rec, Channel):
                self.channels[rec.id] = _channel(rec, schemas)
            elif isinstance(rec, Message):
                self.message_counts[rec.channel_id] = self.message_counts.get(rec.channel_id, 0) + 1
            elif isinstance(rec, Metadata):
                self.metadata.append((rec.name, dict(rec.metadata)))

    def iter_messages(self, topics: list[str] | None = None) -> Iterator[RawMessage]:
        """Messages of ``topics`` (all when None): in ``log_time`` order when sealed, in file order when not."""
        if self.sealed:
            with open(self.path, "rb") as f:
                for _schema, ch, m in make_reader(f).iter_messages(topics=topics, log_time_order=True):
                    yield RawMessage(self.channels[ch.id], m.log_time, m.publish_time, m.sequence, m.data)
            return
        for rec in self._records():
            if isinstance(rec, Message):
                ch = self._channel_of(rec)
                if topics is None or ch.topic in topics:
                    yield RawMessage(ch, rec.log_time, rec.publish_time, rec.sequence, rec.data)

    def _channel_of(self, rec: Message) -> RawChannel:
        ch = self.channels.get(rec.channel_id)
        if ch is None:
            raise ValueError(f"{self.path} holds a message on channel {rec.channel_id}, which has no channel record")
        return ch

    def iter_chunks(self) -> Iterator[RawChunk]:
        """An unsealed file's messages chunk by chunk, in file order (for recovery). A message on a channel with no
        channel record anywhere in the file is left out, and the chunk's ``problem`` names how many, on which
        channels, over which log times (``gap``); every other message carries its own channel id and is kept. A
        message outside any chunk comes as a chunk of its own. A chunk that does not decode ends the read and sets
        ``torn``, as everywhere."""
        if self.sealed:
            raise ValueError(f"{self.path} is sealed: read it with iter_messages")
        n = 0
        for rec in self._records(chunks=True):
            if isinstance(rec, Chunk):
                try:
                    inner = breakup_chunk(rec)
                except Exception:  # noqa: BLE001 (a chunk that does not decode: nothing after it is trusted)
                    self.torn = True
                    return
            elif isinstance(rec, Message):
                inner = [rec]
            else:
                continue
            msgs = [m for m in inner if isinstance(m, Message)]
            if not msgs:
                continue
            kept = tuple(RawMessage(self.channels[m.channel_id], m.log_time, m.publish_time, m.sequence, m.data)
                         for m in msgs if m.channel_id in self.channels)
            lost = [m for m in msgs if m.channel_id not in self.channels]
            if lost:
                first, last = min(m.log_time for m in lost), max(m.log_time for m in lost)
                unknown = sorted({m.channel_id for m in lost})
                yield RawChunk(n, kept, f"chunk {n}: {len(lost)} message(s) on channel(s) {unknown} with no channel "
                                        f"record, log time {first} to {last}: skipped ({len(kept)} other(s) kept)",
                               (first, last))
            else:
                yield RawChunk(n, kept, None)
            n += 1
