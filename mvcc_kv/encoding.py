"""Binary encoding helpers for the multi-version key-value engine.

On-disk record layout::

    REC_MAGIC(4) | key_len(4 BE) | key | commit_ts(8 BE)
                 | flags(1) | val_len(4 BE) | value

``flags & 1`` marks a tombstone (deletion record).
"""

import struct

REC_MAGIC = b"MVCR"
FOOTER_MAGIC = b"SEGFTR!\x00"  # exactly 8 bytes
FOOTER_SIZE = 24
FLAG_TOMBSTONE = 1

_HEADER = struct.Struct(">4sIQB I")  # magic, key_len, ts, flags, val_len
assert _HEADER.size == 4 + 4 + 8 + 1 + 4


class Record:
    """One versioned key-value entry."""

    __slots__ = ("key", "ts", "tombstone", "value")

    def __init__(self, key, ts, tombstone=False, value=b""):
        self.key = key
        self.ts = ts
        self.tombstone = tombstone
        self.value = value

    def __repr__(self):
        kind = "DEL" if self.tombstone else "PUT"
        return f"Record(key={self.key!r}, ts={self.ts}, {kind})"

    def __eq__(self, other):
        return (
            isinstance(other, Record)
            and self.key == other.key
            and self.ts == other.ts
            and self.tombstone == other.tombstone
            and self.value == other.value
        )


def encode_record(rec):
    return _HEADER.pack(
        REC_MAGIC,
        len(rec.key),
        rec.ts,
        FLAG_TOMBSTONE if rec.tombstone else 0,
        len(rec.value),
    ) + rec.key + rec.value


def decode_record(buf, pos=0):
    """Decode one record starting at ``pos``; return (Record, new_pos)."""
    magic, key_len, ts, flags, val_len = _HEADER.unpack_from(buf, pos)
    if magic != REC_MAGIC:
        raise CorruptDataError(f"bad record magic at offset {pos}")
    p = pos + _HEADER.size
    key = buf[p : p + key_len]
    p += key_len
    value = buf[p : p + val_len]
    p += val_len
    return Record(key, ts, bool(flags & FLAG_TOMBSTONE), value), p


class CorruptDataError(Exception):
    """Raised when on-disk bytes fail structural validation."""


def encode_index_entry(key, ts, offset):
    return struct.pack(">I", len(key)) + key + struct.pack(">QQ", ts, offset)


def decode_index(buf, pos, count):
    entries = []
    for _ in range(count):
        (key_len,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        key = buf[pos : pos + key_len]
        pos += key_len
        ts, offset = struct.unpack_from(">QQ", buf, pos)
        pos += 16
        entries.append((key, ts, offset))
    return entries


def encode_footer(index_offset, index_count):
    return struct.pack(">QQ", index_offset, index_count) + FOOTER_MAGIC


def decode_footer(buf):
    index_offset, index_count, magic = struct.unpack(">QQ8s", buf)
    if magic != FOOTER_MAGIC:
        raise CorruptDataError("bad segment footer magic")
    return index_offset, index_count
