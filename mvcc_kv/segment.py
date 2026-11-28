"""Immutable on-disk segment files.

A segment is a sequence of data blocks followed by a sparse key index and a
24-byte footer::

    record* | index_entry* | footer(index_offset, index_count, magic)

Blocks are implicit: the sparse index remembers the byte offset where each
sampled record starts. Records are sorted by (key ASC, ts DESC), so for any
key its versions are contiguous with the newest one first.
"""

import bisect
import os

from .encoding import (
    FOOTER_SIZE,
    decode_footer,
    decode_index,
    decode_record,
    encode_footer,
    encode_index_entry,
    encode_record,
)

DEFAULT_BLOCK_TARGET = 4096
DEFAULT_INDEX_INTERVAL = 4


class SegmentWriter:
    """Builds a segment file; publication is an atomic tmp-file + rename."""

    def __init__(self, path, block_target=DEFAULT_BLOCK_TARGET,
                 index_interval=DEFAULT_INDEX_INTERVAL, fsync=True):
        self.path = path
        self.tmp_path = path + ".tmp"
        self.block_target = block_target
        self.index_interval = index_interval
        self.fsync = fsync
        self._f = open(self.tmp_path, "wb")
        self._block_start = 0
        self._block_bytes = 0
        self._block_records = 0
        self.total_records = 0
        self._index = []  # (key, ts, block_start_offset)

    def add(self, rec):
        if self._block_records > 0 and self._block_bytes >= self.block_target:
            self._block_start = self._f.tell()
            self._block_bytes = 0
            self._block_records = 0
        if self._block_records % self.index_interval == 0:
            self._index.append((rec.key, rec.ts, self._block_start))
        self._f.write(encode_record(rec))
        self._block_bytes = self._f.tell() - self._block_start
        self._block_records += 1
        self.total_records += 1

    def close(self):
        self._f.flush()
        index_offset = self._f.tell()
        for key, ts, offset in self._index:
            self._f.write(encode_index_entry(key, ts, offset))
        self._f.write(encode_footer(index_offset, len(self._index)))
        if self.fsync:
            self._f.flush()
            os.fsync(self._f.fileno())
        self._f.close()
        os.replace(self.tmp_path, self.path)
        if self.fsync:
            _fsync_dir(os.path.dirname(self.path) or ".")
        return index_offset, len(self._index), self.total_records

    def abort(self):
        """Discard a never-published partial segment."""
        try:
            self._f.close()
        except OSError:
            pass
        if os.path.exists(self.tmp_path):
            os.remove(self.tmp_path)


class SegmentInfo:
    """Manifest entry describing one live segment."""

    __slots__ = ("seg_id", "path", "record_count", "min_ts", "max_ts", "size")

    def __init__(self, seg_id, path, record_count=0, min_ts=None,
                 max_ts=None, size=None):
        self.seg_id = seg_id
        self.path = path
        self.record_count = record_count
        self.min_ts = min_ts
        self.max_ts = max_ts
        self.size = size if size is not None else (
            os.path.getsize(path) if os.path.exists(path) else 0)

    def to_json(self):
        return {
            "seg_id": self.seg_id,
            "path": self.path,
            "record_count": self.record_count,
            "min_ts": self.min_ts,
            "max_ts": self.max_ts,
            "size": self.size,
        }

    @classmethod
    def from_json(cls, obj):
        return cls(obj["seg_id"], obj["path"], obj["record_count"],
                   obj["min_ts"], obj["max_ts"], obj["size"])


class SegmentReader:
    """Reads one segment, routing every block fetch through the block cache."""

    def __init__(self, info, cache=None):
        self.info = info
        self.seg_id = info.seg_id
        self.path = info.path
        self._cache = cache
        with open(self.path, "rb") as f:
            f.seek(-FOOTER_SIZE, os.SEEK_END)
            index_offset, index_count = decode_footer(f.read(FOOTER_SIZE))
            f.seek(index_offset)
            index_blob = f.read(
                os.path.getsize(self.path) - FOOTER_SIZE - index_offset)
        self._index_offset = index_offset
        self._index = decode_index(index_blob, 0, index_count)
        self._index_key_only = [k for k, _t, _off in self._index]

    # -- block cache plumbing ------------------------------------------------

    def _cache_key(self, block_start):
        # Key on the segment file path, never on seg_id alone: compaction
        # deletes a segment and a later segment can reuse a numeric id, which
        # would collide with stale cache entries under (seg_id, offset).
        return (self.path, block_start)

    def _read_block(self, block_start, block_end):
        key = self._cache_key(block_start)
        if self._cache is not None:
            cached = self._cache.get(key)
            if cached is not None:
                return cached
        with open(self.path, "rb") as f:
            f.seek(block_start)
            blob = f.read(block_end - block_start)
        if self._cache is not None:
            self._cache.put(key, blob)
        return blob

    def _block_range(self, idx):
        """Byte range [start, end) covered by the block of index row idx.

        Consecutive sparse entries may share one block start (when a block
        holds more than ``index_interval`` records); the block ends at the
        first *different* start that follows, or at the index otherwise.
        """
        start = self._index[idx][2]
        end = self._index_offset
        j = idx + 1
        while j < len(self._index):
            nxt = self._index[j][2]
            if nxt > start:
                end = nxt
                break
            j += 1
        return start, end

    # -- point lookups -------------------------------------------------------

    def get_versions(self, key):
        """All versions of ``key`` in this segment, newest first.

        A key's run may span several blocks. Locate the *first* index row whose
        key is >= the target (the start of its run), then walk distinct blocks
        forward until records move past the key.
        """
        if not self._index:
            return []
        # Sparse index: bisect may land one row past the block actually
        # holding the key, so start at the preceding row. Block scanning then
        # stops itself once records sort past the target key.
        pos = bisect.bisect_left(self._index_key_only, key)
        pos = max(0, pos - 1)
        out = []
        seen_ranges = set()
        idx = pos
        while idx < len(self._index):
            rng = self._block_range(idx)
            if rng not in seen_ranges:
                seen_ranges.add(rng)
                recs, last_key = self._scan_key_in_block(idx, key)
                out.extend(recs)
                if last_key is not None and last_key > key:
                    break  # sorted data: we have passed this key's run
            idx += 1
        return out

    def _scan_key_in_block(self, idx, key, stop_at_first=False):
        start, end = self._block_range(idx)
        blob = self._read_block(start, end)
        out = []
        p = 0
        last_key = None
        while p < len(blob):
            rec, p = decode_record(blob, p)
            last_key = rec.key
            if rec.key == key:
                out.append(rec)
                if stop_at_first:
                    break
            elif rec.key > key:
                break
        return out, last_key

    # -- full scans ----------------------------------------------------------

    def iter_records(self):
        """Yield every record in (key ASC, ts DESC) order.

        Several sparse-index entries can share one block start (a block may
        hold more than ``index_interval`` records), so iterate over distinct
        block ranges, not over index rows.
        """
        seen_ranges = []
        for idx in range(len(self._index)):
            rng = self._block_range(idx)
            if rng not in seen_ranges:
                seen_ranges.append(rng)
        for start, end in seen_ranges:
            blob = self._read_block(start, end)
            p = 0
            while p < len(blob):
                rec, p = decode_record(blob, p)
                yield rec


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
