"""Multi-version key-value engine with crash-safe history compaction.

Storage model
-------------
* ``wal.log``        -- append-only record log of the active memtable
* ``seg-NNNNN.dat``  -- immutable sorted segment files (see :mod:`segment`)
* ``manifest.json``  -- atomic JSON file: live segments + metadata
* ``snapshots.jsonl``-- persistent read-snapshot registry

Every record carries a commit timestamp; a read transaction sees exactly the
records committed at or before its snapshot version, nothing newer -- even if
its iterator is reopened halfway through the transaction, and even across a
crash-and-recover cycle.
"""

import json
import os

from .cache import LRUBlockCache, NullCache
from .encoding import Record
from .snapshot import SnapshotRegistry
from .wal import WAL, replay_wal
from . import compaction
from .segment import (
    SegmentInfo,
    SegmentReader,
    SegmentWriter,
    _fsync_dir,
)

MANIFEST_NAME = "manifest.json"
MANIFEST_TMP = "manifest.json.tmp"
WAL_NAME = "wal.log"


class CrashError(Exception):
    """Raised by injected fault points to simulate sudden power loss."""


class CrashHooks:
    """Callbacks fired at the three interesting moments of a compaction."""

    def __init__(self, after_written=False, after_manifest=False,
                 after_some_records=False):
        self.after_written = after_written
        self.after_manifest = after_manifest
        self.after_some_records = after_some_records

    def maybe_crash(self, point, db):
        flag = getattr(self, point, False)
        if flag:
            raise CrashError(f"injected power loss at {point}")


class Manifest:
    def __init__(self, dir_path):
        self.path = os.path.join(dir_path, MANIFEST_NAME)
        self.tmp_path = os.path.join(dir_path, MANIFEST_TMP)
        self.segments = []          # list[SegmentInfo], oldest first
        self.next_segment_id = 1
        self.global_version = 0
        self.wal_durable_ts = 0     # max ts guaranteed persisted outside WAL
        self.open_epoch = 0         # bumped on every engine open

    @classmethod
    def load(cls, dir_path, fsync=True):
        m = cls(dir_path)
        m.fsync = fsync
        if os.path.exists(m.path):
            with open(m.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            m.segments = [SegmentInfo.from_json(o) for o in raw["segments"]]
            m.next_segment_id = raw["next_segment_id"]
            m.global_version = raw["global_version"]
            m.wal_durable_ts = raw.get("wal_durable_ts", 0)
            m.open_epoch = raw.get("open_epoch", 0)
        else:
            m.fsync = fsync
        return m

    def save(self, fsync=True):
        raw = {
            "segments": [s.to_json() for s in self.segments],
            "next_segment_id": self.next_segment_id,
            "global_version": self.global_version,
            "wal_durable_ts": self.wal_durable_ts,
            "open_epoch": self.open_epoch,
        }
        with open(self.tmp_path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
            f.flush()
            if fsync:
                os.fsync(f.fileno())
        os.replace(self.tmp_path, self.path)
        if fsync:
            _fsync_dir(os.path.dirname(self.path) or ".")


class Memtable:
    """Sorted in-memory store: key -> {ts: Record}, newest version first."""

    def __init__(self):
        self.by_key = {}   # key -> dict[ts] = Record
        self.count = 0
        self.bytes = 0

    def add(self, rec):
        bucket = self.by_key.setdefault(rec.key, {})
        if rec.ts not in bucket:
            self.count += 1
            self.bytes += len(rec.key) + len(rec.value) + 16
        bucket[rec.ts] = rec

    def get_versions(self, key):
        bucket = self.by_key.get(key)
        if not bucket:
            return []
        return [bucket[t] for t in sorted(bucket, reverse=True)]

    def iter_records(self):
        """All records sorted (key ASC, ts DESC)."""
        for key in sorted(self.by_key):
            for ts in sorted(self.by_key[key], reverse=True):
                yield self.by_key[key][ts]

    def keys(self):
        return sorted(self.by_key)


class DB:
    """The multi-version key-value engine."""

    POLICY_DEFER = "defer"        # Policy A: whole-segment recycling only
    POLICY_READER = "reader"      # Policy B: per-key pruning at reader watermark

    def __init__(self, dir_path, policy=POLICY_READER, cache_bytes=1 << 20,
                 flush_threshold=128, block_target=4096, fsync=True):
        self.dir_path = dir_path
        os.makedirs(dir_path, exist_ok=True)
        self.policy = policy
        self.flush_threshold = flush_threshold
        self.block_target = block_target
        self.fsync = fsync
        self.cache = (LRUBlockCache(cache_bytes) if cache_bytes > 0
                      else NullCache())
        self.manifest = Manifest.load(dir_path, fsync=fsync)
        # Every process-level open gets a new epoch; snapshots recorded under
        # earlier epochs belonged to readers that died with the process.
        self.manifest.open_epoch += 1
        # Segment ids must never be reused within a database's lifetime:
        # block-cache keys are (seg_id, offset), and a recycled id would
        # serve stale blocks from a deleted segment after reopen.
        existing_ids = [s.seg_id for s in self.manifest.segments]
        self.manifest.next_segment_id = max(
            self.manifest.next_segment_id,
            (max(existing_ids) + 1) if existing_ids else 1)
        self.manifest.save(fsync=fsync)
        self.registry = SnapshotRegistry(
            dir_path, fsync=fsync, epoch=self.manifest.open_epoch)
        self._readers = {}          # seg_id -> SegmentReader
        self._open_segments()
        self.memtable = Memtable()
        self._recover_wal()
        self.wal = WAL(os.path.join(dir_path, WAL_NAME), fsync=fsync)
        self.crash_hooks = None
        # Read-amplification instrumentation.
        self.point_lookup_count = 0
        self.point_segment_probes = 0
        self.point_block_reads = 0     # block fetches (cache miss counts too)
        self.scan_count = 0
        self.scan_block_reads = 0

    # ------------------------------------------------------------------ open

    @classmethod
    def open(cls, dir_path, **kwargs):
        """Open (and run crash recovery on) a database directory."""
        db = cls(dir_path, **kwargs)
        db._cleanup_orphans()
        return db

    def _open_segments(self):
        for info in self.manifest.segments:
            self._readers[info.seg_id] = SegmentReader(info, self.cache)

    def _recover_wal(self):
        for rec in replay_wal(os.path.join(self.dir_path, WAL_NAME)):
            if rec.ts > self.manifest.global_version:
                self.manifest.global_version = rec.ts
            self.memtable.add(rec)

    def _cleanup_orphans(self):
        """Remove *.tmp / unregistered segment files left by a hard crash."""
        live = {os.path.basename(s.path) for s in self.manifest.segments}
        for name in os.listdir(self.dir_path):
            if name.endswith(".tmp"):
                os.remove(os.path.join(self.dir_path, name))
            elif name.startswith("seg-") and name.endswith(".dat") \
                    and name not in live:
                os.remove(os.path.join(self.dir_path, name))

    # ----------------------------------------------------------------- write

    def current_version(self):
        return self.manifest.global_version

    def _next_ts(self):
        self.manifest.global_version += 1
        return self.manifest.global_version

    def put(self, key, value):
        rec = Record(key, self._next_ts(), tombstone=False, value=value)
        self._commit(rec)
        return rec.ts

    def delete(self, key):
        rec = Record(key, self._next_ts(), tombstone=True)
        self._commit(rec)
        return rec.ts

    def _commit(self, rec):
        self.wal.append(rec)
        self.memtable.add(rec)
        if self.memtable.count >= self.flush_threshold:
            self.flush()

    def flush(self):
        """Persist the memtable to a new segment and truncate the WAL."""
        if self.memtable.count == 0:
            return None
        seg_id = self.manifest.next_segment_id
        self.manifest.next_segment_id += 1
        path = os.path.join(self.dir_path, f"seg-{seg_id:05d}.dat")
        writer = SegmentWriter(path, block_target=self.block_target,
                               fsync=self.fsync)
        min_ts = max_ts = None
        count = 0
        for rec in self.memtable.iter_records():
            writer.add(rec)
            count += 1
            min_ts = rec.ts if min_ts is None else min(min_ts, rec.ts)
            max_ts = rec.ts if max_ts is None else max(max_ts, rec.ts)
        index_offset, index_count, total = writer.close()
        info = SegmentInfo(seg_id, path, record_count=total,
                           min_ts=min_ts, max_ts=max_ts)
        self.manifest.segments.append(info)
        self.manifest.wal_durable_ts = max_ts
        self.manifest.save(fsync=self.fsync)
        self._readers[seg_id] = SegmentReader(info, self.cache)
        # Swap in an empty WAL: old content is now durably in the segment.
        self.wal.close()
        wal_path = os.path.join(self.dir_path, WAL_NAME)
        if os.path.exists(wal_path):
            os.remove(wal_path)
        if self.fsync:
            _fsync_dir(self.dir_path)
        self.wal = WAL(wal_path, fsync=self.fsync)
        self.memtable = Memtable()
        return info

    # ------------------------------------------------------------- read path

    def begin_read(self, name="", read_ts=None):
        """Start a read transaction pinned to a version.

        Defaults to the current global version. Pass ``read_ts`` to reopen a
        historical read view (e.g. a long reader resuming after crash
        recovery); the registry persists the pin so compaction preserves every
        record that version can see.
        """
        if read_ts is None:
            read_ts = self.current_version()
        if read_ts > self.current_version():
            raise ValueError(
                f"read_ts {read_ts} is ahead of global version "
                f"{self.current_version()}")
        snap = self.registry.open_snapshot(read_ts, name)
        return ReadTxn(self, snap)

    def _visible(self, rec, read_ts):
        # Defensive invariant: a reader must never observe a newer version.
        if rec.ts > read_ts:
            raise RuntimeError(
                "internal error: record ts %d above snapshot ts %d"
                % (rec.ts, read_ts))
        return True

    def get(self, key, read_ts=None):
        """Point lookup at an explicit version (defaults to latest)."""
        if read_ts is None:
            read_ts = self.current_version()
        self.point_lookup_count += 1
        best = None  # newest visible record anywhere in the store
        # Memtable first: it holds the newest commits.
        for rec in self.memtable.get_versions(key):
            if rec.ts <= read_ts and (best is None or rec.ts > best.ts):
                best = rec
        # Segments are independent immutable stores: compaction rewrites old
        # records into segments with *higher* ids, so never assume ordering --
        # inspect every segment and keep the newest visible version.
        for info in self.manifest.segments:
            self.point_segment_probes += 1
            reader = self._readers[info.seg_id]
            before_miss = self.cache.miss_count
            versions = reader.get_versions(key)
            self.point_block_reads += self.cache.miss_count - before_miss
            for rec in versions:
                if rec.ts <= read_ts and (best is None or rec.ts > best.ts):
                    best = rec
        if best is None:
            return None
        self._visible(best, read_ts)
        return None if best.tombstone else best.value

    def iter_snapshot(self, read_ts):
        """Yield (key, value) pairs visible at ``read_ts`` in key order.

        Tombstones and shadowed versions are filtered out; every yielded value
        was committed at or before ``read_ts``.
        """
        self.scan_count += 1
        sources = [self.memtable.iter_records()]
        for info in self.manifest.segments:
            before_miss = self.cache.miss_count
            reader = self._readers[info.seg_id]
            # Materialize this segment's stream so block misses are charged.
            sources.append(list(reader.iter_records()))
            self.scan_block_reads += self.cache.miss_count - before_miss
        merged = _merge_record_streams(sources)
        current_key = None
        decided = False
        for rec in merged:
            if rec.key != current_key:
                current_key = rec.key
                decided = False
            if decided:
                continue  # already emitted/resolved this key
            if rec.ts > read_ts:
                continue  # too new; an older version of this key may qualify
            decided = True
            self._visible(rec, read_ts)
            if not rec.tombstone:
                yield rec.key, rec.value
            # tombstone: key resolves to absent, nothing to yield

    def all_versions(self, key):
        """Diagnostic helper: every stored version of a key, newest first."""
        out = list(self.memtable.get_versions(key))
        for info in reversed(self.manifest.segments):
            out.extend(self._readers[info.seg_id].get_versions(key))
        out.sort(key=lambda r: r.ts, reverse=True)
        return out

    # ------------------------------------------------------------- compaction

    def compaction_watermark(self):
        """Oldest version any active reader (persisted) may still need."""
        oldest = self.registry.oldest_read_ts()
        if oldest is None:
            return self.current_version()
        return min(oldest, self.current_version())

    def compact(self, hooks=None):
        """Run history compaction under the configured policy."""
        self.flush()  # make the decision operate on immutable segments only
        if not self.manifest.segments:
            return compaction.CompactionResult(self.policy)
        watermark = self.compaction_watermark()
        plan_ = compaction.plan(
            self.policy, self.manifest.segments, self._readers,
            watermark, self.dir_path)
        if plan_.is_noop:
            return compaction.CompactionResult(self.policy, watermark)
        return self._execute_plan(plan_, hooks)

    def _execute_plan(self, plan_, hooks):
        if hooks is None:
            hooks = self.crash_hooks or CrashHooks()
        result = compaction.CompactionResult(plan_.policy, plan_.watermark)
        result.input_segments = len(plan_.inputs)
        result.bytes_in = sum(s.size for s in plan_.inputs)
        result.records_in = sum(s.record_count for s in plan_.inputs)

        new_infos = []
        for job in plan_.outputs:
            seg_id = self.manifest.next_segment_id
            self.manifest.next_segment_id += 1
            path = os.path.join(self.dir_path, f"seg-{seg_id:05d}.dat")
            writer = SegmentWriter(path, block_target=self.block_target,
                                   fsync=self.fsync)
            half = max(1, job.record_count // 2)
            emitted = 0
            for rec in job.records:
                writer.add(rec)
                emitted += 1
                if hooks.after_some_records and emitted == half:
                    writer.abort()  # leave nothing but a removed .tmp behind
                    hooks.maybe_crash("after_some_records", self)
            writer.close()
            hooks.maybe_crash("after_written", self)  # new file, old manifest
            info = SegmentInfo(seg_id, path, record_count=job.record_count,
                               min_ts=job.min_ts, max_ts=job.max_ts)
            new_infos.append(info)

        result.output_segments = len(new_infos)
        result.bytes_out = sum(s.size for s in new_infos)
        result.records_out = sum(s.record_count for s in new_infos)
        result.rewrite_bytes = result.bytes_out
        # While new segments exist alongside the not-yet-deleted old ones.
        result.temp_extra_bytes = result.bytes_out

        # Publish atomically through the manifest, then delete old segments.
        self.manifest.segments = new_infos + plan_.kept_segments
        self.manifest.segments.sort(key=lambda s: s.seg_id)
        self.manifest.save(fsync=self.fsync)
        hooks.maybe_crash("after_manifest", self)

        live_paths = {s.path for s in self.manifest.segments}
        for info in plan_.inputs:
            if info.path in live_paths:
                continue
            self._readers.pop(info.seg_id, None)
            self.cache.invalidate_segment(info.path)
            if os.path.exists(info.path):
                os.remove(info.path)
        if self.fsync:
            _fsync_dir(self.dir_path)
        self._readers = {}
        self._open_segments()
        result.kept_segments = len(plan_.kept_segments)
        # Reclaim is input size minus any bytes rewritten into outputs
        # (defer policy has no outputs, so it reclaims 100% of dead inputs).
        result.reclaimed_bytes = result.bytes_in - result.bytes_out
        return result

    # ------------------------------------------------------------------ close

    def close(self):
        try:
            self.flush()
        finally:
            self.wal.close()

    def hard_close(self):
        """Close OS handles without flushing -- simulates a dead process."""
        try:
            self.wal.close()
        except OSError:
            pass

    # ----------------------------------------------------------------- metrics

    def disk_bytes(self):
        total = 0
        for name in os.listdir(self.dir_path):
            total += os.path.getsize(os.path.join(self.dir_path, name))
        return total

    def segment_bytes(self):
        return sum(s.size for s in self.manifest.segments)

    def record_count(self):
        return sum(s.record_count for s in self.manifest.segments) \
            + self.memtable.count

    def reset_metrics(self):
        self.point_lookup_count = 0
        self.point_segment_probes = 0
        self.point_block_reads = 0
        self.scan_count = 0
        self.scan_block_reads = 0
        self.cache.reset_stats()

    def metrics(self):
        return {
            "disk_bytes": self.disk_bytes(),
            "segment_bytes": self.segment_bytes(),
            "segments": len(self.manifest.segments),
            "records_stored": self.record_count(),
            "point_lookups": self.point_lookup_count,
            "point_segment_probes": self.point_segment_probes,
            "point_block_reads": self.point_block_reads,
            "scans": self.scan_count,
            "scan_block_reads": self.scan_block_reads,
            "cache": self.cache.summary(),
        }


def _merge_record_streams(sources):
    """k-way merge of per-source (key ASC, ts DESC) streams.

    Output is globally ordered (key ASC, ts DESC), so for each key the newest
    version of every source is emitted before any older one. The heap orders
    on ``(key, -ts)``; a unique tie-breaker keeps unrelated records distinct.
    """
    import heapq

    heap = []
    counter = 0
    for src in sources:
        it = iter(src)
        try:
            rec = next(it)
        except StopIteration:
            continue
        heapq.heappush(heap, (rec.key, -rec.ts, counter, rec, it))
        counter += 1
    while heap:
        key, _neg_ts, _, rec, it = heapq.heappop(heap)
        yield rec
        try:
            nxt = next(it)
        except StopIteration:
            continue
        heapq.heappush(heap, (nxt.key, -nxt.ts, counter, nxt, it))
        counter += 1


class ReadTxn:
    """A pinned read view; iterators may be reopened any number of times."""

    def __init__(self, db, snapshot):
        self._db = db
        self.snapshot = snapshot
        self.closed = False

    @property
    def read_ts(self):
        return self.snapshot.read_ts

    def get(self, key):
        self._check()
        return self._db.get(key, self.snapshot.read_ts)

    def iterator(self):
        """Fresh iterator over the SAME snapshot version, reopen-safe."""
        self._check()
        return self._db.iter_snapshot(self.snapshot.read_ts)

    def items(self):
        return list(self.iterator())

    def close(self):
        if not self.closed:
            self.closed = True
            self._db.registry.close_snapshot(self.snapshot.snap_id)

    def _check(self):
        if self.closed:
            raise RuntimeError("read transaction already closed")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
