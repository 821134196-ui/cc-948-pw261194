"""History compaction: two reclamation policies.

Terminology
-----------
* **watermark** -- the oldest version any active read snapshot may need
  (``registry.oldest_read_ts()``; the current global version when no reader is
  open). A record with ``ts <= watermark`` is visible to every reader.
* **cold segment** -- a segment whose ``max_ts <= watermark``; it contains no
  record newer than the oldest reader, so it is safe to rewrite or delete.
* **hot segment** -- everything else; never touched by compaction.

Per-key survivor rule (shared by both policies)
-----------------------------------------------
For one key, given every stored version:

* keep **all** versions with ``ts > watermark`` -- each may be the visible
  version for some later snapshot;
* keep exactly the **newest** version with ``ts <= watermark`` -- the one the
  oldest reader sees; every older version is shadowed for every active reader;
* if that anchor is a tombstone and no newer version exists, the whole key can
  disappear: "no record" reads exactly like "deleted" for every current and
  future snapshot, and every pre-tombstone value has already aged out below
  the watermark.

Policy A -- ``defer`` (whole-segment recycling)
----------------------------------------------
Segments are never partially rewritten. A cold segment is reclaimed only when
*every* record it holds fails the survivor rule; then it is simply unlinked
(zero rewrite bytes, zero extra disk, zero cache churn). Partially live
segments are left byte-for-byte untouched, so their garbage accumulates.

Policy B -- ``reader`` (per-key pruning at the reader watermark)
----------------------------------------------------------------
All cold segments are merged and rewritten into compacted segments holding
only survivor records. Reclaimed space is maximal immediately, but the engine
pays rewrite write-amplification, temporary space (old and new coexist until
the manifest switches) and a cold block cache for the new files.
"""


class CompactionJob:
    """One output segment to write."""

    __slots__ = ("records", "record_count", "min_ts", "max_ts")

    def __init__(self, records):
        self.records = records
        self.record_count = len(records)
        self.min_ts = min((r.ts for r in records), default=None)
        self.max_ts = max((r.ts for r in records), default=None)


class CompactionPlan:
    def __init__(self, policy, watermark, inputs, kept_segments, outputs,
                 cold_segments, hot_segments, retained_pairs):
        self.policy = policy
        self.watermark = watermark
        self.inputs = inputs                  # SegmentInfo removed/replaced
        self.kept_segments = kept_segments    # SegmentInfo left untouched
        self.outputs = outputs                # list[CompactionJob]
        self.cold_segments = cold_segments
        self.hot_segments = hot_segments
        self.retained_pairs = retained_pairs  # set of (key, ts) that survive

    @property
    def is_noop(self):
        return not self.inputs and not self.outputs


class CompactionResult:
    def __init__(self, policy="(none)", watermark=None):
        self.policy = policy
        self.watermark = watermark
        self.input_segments = 0
        self.output_segments = 0
        self.kept_segments = 0
        self.records_in = 0
        self.records_out = 0
        self.bytes_in = 0
        self.bytes_out = 0
        self.rewrite_bytes = 0
        self.reclaimed_bytes = 0
        self.temp_extra_bytes = 0

    def to_dict(self):
        return {
            "policy": self.policy,
            "watermark": self.watermark,
            "input_segments": self.input_segments,
            "output_segments": self.output_segments,
            "kept_segments": self.kept_segments,
            "records_in": self.records_in,
            "records_out": self.records_out,
            "records_dropped": self.records_in - self.records_out,
            "bytes_in": self.bytes_in,
            "bytes_out": self.bytes_out,
            "rewrite_bytes": self.rewrite_bytes,
            "reclaimed_bytes": self.reclaimed_bytes,
            "temp_extra_bytes": self.temp_extra_bytes,
        }


def survivor_pairs(versions_by_key, watermark):
    """Apply the per-key survivor rule; return the set of (key, ts) retained."""
    retained = set()
    for key, records in versions_by_key.items():
        newer = [r for r in records if r.ts > watermark]
        anchor = None
        anchor_ts = -1
        for r in records:
            if r.ts <= watermark and r.ts > anchor_ts:
                anchor = r
                anchor_ts = r.ts
        if anchor is not None and anchor.tombstone and not newer:
            continue  # fully deleted key: absence is enough
        for r in newer:
            retained.add((key, r.ts))
        if anchor is not None:
            retained.add((key, anchor.ts))
    return retained


def plan(policy, segments, readers, watermark, dir_path):
    """Decide what compaction does, without touching any file."""
    cold = [s for s in segments if s.max_ts is not None
            and s.max_ts <= watermark]
    hot = [s for s in segments if s not in cold]

    # Global view: every version of every key across ALL segments, because a
    # newer version in a hot segment can make a cold segment's record dead.
    # All streams are materialized: SegmentReader.iter_records() is a
    # generator over cached blocks and cannot be consumed twice.
    versions_by_key = {}
    cold_records = []
    for info in segments:
        reader = readers[info.seg_id]
        for rec in list(reader.iter_records()):
            versions_by_key.setdefault(rec.key, []).append(rec)
            if info in cold:
                cold_records.append((info, rec))

    retained = survivor_pairs(versions_by_key, watermark)

    if policy == "defer":
        dead = []
        for info in cold:
            reader = readers[info.seg_id]
            if all((r.key, r.ts) not in retained
                   for r in list(reader.iter_records())):
                dead.append(info)
        return CompactionPlan(
            policy=policy, watermark=watermark, inputs=dead,
            kept_segments=[s for s in segments if s not in dead],
            outputs=[], cold_segments=cold, hot_segments=hot,
            retained_pairs=retained)

    if policy == "reader":
        surviving = [rec for _, rec in cold_records
                     if (rec.key, rec.ts) in retained]
        # cold_records arrive segment by segment; re-sort for the new segment.
        surviving.sort(key=lambda r: (r.key, -r.ts))
        jobs = [CompactionJob(surviving)] if surviving else []
        return CompactionPlan(
            policy=policy, watermark=watermark, inputs=cold,
            kept_segments=hot, outputs=jobs, cold_segments=cold,
            hot_segments=hot, retained_pairs=retained)

    raise ValueError(f"unknown compaction policy: {policy!r}")
