"""Quantitative comparison of the two history-reclamation policies.

The same write/read workload is replayed against three engines:

* ``defer``  -- whole-segment recycling only (Policy A)
* ``reader`` -- per-key pruning at the reader watermark (Policy B)
* ``baseline``-- no compaction at all, to show the upper bound of growth

For each we measure, after the write phase and again after the read phase:

* **disk cost**      -- live segment bytes, total file bytes, record count
* **cache cost**     -- cache capacity vs peak resident bytes, hit rate
* **read amplification**
    - point lookups: segment probes and block reads per lookup
    - scans: block reads per full iterator pass
* **write amplification from compaction** -- bytes rewritten / reclaimed,
  and the transient extra disk needed while old and new segments coexist

Run::

    python3 -I tests/benchmark_compaction.py
"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvcc_kv import DB  # noqa: E402

N_KEYS = 200
ROUNDS = 8          # overwrite rounds -> N_KEYS*ROUNDS versions
FLUSH_EVERY = 50    # records per memtable flush -> many small segments
CACHE_BYTES = 16 * 1024
READ_ITERATIONS = 200


def build_workload(db):
    """Repeated overwrites plus a sprinkling of deletes."""
    for r in range(ROUNDS):
        for i in range(N_KEYS):
            db.put(b"key-%04d" % i, b"round-%02d-payload-%04d" % (r, i))
            if db.memtable.count >= FLUSH_EVERY:
                db.flush()
        if r in (2, 5):
            for i in range(0, N_KEYS, 40):
                db.delete(b"key-%04d" % i)
    db.flush()


def read_workload(db, rounds=READ_ITERATIONS):
    """A mix of point lookups and full snapshot scans."""
    keys = [b"key-%04d" % (i * 7 % N_KEYS) for i in range(rounds)]
    for k in keys:
        db.get(k)
    for _ in range(max(1, rounds // 50)):
        # Drain the iterator so every block is actually touched.
        for _pair in db.iter_snapshot(db.current_version()):
            pass


def measure(policy, compact, root, pinned=False):
    path = os.path.join(root, ("pinned-" if pinned else "") + policy)
    os.makedirs(path, exist_ok=True)
    db = DB(path, policy=policy, cache_bytes=CACHE_BYTES,
            flush_threshold=FLUSH_EVERY)
    build_workload(db)

    # A long reader opened before the final overwrite round pins an old
    # watermark: this is the regime where the two policies diverge most.
    pin = None
    if pinned:
        pin = db.begin_read("long")
        for i in range(N_KEYS):
            db.put(b"key-%04d" % i, b"pinned-round-payload")
        db.flush()

    pre = db.metrics()
    pre_compaction = None
    if compact:
        pre_compaction = db.compact().to_dict()
    post_compact = db.metrics()

    db.reset_metrics()
    read_workload(db)
    after_reads = db.metrics()
    if pin is not None:
        # The pinned reader also takes a full scan to charge its own reads.
        for _pair in pin.iterator():
            pass
        pin.close()
    db.close()
    return {
        "policy": policy,
        "compacted": compact,
        "pinned": pinned,
        "before_compaction": pre,
        "compaction": pre_compaction,
        "after_compaction": post_compact,
        "after_reads": after_reads,
    }


def pct(n, d):
    return f"{(100.0 * n / d):.1f}%" if d else "n/a"


def print_report(results):
    base = results["baseline"]["after_compaction"]
    print("=" * 78)
    print("WRITE-PHASE STATE (after compaction, before reads)")
    print("=" * 78)
    header = f"{'metric':<34}{'baseline':>14}{'defer':>14}{'reader':>14}"
    print(header)
    rows = [
        ("segments", "segments"),
        ("records stored", "records_stored"),
        ("live segment bytes", "segment_bytes"),
        ("total disk bytes", "disk_bytes"),
    ]
    for label, key in rows:
        line = f"{label:<34}"
        for name in ("baseline", "defer", "reader"):
            line += f"{results[name]['after_compaction'][key]:>14}"
        print(line)

    print()
    print("Disk relative to no-compaction baseline:")
    for name in ("defer", "reader"):
        sb = results[name]["after_compaction"]["segment_bytes"]
        print(f"  {name:<8} segment bytes = {sb:>8}  "
              f"({pct(sb, base['segment_bytes'])} of baseline)")

    print()
    print("=" * 78)
    print("COMPACTION WRITE / TEMP-SPACE COST")
    print("=" * 78)
    for name in ("defer", "reader"):
        c = results[name]["compaction"]
        if c is None:
            continue
        print(f"{name}:")
        print(f"  input segments {c['input_segments']:>4}  "
              f"output segments {c['output_segments']:>4}  "
              f"kept {c['kept_segments']:>4}")
        print(f"  records in {c['records_in']:>6}  out {c['records_out']:>6}  "
              f"dropped {c['records_dropped']:>6}")
        print(f"  rewrite bytes (write amp) {c['rewrite_bytes']:>8}")
        print(f"  reclaimed bytes           {c['reclaimed_bytes']:>8}")
        print(f"  transient extra bytes     {c['temp_extra_bytes']:>8}  "
              f"(old+new coexist until manifest switch)")

    print()
    print("=" * 78)
    print("READ AMPLIFICATION (fresh cache, then repeated reads)")
    print("=" * 78)
    print(f"{'metric':<34}{'baseline':>14}{'defer':>14}{'reader':>14}")
    metric_rows = [
        ("point lookups", "point_lookups"),
        ("segment probes / lookup", None),
        ("block reads / lookup", None),
        ("full scans", "scans"),
        ("scan block reads / scan", None),
        ("cache hit rate", None),
        ("cache peak resident bytes", None),
    ]
    for label, key in metric_rows:
        line = f"{label:<34}"
        for name in ("baseline", "defer", "reader"):
            m = results[name]["after_reads"]
            if key:
                val = m[key]
            elif label.startswith("segment probes"):
                val = (m["point_segment_probes"] / m["point_lookups"]
                       if m["point_lookups"] else 0)
                val = f"{val:.2f}"
            elif label.startswith("block reads / lookup"):
                val = (m["point_block_reads"] / m["point_lookups"]
                       if m["point_lookups"] else 0)
                val = f"{val:.2f}"
            elif label.startswith("scan block reads"):
                val = (m["scan_block_reads"] / m["scans"]
                       if m["scans"] else 0)
                val = f"{val:.1f}"
            elif label == "cache hit rate":
                val = f"{m['cache']['hit_rate'] * 100:.1f}%"
            elif label == "cache peak resident bytes":
                val = m["cache"]["peak_resident_bytes"]
            line += f"{str(val):>14}"
        print(line)

    print()
    print("Cache capacity was %d bytes for all engines." % CACHE_BYTES)


def main():
    root = tempfile.mkdtemp(prefix="mvcc-bench-")
    try:
        results = {}
        # No reader: both policies can eventually reclaim aggressively.
        results["baseline"] = measure("reader", compact=False, root=root)
        results["defer"] = measure("defer", compact=True, root=root)
        results["reader"] = measure("reader", compact=True, root=root)
        print("#" * 78)
        print("# SCENARIO 1: no long reader (watermark = current version)")
        print("#" * 78)
        print_report(results)

        # Pinned history: a long read transaction holds an old watermark.
        pinned = {}
        pinned["baseline"] = measure(
            "reader", compact=False, root=root, pinned=True)
        pinned["defer"] = measure(
            "defer", compact=True, root=root, pinned=True)
        pinned["reader"] = measure(
            "reader", compact=True, root=root, pinned=True)
        print()
        print("#" * 78)
        print("# SCENARIO 2: long reader pins an old watermark")
        print("#" * 78)
        print_report(pinned)
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
