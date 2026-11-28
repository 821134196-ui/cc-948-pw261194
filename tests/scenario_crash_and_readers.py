"""End-to-end scenario from the task statement.

Exercises, in one script:

1. two long read transactions at different versions; reader A is closed
   normally (its long read *ends*) while reader B stays open and still reads;
2. a history compaction that loses power at each of the three crash points,
   with reader B conceptually still in flight;
3. deleted keys mixed into the workload;
4. after crash recovery, a hard assertion that **no read can observe a record
   newer than its own snapshot version**, and that B's pinned view is
   reconstructable at its exact timestamp.

Run::

    python3 -I tests/scenario_crash_and_readers.py
"""

import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvcc_kv import DB, CrashError, CrashHooks  # noqa: E402

CRASH_POINTS = ["after_some_records", "after_written", "after_manifest"]


def assert_view_contains_no_newer_data(db, read_ts, expected):
    """Core safety invariant for any (possibly historical) read view."""
    seen = dict(db.iter_snapshot(read_ts))
    assert seen == expected, (
        f"view mismatch at ts={read_ts}\n got={seen}\n exp={expected}")
    for key, want in expected.items():
        got = db.get(key, read_ts=read_ts)
        assert got == want, (
            f"get({key!r}) at ts={read_ts} -> {got!r}, want {want!r}")
    # And nothing leaks for keys that should be absent.
    for key in db.iter_snapshot(read_ts):
        assert key[0] in expected


def run_one_crash(point, root):
    path = os.path.join(root, point)
    os.makedirs(path, exist_ok=True)
    db = DB(path, policy="reader", flush_threshold=6)

    # Phase 1: build history with overwrites and deletes.
    for r in range(4):
        for i in range(10):
            db.put(b"k%02d" % i, b"round%d-%d" % (r, i))
        db.delete(b"k09")          # deleted key, recreated later
        db.flush()
    db.put(b"k09", b"resurrected")
    db.flush()

    # Two long readers at different versions.
    reader_a = db.begin_read("A")
    view_a = dict(reader_a.items())
    ts_a = reader_a.read_ts

    for i in range(10):
        db.put(b"k%02d" % i, b"after-A")
    db.delete(b"k08")
    db.flush()

    reader_b = db.begin_read("B")
    view_b = dict(reader_b.items())
    ts_b = reader_b.read_ts

    for i in range(5):
        db.put(b"k%02d" % i, b"after-B")
    db.flush()

    # Reader A's long read ENDS here; reader B stays open and keeps reading.
    assert dict(reader_a.items()) == view_a
    reader_a.close()
    assert dict(reader_b.iterator()) == view_b  # B unaffected by A closing

    # Power loss during compaction, while B is still an active reader.
    hooks = CrashHooks(**{point: True})
    try:
        db.compact(hooks=hooks)
        raise AssertionError("crash hook did not fire")
    except CrashError:
        pass
    db.hard_close()

    # Process restarts and runs recovery. B's transaction object died with
    # the old process, but it was still ACTIVE at crash time, so every record
    # its snapshot needs is guaranteed retained on disk.
    rec = DB.open(path, policy="reader")

    # Invariant 1: the reader that stayed open (B) reads exactly its own
    # version after recovery -- nothing newer, nothing missing. A had already
    # ended before the crash, so its history is not required to survive;
    # B is the view the engine was contractually bound to protect.
    assert_view_contains_no_newer_data(rec, ts_b, view_b)

    # Invariant 2: deleted-key semantics survive recovery for B.
    assert rec.get(b"k08", read_ts=ts_b) is None      # deleted before B
    assert rec.get(b"k09", read_ts=ts_b) == b"after-A"

    # Invariant 3: reopen B's *exact* historical version as a persisted,
    # pinned reader. Compaction must then preserve everything B can see and
    # still never surface a record newer than B's snapshot.
    pin = rec.begin_read("re-pinned-B", read_ts=ts_b)
    assert pin.read_ts == ts_b
    rec.compact()
    assert_view_contains_no_newer_data(rec, ts_b, view_b)
    assert_view_contains_no_newer_data(rec, pin.read_ts, dict(pin.items()))
    pin.close()

    # With B's pin released, A's even older view is no longer protected; once
    # nothing references history, compaction may reclaim it. B's view data was
    # already validated above while its pin was active.

    # Invariant 4: the head view only exposes the newest committed data.
    newest = dict(rec.iter_snapshot(rec.current_version()))
    assert newest[b"k00"] == b"after-B"
    assert b"k08" not in newest
    rec.close()
    return {"point": point, "ts_a": ts_a, "ts_b": ts_b,
            "keys_a": len(view_a), "keys_b": len(view_b)}


def main():
    root = tempfile.mkdtemp(prefix="mvcc-scenario-")
    try:
        print("Crash-recovery / long-reader / deleted-key scenario")
        print("=" * 70)
        for point in CRASH_POINTS:
            info = run_one_crash(point, root)
            print(f"[OK] crash@{point:<18} "
                  f"A ended (ts={info['ts_a']}, {info['keys_a']} keys); "
                  f"B stayed open (ts={info['ts_b']}, {info['keys_b']} keys)")
        print("=" * 70)
        print("All crash points recovered; snapshot isolation held and no")
        print("reader observed data newer than its own snapshot version.")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
