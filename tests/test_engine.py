"""Correctness tests for the multi-version KV engine and compaction.

Run with::

    python3 -I -m unittest discover -s tests -v
"""

import os
import shutil
import tempfile
import unittest

sys_path_hack = __import__("sys").path
_here = os.path.dirname(os.path.abspath(__file__))
sys_path_hack.insert(0, os.path.dirname(_here))

from mvcc_kv import DB, CrashError, CrashHooks  # noqa: E402
from mvcc_kv import compaction  # noqa: E402


class TestCaseBase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mvcc-test-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def reopen(self, **kwargs):
        return DB.open(self.dir, **kwargs)


class MvccVisibilityTests(TestCaseBase):
    """A reader sees its start version, never anything newer."""

    def test_snapshot_is_frozen_against_later_writes(self):
        db = DB(self.dir, policy="reader", flush_threshold=8)
        db.put(b"k", b"v1")
        tx = db.begin_read("long")
        snap_ts = tx.read_ts
        db.put(b"k", b"v2")
        db.put(b"new", b"x")
        self.assertEqual(tx.get(b"k"), b"v1")
        self.assertIsNone(tx.get(b"new"))
        db.flush()
        # Still frozen after the newer writes moved to disk.
        self.assertEqual(tx.get(b"k"), b"v1")
        self.assertEqual(tx.items(), [(b"k", b"v1")])
        tx.close()
        # Latest reader sees the new world.
        self.assertEqual(db.get(b"k"), b"v2")
        self.assertEqual(db.get(b"new"), b"x")
        db.close()

    def test_iterator_reopen_keeps_snapshot_version(self):
        """The headline requirement: reopen an iterator mid-transaction."""
        db = DB(self.dir, policy="reader", flush_threshold=4)
        for i in range(6):
            db.put(b"k%d" % i, b"old-%d" % i)
        tx = db.begin_read("reopen")
        first = list(tx.iterator())
        # Mutate heavily, including deletes and a flush, before reopening.
        for i in range(6):
            db.put(b"k%d" % i, b"new-%d" % i)
        db.delete(b"k0")
        db.flush()
        db.put(b"extra", b"z")
        second = list(tx.iterator())   # brand new iterator, same snapshot
        third = list(tx.iterator())    # and again
        self.assertEqual(first, second)
        self.assertEqual(second, third)
        self.assertEqual(len(second), 6)
        self.assertTrue(all(v.startswith(b"old-") for _, v in second))
        tx.close()
        db.close()

    def test_two_concurrent_readers_different_views(self):
        db = DB(self.dir, policy="reader", flush_threshold=4)
        db.put(b"k", b"v1")
        old = db.begin_read("old")
        db.put(b"k", b"v2")
        young = db.begin_read("young")
        db.put(b"k", b"v3")
        self.assertEqual(old.get(b"k"), b"v1")
        self.assertEqual(young.get(b"k"), b"v2")
        self.assertEqual(db.get(b"k"), b"v3")
        old.close()
        young.close()
        db.close()


class DeletedKeyTests(TestCaseBase):
    def test_deleted_key_reads_as_absent(self):
        db = DB(self.dir, policy="reader", flush_threshold=2)
        db.put(b"k", b"v")
        db.delete(b"k")
        db.flush()
        self.assertIsNone(db.get(b"k"))
        self.assertEqual(list(db.iter_snapshot(db.current_version())), [])
        db.close()

    def test_old_reader_still_sees_pre_delete_value(self):
        db = DB(self.dir, policy="reader", flush_threshold=2)
        db.put(b"k", b"v")
        tx = db.begin_read("before-delete")
        db.delete(b"k")
        db.flush()
        # Compaction with the reader still active must preserve k's old value.
        db.compact()
        self.assertEqual(tx.get(b"k"), b"v")
        self.assertEqual(tx.items(), [(b"k", b"v")])
        tx.close()
        # Once the reader is gone, a later compaction drops the whole key.
        result = db.compact()
        self.assertEqual(db.record_count(), 0)
        self.assertGreater(result.reclaimed_bytes, 0)
        self.assertIsNone(db.get(b"k"))
        db.close()

    def test_tombstone_survives_until_all_readers_gone(self):
        db = DB(self.dir, policy="reader", flush_threshold=2)
        db.put(b"k", b"v")
        long1 = db.begin_read("r1")
        db.delete(b"k")
        long2 = db.begin_read("r2")  # starts after the delete
        db.flush()
        db.compact()
        # r1 needs the pre-delete value; r2 sees the tombstone (absent).
        self.assertEqual(long1.get(b"k"), b"v")
        self.assertIsNone(long2.get(b"k"))
        long1.close()
        # r2 still active: tombstone must remain so r2 keeps reading absence.
        db.compact()
        self.assertIsNone(long2.get(b"k"))
        long2.close()
        db.compact()
        self.assertEqual(db.record_count(), 0)
        db.close()


class LongReaderCompactionTests(TestCaseBase):
    """One long reader ends while another is still reading."""

    def _build_history(self, db, n_keys=8, rounds=3):
        for r in range(rounds):
            for i in range(n_keys):
                db.put(b"k%d" % i, b"r%d-v%d" % (r, i))
            db.flush()

    def test_compaction_preserves_pinned_history(self):
        db = DB(self.dir, policy="reader", flush_threshold=8)
        self._build_history(db)
        long_a = db.begin_read("A")
        a_snapshot = dict(long_a.items())  # sees the last (r2) values
        self.assertTrue(all(v.startswith(b"r2") for v in a_snapshot.values()))
        # More writes + compactions while A is open.
        for i in range(8):
            db.put(b"k%d" % i, b"after-A")
        db.flush()
        db.compact()
        self.assertEqual(dict(long_a.items()), a_snapshot)

        long_b = db.begin_read("B")
        b_snapshot = dict(long_b.items())  # sees "after-A" values
        for i in range(8):
            db.put(b"k%d" % i, b"after-B")
        db.flush()
        db.compact()
        # A finishes while B is still open.
        self.assertEqual(dict(long_a.items()), a_snapshot)
        long_a.close()
        db.compact()
        # B must be completely unaffected by A closing.
        self.assertEqual(dict(long_b.items()), b_snapshot)
        # B can reopen its iterator and still get its own version.
        self.assertEqual(dict(long_b.iterator()), b_snapshot)
        long_b.close()
        db.close()

    def test_watermark_tracks_oldest_active_reader(self):
        db = DB(self.dir, policy="reader", flush_threshold=4)
        for i in range(8):
            db.put(b"k%d" % i, b"v-%d" % i)
        db.flush()
        r1 = db.begin_read("r1")
        wm1 = db.compaction_watermark()
        self.assertEqual(wm1, r1.read_ts)
        db.put(b"late", b"x")  # advance global version after r1 opened
        r2 = db.begin_read("r2")
        self.assertEqual(db.compaction_watermark(),
                         min(r1.read_ts, r2.read_ts))
        r1.close()
        self.assertEqual(db.compaction_watermark(), r2.read_ts)
        r2.close()
        self.assertEqual(db.compaction_watermark(), db.current_version())
        db.close()


class CrashRecoveryTests(TestCaseBase):
    """Power loss at every compaction stage, with readers and deletes."""

    CRASH_POINTS = ["after_some_records", "after_written", "after_manifest"]

    def _populate(self, **kw):
        db = DB(self.dir, flush_threshold=4, **kw)
        for i in range(8):
            db.put(b"k%d" % i, b"v0-%d" % i)
        for i in range(8):
            db.put(b"k%d" % i, b"v1-%d" % i)
        db.delete(b"k7")
        db.flush()
        return db

    def _assert_no_newer_than_view(self, db, read_ts, expected):
        # Every visible record must be <= the snapshot; tombstone keys absent.
        for key, value in db.iter_snapshot(read_ts):
            self.assertIn(key, expected)
            self.assertEqual(value, expected[key])
        got = {k: v for k, v in db.iter_snapshot(read_ts)}
        self.assertEqual(got, expected)

    def test_crash_at_each_stage_then_recover(self):
        for point in self.CRASH_POINTS:
            with self.subTest(crash_point=point):
                shutil.rmtree(self.dir, ignore_errors=True)
                os.makedirs(self.dir, exist_ok=True)
                db = self._populate(policy="reader")
                pinned = db.begin_read("pinned")
                pinned_ts = pinned.read_ts
                expected = dict(pinned.items())
                hooks = CrashHooks(**{point: True})
                with self.assertRaises(CrashError):
                    db.compact(hooks=hooks)
                db.hard_close()
                # The old process is gone; simulate reopen with recovery.
                recovered = self.reopen(policy="reader")
                # Pinned snapshot died with the process (new epoch): verify
                # the *same logical view* is still reconstructable at its ts.
                self._assert_no_newer_than_view(
                    recovered, pinned_ts, expected)
                # k7 was deleted before the snapshot: still absent afterwards.
                self.assertIsNone(recovered.get(b"k7"))
                # Re-running compaction after recovery must succeed.
                recovered.compact()
                self._assert_no_newer_than_view(
                    recovered, pinned_ts, expected)
                self.assertEqual(recovered.current_version(), pinned_ts)
                recovered.close()

    def test_long_reader_survives_crash_with_other_reader_active(self):
        for point in self.CRASH_POINTS:
            with self.subTest(crash_point=point):
                shutil.rmtree(self.dir, ignore_errors=True)
                os.makedirs(self.dir, exist_ok=True)
                db = self._populate(policy="reader")
                reader_a = db.begin_read("A")
                view_a = dict(reader_a.items())
                reader_b = db.begin_read("B")
                view_b = dict(reader_b.items())
                hooks = CrashHooks(**{point: True})
                with self.assertRaises(CrashError):
                    db.compact(hooks=hooks)
                db.hard_close()
                rec = self.reopen(policy="reader")
                # Recreate readers at the same explicit versions and confirm
                # neither view gained data newer than its own snapshot.
                self._assert_no_newer_than_view(rec, reader_a.read_ts, view_a)
                self._assert_no_newer_than_view(rec, reader_b.read_ts, view_b)
                rec.close()

    def test_no_orphan_tmp_files_after_recovery(self):
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir, exist_ok=True)
        db = self._populate(policy="reader")
        with self.assertRaises(CrashError):
            db.compact(hooks=CrashHooks(after_written=True))
        db.hard_close()
        self.reopen(policy="reader").close()
        leftovers = [n for n in os.listdir(self.dir) if n.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_wal_torn_tail_is_dropped(self):
        db = DB(self.dir, policy="reader", flush_threshold=100)
        db.put(b"durable", b"yes")
        db.close()
        wal = os.path.join(self.dir, "wal.log")
        with open(wal, "ab") as f:
            f.write(b"MVCR\x00\x00\x00\xffpartial-garbage")  # torn record
        rec = self.reopen(policy="reader")
        self.assertEqual(rec.get(b"durable"), b"yes")
        rec.close()


class PolicyComparisonTests(TestCaseBase):
    """Structural differences between defer and reader policies."""

    def _garbage_heavy_db(self, policy):
        db = DB(self.dir, policy=policy, flush_threshold=4)
        # Many small segments, each holding soon-shadowed versions.
        for r in range(6):
            for i in range(8):
                db.put(b"k%d" % i, b"r%d" % r)
            db.flush()
        return db

    def test_defer_keeps_partial_segments_untouched(self):
        db = self._garbage_heavy_db("defer")
        before = len(db.manifest.segments)
        seg_before = db.segment_bytes()
        result = db.compact()
        # No reader: fully-cold segments whose records are all shadowed can
        # be deleted, but partially-live segments are never rewritten.
        self.assertEqual(result.rewrite_bytes, 0)
        self.assertLessEqual(len(db.manifest.segments), before)
        self.assertEqual(db.segment_bytes(),
                         seg_before - result.reclaimed_bytes)
        # Data still fully readable.
        self.assertEqual(db.get(b"k0"), b"r5")
        db.close()

    def test_reader_rewrites_and_prunes(self):
        db = self._garbage_heavy_db("reader")
        result = db.compact()
        # All cold segments merged into compacted survivor-only segments.
        self.assertGreater(result.rewrite_bytes, 0)
        self.assertEqual(db.record_count(), 8)  # one live version per key
        for i in range(8):
            self.assertEqual(db.get(b"k%d" % i), b"r5")
        db.close()

    def test_reader_respects_pinned_watermark(self):
        db = self._garbage_heavy_db("reader")
        # Open the reader halfway through the history, then grow history.
        tx = db.begin_read("pinned")
        pinned = dict(tx.items())
        for i in range(8):
            db.put(b"k%d" % i, b"r6")
        db.flush()
        result = db.compact()
        # History needed by the pinned reader survives alongside newer data.
        self.assertEqual(dict(tx.items()), pinned)
        self.assertGreater(db.record_count(), 8)
        tx.close()
        db.compact()
        # With no reader pinned to the past, only live versions remain.
        self.assertEqual(db.record_count(), 8)
        db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
