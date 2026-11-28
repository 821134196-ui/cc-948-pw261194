"""Low-level segment and merge invariants that earlier bugs violated."""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvcc_kv.encoding import Record  # noqa: E402
from mvcc_kv.segment import (  # noqa: E402
    SegmentInfo, SegmentReader, SegmentWriter)
from mvcc_kv.db import _merge_record_streams  # noqa: E402


class SegmentLayoutTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mvcc-seg-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_no_duplicate_records_when_blocks_small(self):
        """Multiple sparse entries in one block must not rescan that block."""
        path = os.path.join(self.dir, "seg.dat")
        w = SegmentWriter(path, block_target=60, index_interval=2)
        records = [Record(b"k%03d" % i, i + 1, value=b"v%d" % i)
                   for i in range(25)]
        for r in records:
            w.add(r)
        w.close()
        reader = SegmentReader(SegmentInfo(1, path))
        got = list(reader.iter_records())
        self.assertEqual(len(got), len(records))
        self.assertEqual([r.key for r in got], [r.key for r in records])

    def test_point_read_across_block_boundary(self):
        path = os.path.join(self.dir, "seg.dat")
        w = SegmentWriter(path, block_target=50, index_interval=2)
        # Several versions of the same key spread across blocks.
        recs = []
        for i in range(12):
            recs.append(Record(b"same", 100 - i, value=b"v%d" % i))
        for r in recs:
            w.add(r)
        w.close()
        reader = SegmentReader(SegmentInfo(1, path))
        versions = reader.get_versions(b"same")
        self.assertEqual(len(versions), 12)
        self.assertEqual([r.ts for r in versions],
                         sorted((r.ts for r in recs), reverse=True))


class MergeTests(unittest.TestCase):
    def _stream(self, key, tss):
        return [Record(key, ts, value=b"%d" % ts) for ts in sorted(tss, reverse=True)]

    def test_global_newest_first_per_key(self):
        s1 = self._stream(b"a", [1, 3]) + self._stream(b"c", [2])
        s2 = self._stream(b"a", [2, 4]) + self._stream(b"b", [5])
        merged = list(_merge_record_streams([s1, s2]))
        keys = [r.key for r in merged]
        self.assertEqual(keys, sorted(keys))  # key order
        a_ts = [r.ts for r in merged if r.key == b"a"]
        self.assertEqual(a_ts, [4, 3, 2, 1])  # globally newest-first

    def test_duplicate_versions_across_sources(self):
        s1 = self._stream(b"a", [1, 2])
        s2 = self._stream(b"a", [2, 3])
        merged = [r.ts for r in _merge_record_streams([s1, s2])
                  if r.key == b"a"]
        self.assertEqual(merged, [3, 2, 2, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
