"""Smoke test runnable as: python3 -I tests/test_smoke.py"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mvcc_kv import DB  # noqa: E402


def main():
    d = tempfile.mkdtemp()
    try:
        db = DB(d, policy="reader", flush_threshold=4)
        for i in range(10):
            db.put(b"k%d" % i, b"v%d" % i)
        print("version", db.current_version(),
              "segments", len(db.manifest.segments))
        for i in range(10):
            db.put(b"k%d" % i, b"w%d" % i)
        db.flush()
        print("records before compact", db.record_count(),
              "disk", db.disk_bytes())
        r = db.compact()
        print("compact", r.to_dict())
        print("records after", db.record_count(), "disk", db.disk_bytes())
        tx = db.begin_read()
        print("snapshot items", tx.items()[:3])
        tx.close()
        db.close()
        db2 = DB.open(d)
        print("reopened version", db2.current_version(),
              "get k0", db2.get(b"k0"))
        db2.close()
    finally:
        shutil.rmtree(d)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
