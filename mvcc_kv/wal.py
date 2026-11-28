"""Write-ahead log.

The WAL is an append-only stream of :mod:`mvcc_kv.encoding` records. A commit
is durable once ``append`` returns (fsync). Recovery replays whole records and
silently drops a torn trailing record -- exactly what power loss mid-append
leaves behind.
"""

import os

from .encoding import REC_MAGIC, decode_record, encode_record


class WAL:
    def __init__(self, path, fsync=True):
        self.path = path
        self.fsync = fsync
        self._f = open(path, "ab")

    def append(self, rec):
        self._f.write(encode_record(rec))
        if self.fsync:
            self._f.flush()
            os.fsync(self._f.fileno())

    def close(self):
        self._f.close()

    def destroy(self):
        self._f.close()
        if os.path.exists(self.path):
            os.remove(self.path)


def replay_wal(path):
    """Return all intact records from a WAL file; torn tail is ignored."""
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        blob = f.read()
    records = []
    pos = 0
    while pos < len(blob):
        if blob[pos : pos + 4] != REC_MAGIC:
            # Torn or garbage at the tail: stop, keep everything decoded so far.
            break
        try:
            rec, pos = decode_record(blob, pos)
        except Exception:
            break
        records.append(rec)
    return records
