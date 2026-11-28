"""Read-snapshot registry.

A read transaction (``ReadTxn``) pins the *global version* it started at.
Compaction must never destroy a record that any still-open reader could see,
including readers that reopen their iterator halfway through -- so the pinned
set is persisted and consulted after crash recovery too.

The registry is an append-only JSON-lines log, atomically rotated once it
grows beyond ``REWRITE_AFTER`` records so long-lived databases do not keep
tombstone entries forever.
"""

import json
import os

SNAPSHOT_FILE = "snapshots.jsonl"
SNAPSHOT_TMP = "snapshots.jsonl.tmp"
REWRITE_AFTER = 64


class ReadSnapshot:
    __slots__ = ("snap_id", "read_ts", "name")

    def __init__(self, snap_id, read_ts, name=""):
        self.snap_id = snap_id
        self.read_ts = read_ts
        self.name = name


class SnapshotRegistry:
    def __init__(self, dir_path, fsync=True, epoch=0):
        self.path = os.path.join(dir_path, SNAPSHOT_FILE)
        self.fsync = fsync
        self.epoch = epoch
        self._next_id = 1
        self._active = {}  # snap_id -> ReadSnapshot
        self._log_records = 0
        self._reload()

    def _reload(self):
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # Torn final line from a crash mid-append: ignore it.
                    continue
                self._apply(rec)

    def _apply(self, rec):
        # Crash reconciliation: snapshots belong to the engine epoch that
        # opened them. A reader that was mid-flight when power died can never
        # resume, so stale-epoch snapshots cannot pin history after reopen.
        if rec.get("epoch", 0) != self.epoch:
            return
        sid = rec["snap_id"]
        self._next_id = max(self._next_id, sid + 1)
        if rec["op"] == "open":
            self._active[sid] = ReadSnapshot(sid, rec["read_ts"], rec.get("name", ""))
        elif rec["op"] == "close" and sid in self._active:
            del self._active[sid]
        self._log_records += 1

    def _append(self, rec):
        rec["epoch"] = self.epoch
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        self._log_records += 1
        if self._log_records >= REWRITE_AFTER:
            self._rewrite()

    def _rewrite(self):
        tmp = os.path.join(os.path.dirname(self.path), SNAPSHOT_TMP)
        with open(tmp, "w", encoding="utf-8") as f:
            for snap in self._active.values():
                f.write(json.dumps({
                    "op": "open", "snap_id": snap.snap_id,
                    "read_ts": snap.read_ts, "name": snap.name,
                    "epoch": self.epoch}) + "\n")
            f.flush()
            if self.fsync:
                os.fsync(f.fileno())
        os.replace(tmp, self.path)
        if self.fsync:
            _fsync_dir(os.path.dirname(self.path))
        self._log_records = len(self._active)

    def open_snapshot(self, read_ts, name=""):
        snap = ReadSnapshot(self._next_id, read_ts, name)
        self._next_id += 1
        self._active[snap.snap_id] = snap
        self._append({"op": "open", "snap_id": snap.snap_id,
                      "read_ts": read_ts, "name": name})
        return snap

    def close_snapshot(self, snap_id):
        if snap_id in self._active:
            del self._active[snap_id]
            self._append({"op": "close", "snap_id": snap_id})

    def active_snapshots(self):
        return list(self._active.values())

    def oldest_read_ts(self):
        """Smallest pinned version; ``None`` when no reader is active."""
        if not self._active:
            return None
        return min(s.read_ts for s in self._active.values())


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
