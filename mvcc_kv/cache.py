"""Byte-counting LRU block cache.

The cache stores decoded data blocks keyed by (segment_id, block_start).
Every metric needed for the cache-cost comparison is exposed:

* ``hit_bytes`` / ``miss_bytes`` -- traffic served from cache vs disk
* ``peak_bytes`` -- high-water mark of resident bytes (the cache capacity
  cost an engine actually pays)
* ``hit_count`` / ``miss_count`` -- block-level operations
"""

import collections


class LRUBlockCache:
    def __init__(self, max_bytes):
        self.max_bytes = max_bytes
        self._data = collections.OrderedDict()
        self._bytes = 0
        self.peak_bytes = 0
        self.hit_count = 0
        self.miss_count = 0
        self.hit_bytes = 0
        self.miss_bytes = 0

    def get(self, key):
        blob = self._data.get(key)
        if blob is None:
            self.miss_count += 1
            return None
        self._data.move_to_end(key)
        self.hit_count += 1
        self.hit_bytes += len(blob)
        return blob

    def put(self, key, blob):
        if self.max_bytes <= 0:
            self.miss_bytes += len(blob)
            return
        if key in self._data:
            self._bytes -= len(self._data.pop(key))
        self._data[key] = blob
        self._bytes += len(blob)
        self.miss_bytes += len(blob)
        while self._bytes > self.max_bytes and self._data:
            _, evicted = self._data.popitem(last=False)
            self._bytes -= len(evicted)
        if self._bytes > self.peak_bytes:
            self.peak_bytes = self._bytes

    def invalidate_segment(self, path):
        """Drop every block of a segment file that compaction removed."""
        dead = [k for k in self._data if k[0] == path]
        for k in dead:
            self._bytes -= len(self._data.pop(k))

    def reset_stats(self):
        self.hit_count = self.miss_count = 0
        self.hit_bytes = self.miss_bytes = 0

    @property
    def resident_bytes(self):
        return self._bytes

    def summary(self):
        total = self.hit_count + self.miss_count
        return {
            "capacity_bytes": self.max_bytes,
            "peak_resident_bytes": self.peak_bytes,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": (self.hit_count / total) if total else 0.0,
            "hit_bytes": self.hit_bytes,
            "miss_bytes": self.miss_bytes,
        }


class NullCache:
    """Cache shim that always misses -- makes the cold-read path explicit."""

    peak_bytes = 0

    def __init__(self):
        self.hit_count = 0
        self.miss_count = 0
        self.hit_bytes = 0
        self.miss_bytes = 0
        self.max_bytes = 0

    def get(self, key):
        return None

    def put(self, key, blob):
        self.miss_count += 1
        self.miss_bytes += len(blob)

    def invalidate_segment(self, path):
        pass

    def reset_stats(self):
        self.miss_count = 0
        self.miss_bytes = 0

    def summary(self):
        return {"capacity_bytes": 0, "peak_resident_bytes": 0,
                "hit_rate": 0.0, "hit_count": 0,
                "miss_count": self.miss_count}
