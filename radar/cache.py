"""Disk cache so reruns don't re-pay for searches or LLM calls."""

import hashlib
import json
import os
import time


class DiskCache:
    def __init__(self, directory, ttl_seconds=None):
        self.directory = directory
        self.ttl = ttl_seconds
        if directory:
            os.makedirs(directory, exist_ok=True)

    @staticmethod
    def key(*parts):
        raw = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _path(self, key):
        return os.path.join(self.directory, key[:2], key + ".json")

    def get(self, key):
        if not self.directory:
            return None
        path = self._path(key)
        if not os.path.exists(path):
            return None
        if self.ttl is not None and time.time() - os.path.getmtime(path) > self.ttl:
            return None
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def set(self, key, value):
        if not self.directory:
            return
        path = self._path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(value, fh, ensure_ascii=False)
        os.replace(tmp, path)
