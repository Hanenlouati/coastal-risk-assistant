"""Idempotency keys for POST /ask and POST /feedback.

A client that retries a POST (timeout, dropped connection) may send the same request twice. With an
`Idempotency-Key` header (any unique string, e.g. a UUID per question), the second request gets the stored
answer: no second LLM call, no second charge, no duplicate feedback score.

- Same key, same body, first request finished  -> "replay": the stored response is returned.
- Same key, same body, first request running   -> "in_progress": 409, try again shortly.
- Same key, different body                      -> "mismatch": 422 (a key belongs to one request).
- First request failed                          -> the key is released, so a retry runs again.

Keys live IDEMPOTENCY_TTL_S (default 1 h) in memory, per API process. With several replicas a retry can land
on another pod, so a production setup would keep them in a shared store (Redis SET NX with a TTL), like limits.py.
"""
import hashlib
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Literal

TTL_S = float(os.getenv("IDEMPOTENCY_TTL_S", "3600"))
MAX_KEYS = 10_000

Status = Literal["new", "replay", "in_progress", "mismatch"]
_RUNNING = object()


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class IdempotencyStore:
    def __init__(self, ttl_s: float = TTL_S, max_keys: int = MAX_KEYS, clock=time.monotonic):
        self.ttl_s, self.max_keys, self.clock = ttl_s, max_keys, clock
        self._items: OrderedDict[str, tuple[str, object, float]] = OrderedDict()   # key -> (fingerprint, value, t)
        self._lock = threading.Lock()

    def begin(self, key: str, fp: str) -> tuple[Status, object | None]:
        """Claim a key. "new" means: run the request, then call finish() (or release() if it fails)."""
        with self._lock:
            now = self.clock()
            while self._items and now - next(iter(self._items.values()))[2] > self.ttl_s:
                self._items.popitem(last=False)                       # oldest first: drop expired keys
            if key in self._items:
                stored_fp, value, _ = self._items[key]
                if stored_fp != fp:
                    return "mismatch", None
                return ("in_progress", None) if value is _RUNNING else ("replay", value)
            if len(self._items) >= self.max_keys:
                self._items.popitem(last=False)
            self._items[key] = (fp, _RUNNING, now)
            return "new", None

    def finish(self, key: str, value: object) -> None:
        with self._lock:
            if key in self._items:
                fp, _, t = self._items[key]
                self._items[key] = (fp, value, t)

    def release(self, key: str) -> None:
        with self._lock:
            self._items.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
