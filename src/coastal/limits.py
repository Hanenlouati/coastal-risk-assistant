"""Abuse and cost protection for a public /ask endpoint.

- Rate limit: at most RATE_LIMIT_PER_MINUTE questions per client IP in any 60 s window (sliding window).
- Daily spend cap: once today's LLM cost (UTC day) reaches DAILY_BUDGET_USD, /ask answers 503 until midnight UTC.
State is in memory, per API process: with N replicas the real cap is N x DAILY_BUDGET_USD, so set it per replica
(a shared store such as Redis would make it global).
"""
import os
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "10"))
DAILY_BUDGET_USD = float(os.getenv("DAILY_BUDGET_USD", "1.0"))

_lock = threading.Lock()
_hits: dict[str, deque] = defaultdict(deque)
_spend = {"day": "", "usd": 0.0}


def allow_request(client: str, now: float | None = None) -> bool:
    """True if this client may ask now (and records the request)."""
    now = time.monotonic() if now is None else now
    with _lock:
        q = _hits[client]
        while q and now - q[0] >= 60:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MINUTE:
            return False
        q.append(now)
        return True


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def budget_left() -> bool:
    with _lock:
        if _spend["day"] != _today():
            _spend.update(day=_today(), usd=0.0)
        return _spend["usd"] < DAILY_BUDGET_USD


def record_cost(usd: float | None) -> None:
    with _lock:
        if _spend["day"] != _today():
            _spend.update(day=_today(), usd=0.0)
        _spend["usd"] += usd or 0.0


def spent_today() -> float:
    with _lock:
        return _spend["usd"] if _spend["day"] == _today() else 0.0


def reset() -> None:
    """For tests."""
    with _lock:
        _hits.clear()
        _spend.update(day="", usd=0.0)
