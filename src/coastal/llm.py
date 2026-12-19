"""Claude client shared by the agent, the RAG answer step and the re-ranker.

Models (override in .env):
- FAST_MODEL   claude-haiku-5-5   ($0.10 / $0.50 per 1M input / output tokens): agent, answers, re-ranking
- STRONG_MODEL claude-sonnet-5-5  ($2 / $10): LLM judge and the "strong" side of the cheap-vs-strong test

The key is read from ANTHROPIC_API_KEY in .env (never committed). For Claude Sonnet 5.5 the request opts into
server-side fallbacks: if a safety classifier declines the request, the API retries it on a substitute model.
Claude Haiku 5.5 has no server-side fallback, so callers must check for stop_reason == "refusal".

Reliability policy (all automatic, every decision counted per request and logged):
1. Timeout: every call gives up after LLM_TIMEOUT_S (default 60 s); it never hangs a worker thread.
2. Retries are owned by this module only (the SDK's own retries are off), so they are never stacked and
   every retry is visible. Only transient errors are retried: connection errors and timeouts, 429 (rate
   limit) and 5xx (including 529 "overloaded"). A 400/401/403 would fail the same way again, so it is not.
3. Backoff: exponential with full jitter, random(0, min(8 s, 1 s x 2^attempt)), so many clients don't retry
   in sync; a Retry-After header from the API is respected (up to 20 s). At most LLM_MAX_RETRIES (default 2).
4. Fallback: if the model still fails after its retries, the same request goes once to LLM_FALLBACK_MODEL
   (default: the strong model). Not done mid-conversation when the history holds the first model's thinking
   blocks, which another model may not accept; then the error goes to the caller (the API maps it to 429/502).
5. Circuit breaker: after 5 failures of a model within 60 s, calls skip it for 30 s and go straight to the
   fallback, instead of waiting through timeouts and retries on a model that is down.

Prompt caching (the agent sends cache_control; see agent.run): input read from the cache costs 0.1x the input
price (Sonnet 5.5: 0.05x), input written to it 1.25x (5-minute TTL). usage_of() reports both kinds, and
cost_usd() prices them, so the reported cost stays the billed cost.
"""
import contextlib
import logging
import os
import random
import threading
import time

import anthropic
from dotenv import load_dotenv

load_dotenv()

from coastal import tracing  # noqa: E402  (reads the Langfuse keys loaded above)

log = logging.getLogger("coastal.llm")

FAST_MODEL = os.getenv("FAST_MODEL", "claude-haiku-5-5")
STRONG_MODEL = os.getenv("STRONG_MODEL", "claude-sonnet-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5"}

LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))
MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", STRONG_MODEL)   # empty string = no fallback
BACKOFF_BASE_S, BACKOFF_CAP_S, RETRY_AFTER_CAP_S = 1.0, 8.0, 20.0

RETRYABLE = (anthropic.APIConnectionError,   # includes APITimeoutError
             anthropic.RateLimitError,       # 429
             anthropic.InternalServerError)  # 5xx, includes 529 OverloadedError

# USD per 1M tokens (input, output, cache read). Used to report the cost of every request.
PRICES = {"claude-haiku-5-5": (0.10, 0.50, 0.01), "claude-sonnet-5-5": (2.0, 10.0, 0.10)}
CACHE_WRITE_MULTIPLIER = 1.25   # 5-minute cache entries cost 1.25x the input price to write
CACHE_KEYS = ("cache_creation_input_tokens", "cache_read_input_tokens")

_client = None
_sleep = time.sleep   # replaced in tests


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(timeout=LLM_TIMEOUT_S, max_retries=0)   # retries: see _send_with_retries
    return _client


class CircuitBreaker:
    """Opens after `threshold` failures within `window_s`; while open (`cooldown_s`) allow() is False.
    After the cooldown one call is let through: success closes it, failure opens it again."""

    def __init__(self, threshold: int = 5, window_s: float = 60, cooldown_s: float = 30, clock=time.monotonic):
        self.threshold, self.window_s, self.cooldown_s, self.clock = threshold, window_s, cooldown_s, clock
        self._failures: list[float] = []
        self._open_until = 0.0
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            return self.clock() >= self._open_until

    def record(self, ok: bool) -> None:
        with self._lock:
            now = self.clock()
            if ok:
                self._failures.clear()
                return
            self._failures = [t for t in self._failures if now - t < self.window_s] + [now]
            if len(self._failures) >= self.threshold:
                self._open_until = now + self.cooldown_s
                self._failures.clear()
                log.warning("circuit opened for %.0f s", self.cooldown_s)


_breakers: dict[str, CircuitBreaker] = {}
_breakers_lock = threading.Lock()


def breaker(model: str) -> CircuitBreaker:
    with _breakers_lock:
        return _breakers.setdefault(model, CircuitBreaker())


def _send(model: str, params: dict):
    if model in FALLBACK_MODELS:
        return client().beta.messages.create(model=model, betas=[FALLBACK_BETA], fallbacks="default", **params)
    return client().messages.create(model=model, **params)


def backoff_s(attempt: int, error: Exception | None = None) -> float:
    """Full jitter: random in [0, min(cap, base x 2^attempt)]; at least the API's Retry-After if it sent one."""
    wait = random.uniform(0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** attempt))
    response = getattr(error, "response", None)
    retry_after = response.headers.get("retry-after") if response is not None else None
    if retry_after:
        with contextlib.suppress(ValueError):   # an HTTP date instead of seconds: keep the jittered wait
            wait = max(wait, min(float(retry_after), RETRY_AFTER_CAP_S))
    return wait


def _send_with_retries(model: str, params: dict):
    for attempt in range(MAX_RETRIES + 1):
        try:
            with tracing.step("llm"):   # time spent waiting on Claude
                response = _send(model, params)
            breaker(model).record(ok=True)
            return response
        except RETRYABLE as e:
            breaker(model).record(ok=False)
            if attempt == MAX_RETRIES:
                raise
            wait = backoff_s(attempt, e)
            log.warning("%s failed (%s), retry %d/%d in %.1f s", model, type(e).__name__, attempt + 1,
                        MAX_RETRIES, wait)
            tracing.add("llm.retries")
            with tracing.step("llm.backoff"):
                _sleep(wait)


def _has_thinking(messages) -> bool:
    """True if an earlier assistant turn holds thinking blocks (they are tied to the model that wrote them)."""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if message.get("role") == "assistant" and isinstance(content, list):
            for block in content:
                kind = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                if kind in ("thinking", "redacted_thinking"):
                    return True
    return False


def models_to_try(model: str, params: dict) -> list[str]:
    """The model, then the fallback model if there is one and switching is safe; open circuits are skipped."""
    chain = [model]
    if FALLBACK_MODEL and model != FALLBACK_MODEL and not _has_thinking(params.get("messages")):
        chain.append(FALLBACK_MODEL)
    usable = [m for m in chain if breaker(m).allow()]
    return usable or chain[-1:]   # every circuit open: still try the last one rather than fail without a call


@tracing.traced("claude", as_type="generation")
def create(model: str, **params):
    """messages.create with timeout, retries, fallback and circuit breaker (see the module docstring); traced."""
    chain = models_to_try(model, params)
    if chain[0] != model:
        tracing.add("llm.circuit_skips")
        log.warning("circuit open for %s, using %s", model, chain[0])
    for i, current in enumerate(chain):
        try:
            response = _send_with_retries(current, params)
        except RETRYABLE as e:
            if i == len(chain) - 1:
                raise
            log.warning("%s failed after %d retries (%s), falling back to %s", current, MAX_RETRIES,
                        type(e).__name__, chain[i + 1])
            continue
        if current != model:
            tracing.add("llm.fallbacks")
        usage = usage_of(response)
        cost = cost_usd(current, usage)
        tracing.add("llm.calls")
        tracing.add("llm.cost_usd", cost or 0.0)   # priced with the model that actually answered
        tracing.generation(getattr(response, "model", current), usage, cost, text_of(response),
                           response.stop_reason)
        return response
    raise RuntimeError("unreachable")   # the loop returns or raises


def text_of(response) -> str:
    """The text of a response (thinking and tool blocks are skipped)."""
    return "".join(b.text for b in response.content if b.type == "text").strip()


def usage_of(response) -> dict:
    """Token counts; the cache fields only when non-zero. input_tokens excludes cached tokens (API semantics)."""
    u = response.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}
    for key in CACHE_KEYS:
        if getattr(u, key, None):
            usage[key] = getattr(u, key)
    return usage


def cost_usd(model: str, usage: dict) -> float | None:
    """Price of the given token usage, cache writes and reads included; None for a model without a known price."""
    if model not in PRICES:
        return None
    price_in, price_out, price_read = PRICES[model]
    return round((usage["input_tokens"] * price_in + usage["output_tokens"] * price_out
                  + usage.get("cache_creation_input_tokens", 0) * price_in * CACHE_WRITE_MULTIPLIER
                  + usage.get("cache_read_input_tokens", 0) * price_read) / 1e6, 6)
