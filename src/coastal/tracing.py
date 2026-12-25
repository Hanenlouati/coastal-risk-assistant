"""Langfuse tracing: one trace per question, with the agent loop, every tool call and every LLM call
(model, tokens, cost, latency) as nested observations.

On only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (LANGFUSE_BASE_URL defaults to the EU cloud);
otherwise every helper here is a no-op, so tests and CI run without an account.

Step timings (always on, no account needed): `with request_timer() as t:` around a request and
`with step("llm"):` around each part. Each step records its *own* time (nested steps excluded), so
the steps plus "app" (our code outside any step) add up to the total: waiting on Claude or Qdrant is
separated from in-app processing. The API returns it, logs it and sends it as a Server-Timing header.
"""
import contextvars
import functools
import os
import time
from contextlib import contextmanager

ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))

if ENABLED:
    from langfuse import get_client, observe
else:
    def observe(func=None, **_):
        """No-op stand-in for langfuse.observe."""
        if func is None:
            return lambda f: f
        return func

    get_client = None


def generation(model: str, usage: dict, cost_usd: float | None, output: str, stop_reason: str | None) -> None:
    """Attach model, token usage and cost to the current LLM-call observation."""
    if ENABLED:
        get_client().update_current_generation(
            model=model, output=output, metadata={"stop_reason": stop_reason},
            usage_details={"input": usage["input_tokens"], "output": usage["output_tokens"]},
            cost_details={"total": cost_usd} if cost_usd is not None else None)


def annotate(**metadata) -> None:
    """Add metadata (e.g. request_id, mode) to the current span."""
    if ENABLED:
        get_client().update_current_span(metadata=metadata)


def flush() -> None:
    if ENABLED:
        get_client().flush()


def traced(name: str, as_type: str = "span", capture_input: bool = True):
    """observe() with a name and type; plain function when tracing is off."""
    def wrap(func):
        return functools.wraps(func)(observe(name=name, as_type=as_type, capture_input=capture_input)(func))
    return wrap


def trace_id_kwargs(request_id: str) -> dict:
    """Make the API's request_id (32 hex chars) the Langfuse trace id, so feedback can find its trace."""
    return {"langfuse_trace_id": request_id} if ENABLED else {}


def score(request_id: str, name: str, value: float | str, comment: str | None = None,
          data_type: str = "NUMERIC") -> None:
    """Attach a score to the trace of a request: NUMERIC (e.g. user feedback 1 / -1) or CATEGORICAL (a label)."""
    if ENABLED:
        get_client().create_score(trace_id=request_id, name=name, value=value, data_type=data_type, comment=comment)


class StepTimer:
    """Per-request step timings; see request_timer() and step()."""

    def __init__(self):
        self.self_s: dict[str, float] = {}
        self._inner = [0.0]   # stack: time spent in child steps of each open step (index 0 = the request)
        self.total_s = 0.0
        self.counts: dict[str, float] = {}   # e.g. llm.retries, llm.fallbacks, llm.cost_usd (see add())

    def breakdown_ms(self) -> dict[str, int]:
        """{step: own time in ms, ..., "app": time outside every step, "total": request time}."""
        out = {name: round(s * 1000) for name, s in sorted(self.self_s.items(), key=lambda kv: -kv[1])}
        out["app"] = round(max(self.total_s - self._inner[0], 0.0) * 1000)
        out["total"] = round(self.total_s * 1000)
        return out

    def server_timing(self) -> str:
        """The breakdown as an HTTP Server-Timing header value (shown in the browser's dev tools)."""
        return ", ".join(f"{name};dur={ms}" for name, ms in self.breakdown_ms().items())


_timer: contextvars.ContextVar[StepTimer | None] = contextvars.ContextVar("step_timer", default=None)


@contextmanager
def request_timer():
    """Time one request; step() calls made inside it (same thread or context) are recorded on it."""
    timer = StepTimer()
    token = _timer.set(timer)
    start = time.perf_counter()
    try:
        yield timer
    finally:
        timer.total_s = time.perf_counter() - start
        _timer.reset(token)


def add(name: str, value: float = 1) -> None:
    """Add to a per-request counter (e.g. "llm.retries"); no-op outside request_timer()."""
    timer = _timer.get()
    if timer is not None:
        timer.counts[name] = timer.counts.get(name, 0) + value


@contextmanager
def step(name: str):
    """Time one part of the request (e.g. "llm", "qdrant", "tool.search_ipcc"); no-op outside request_timer()."""
    timer = _timer.get()
    if timer is None:
        yield
        return
    timer._inner.append(0.0)
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        inner = timer._inner.pop()
        timer.self_s[name] = timer.self_s.get(name, 0.0) + elapsed - inner
        timer._inner[-1] += elapsed
