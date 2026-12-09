"""Langfuse tracing: one trace per question, with the agent loop, every tool call and every LLM call
(model, tokens, cost, latency) as nested observations.

On only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set (LANGFUSE_BASE_URL defaults to the EU cloud);
otherwise every helper here is a no-op, so tests and CI run without an account.
"""
import functools
import os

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


def score(request_id: str, name: str, value: float, comment: str | None = None) -> None:
    """Attach a score (e.g. user feedback 1 / -1) to the trace of a request."""
    if ENABLED:
        get_client().create_score(trace_id=request_id, name=name, value=value, data_type="NUMERIC", comment=comment)
