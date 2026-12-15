"""Retries, fallback model and circuit breaker in coastal.llm, through the real anthropic SDK with a mock network;
and the idempotency store."""
import json

import anthropic
import httpx2
import pytest

from coastal import idempotency, llm, tracing

OK = {"id": "msg_test", "type": "message", "role": "assistant", "content": [{"type": "text", "text": "ok"}],
      "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 100}}


def error(status, kind):
    return httpx2.Response(status, json={"type": "error", "error": {"type": kind, "message": kind}})


@pytest.fixture
def api(monkeypatch):
    """A scripted Claude API: `api.script[model]` is a list of statuses to return in order (200 = success)."""
    class Api:
        script: dict[str, list[int]] = {}
        seen: list[str] = []

    def handler(request):
        model = json.loads(request.content)["model"]
        Api.seen.append(model)
        status = Api.script.get(model, [200]).pop(0) if Api.script.get(model) else 200
        if status == 200:
            return httpx2.Response(200, json={**OK, "model": model})
        return error(status, {429: "rate_limit_error", 529: "overloaded_error", 400: "invalid_request_error",
                              500: "api_error"}[status])

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(llm, "_client", anthropic.Anthropic(api_key="test-key-not-real", http_client=http,
                                                            max_retries=0))
    waits = []
    monkeypatch.setattr(llm, "_sleep", waits.append)
    monkeypatch.setattr(llm, "FALLBACK_MODEL", "claude-sonnet-5-5")
    llm._breakers.clear()
    Api.script, Api.seen, Api.waits = {}, [], waits
    yield Api
    llm._breakers.clear()


HI = {"max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}


def test_transient_errors_are_retried_with_backoff(api):
    api.script = {"claude-haiku-5-5": [529, 429, 200]}
    with tracing.request_timer() as timer:
        r = llm.create("claude-haiku-5-5", **HI)
    assert llm.text_of(r) == "ok" and api.seen == ["claude-haiku-5-5"] * 3
    assert timer.counts["llm.retries"] == 2 and "llm.fallbacks" not in timer.counts
    assert len(api.waits) == 2 and all(0 <= w <= llm.BACKOFF_CAP_S for w in api.waits)


def test_client_errors_are_not_retried(api):
    api.script = {"claude-haiku-5-5": [400]}
    with pytest.raises(anthropic.BadRequestError):
        llm.create("claude-haiku-5-5", **HI)
    assert api.seen == ["claude-haiku-5-5"] and api.waits == []      # same input, same error: no retry, no fallback


def test_fallback_model_answers_when_the_main_one_keeps_failing(api):
    api.script = {"claude-haiku-5-5": [529, 529, 529]}
    with tracing.request_timer() as timer:
        r = llm.create("claude-haiku-5-5", **HI)
    assert api.seen == ["claude-haiku-5-5"] * 3 + ["claude-sonnet-5-5"] and r.model == "claude-sonnet-5-5"
    assert timer.counts["llm.fallbacks"] == 1
    assert timer.counts["llm.cost_usd"] == llm.cost_usd("claude-sonnet-5-5", {"input_tokens": 1000,
                                                                            "output_tokens": 100})


def test_no_fallback_mid_conversation_with_thinking_blocks(api):
    api.script = {"claude-haiku-5-5": [500, 500, 500]}
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": [{"type": "thinking", "thinking": "", "signature": "s"},
                                                 {"type": "text", "text": "a"}]},
               {"role": "user", "content": "more"}]
    with pytest.raises(anthropic.InternalServerError):
        llm.create("claude-haiku-5-5", max_tokens=10, messages=history)
    assert "claude-sonnet-5-5" not in api.seen


def test_open_circuit_skips_the_failing_model(api):
    for _ in range(5):
        llm.breaker("claude-haiku-5-5").record(ok=False)
    with tracing.request_timer() as timer:
        llm.create("claude-haiku-5-5", **HI)
    assert api.seen == ["claude-sonnet-5-5"]                         # no time lost on a model that is down
    assert timer.counts["llm.circuit_skips"] == 1 and timer.counts["llm.fallbacks"] == 1


def test_circuit_breaker_opens_and_closes():
    now = [0.0]
    cb = llm.CircuitBreaker(threshold=3, window_s=60, cooldown_s=30, clock=lambda: now[0])
    cb.record(ok=False)
    now[0] = 61
    cb.record(ok=False)
    cb.record(ok=False)
    assert cb.allow()                                                # the first failure left the 60 s window
    cb.record(ok=False)
    assert not cb.allow()
    now[0] = 92
    assert cb.allow()                                                # cooldown over: one trial call
    cb.record(ok=True)
    assert cb.allow()


def test_backoff_respects_retry_after_with_a_cap():
    def rate_limited(retry_after):
        response = httpx2.Response(429, headers={"retry-after": retry_after},
                                   request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
        return anthropic.RateLimitError("rate", response=response, body=None)

    assert llm.backoff_s(0, rate_limited("5")) >= 5
    assert llm.backoff_s(0, rate_limited("600")) <= llm.RETRY_AFTER_CAP_S
    assert 0 <= llm.backoff_s(10) <= llm.BACKOFF_CAP_S               # exponential, but capped


def test_idempotency_store_states():
    now = [0.0]
    store = idempotency.IdempotencyStore(ttl_s=60, clock=lambda: now[0])
    assert store.begin("k", "a") == ("new", None)
    assert store.begin("k", "a") == ("in_progress", None)
    assert store.begin("k", "b") == ("mismatch", None)
    store.finish("k", {"answer": 1})
    assert store.begin("k", "a") == ("replay", {"answer": 1})
    assert store.begin("failed", "a")[0] == "new"
    store.release("failed")
    assert store.begin("failed", "a")[0] == "new"                    # a failed request can be retried
    now[0] = 61
    assert store.begin("k", "a") == ("new", None)                    # expired
