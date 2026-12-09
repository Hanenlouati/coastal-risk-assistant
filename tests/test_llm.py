"""coastal.llm through the real anthropic SDK, with the network replaced by a local mock transport."""
import json

import anthropic
import httpx2
import pytest

from coastal import llm


@pytest.fixture
def sent(monkeypatch):
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append({"headers": dict(request.headers), "body": body})
        return httpx2.Response(200, json={
            "id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
            "content": [{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": " Hello "}],
            "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 12, "output_tokens": 3}})

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler))
    monkeypatch.setattr(llm, "_client", anthropic.Anthropic(api_key="test-key-not-real", http_client=http))
    return requests


def test_haiku_is_a_plain_request(sent):
    r = llm.create("claude-haiku-5-5", max_tokens=10, messages=[{"role": "user", "content": "hi"}])
    assert "fallbacks" not in sent[0]["body"]
    assert llm.FALLBACK_BETA not in sent[0]["headers"].get("anthropic-beta", "")
    assert llm.text_of(r) == "Hello"                     # thinking skipped, whitespace trimmed
    assert llm.usage_of(r) == {"input_tokens": 12, "output_tokens": 3}


def test_sonnet_opts_into_server_side_fallbacks(sent):
    llm.create("claude-sonnet-5-5", max_tokens=10, messages=[{"role": "user", "content": "hi"}])
    assert sent[0]["body"]["fallbacks"] == "default"
    assert llm.FALLBACK_BETA in sent[0]["headers"]["anthropic-beta"]


def test_default_models():
    assert llm.FAST_MODEL.startswith("claude-haiku") and llm.STRONG_MODEL.startswith("claude-sonnet")


def test_cost_usd():
    assert llm.cost_usd("claude-haiku-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == 0.6
    assert llm.cost_usd("claude-sonnet-5-5", {"input_tokens": 1000, "output_tokens": 0}) == 0.002
    assert llm.cost_usd("unknown-model", {"input_tokens": 1, "output_tokens": 1}) is None
