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


@pytest.mark.parametrize("model", ["claude-haiku-5-5", "claude-sonnet-5-5"])   # plain and fallback-beta paths
def test_cache_control_reaches_the_api(sent, model):
    system = [{"type": "text", "text": "rules", "cache_control": {"type": "ephemeral"}}]
    llm.create(model, max_tokens=10, system=system, cache_control={"type": "ephemeral"},
               messages=[{"role": "user", "content": "hi"}])
    body = sent[0]["body"]
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}


def test_usage_of_reports_cache_tokens():
    from types import SimpleNamespace
    u = SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=900)
    assert llm.usage_of(SimpleNamespace(usage=u)) == {"input_tokens": 10, "output_tokens": 5,
                                                      "cache_read_input_tokens": 900}


def test_cost_usd_prices_cache_writes_and_reads():
    write = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 1_000_000}
    read = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 1_000_000}
    assert llm.cost_usd("claude-haiku-5-5", write) == 0.125     # 1.25x $0.10
    assert llm.cost_usd("claude-haiku-5-5", read) == 0.01       # 0.1x $0.10
    assert llm.cost_usd("claude-sonnet-5-5", write) == 2.5
    assert llm.cost_usd("claude-sonnet-5-5", read) == 0.1       # Sonnet 5.5 reads are 0.05x
