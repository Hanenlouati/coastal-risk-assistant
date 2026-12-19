"""HTTP API: request validation, both answer modes, cost reporting, error mapping, feedback log."""
import json
import threading

import anthropic
import httpx
import pytest
from conftest import reply, text, tool_use
from fastapi.testclient import TestClient

from coastal import agent, api

CHUNKS = [{"id": "IPCC_AR6_WGI_SPM_p21_c0", "doc": "IPCC_AR6_WGI_SPM", "page": 21, "text": "0.63-1.01 m by 2100"}]


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WARM_UP", "0")
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    from coastal import limits
    limits.reset()
    api._ask_keys.clear()
    api._feedback_keys.clear()
    with TestClient(api.app) as c:
        yield c


def test_agent_mode_returns_answer_steps_and_cost(client, fake_claude, tmp_path):
    fake_claude.replies = [reply([text("About 0.85 km2 [Lecce flood model].")], input_tokens=1000, output_tokens=100)]
    r = client.post("/ask", json={"question": "How much of Lecce floods in 2080?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "About 0.85 km2 [Lecce flood model]." and body["mode"] == "agent"
    assert body["model"] == agent.MODEL and body["usage"] == {"input_tokens": 1000, "output_tokens": 100,
                                                                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    assert body["cost_usd"] == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)
    logged = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert logged[0]["request_id"] == body["request_id"] and logged[0]["question"].startswith("How much")


def test_rag_mode_searches_ipcc_and_cites(client, fake_claude, monkeypatch):
    class FakeSearch:
        def search(self, query, k=5):
            return CHUNKS

    monkeypatch.setattr(api, "_ipcc", FakeSearch())
    fake_claude.replies = [reply([text("0.63-1.01 m [AR6 WGI SPM, p.21]")])]
    body = client.post("/ask", json={"question": "Sea level rise by 2100?", "mode": "rag"}).json()
    assert body["steps"] == [{"tool": "search_ipcc", "query": "Sea level rise by 2100?",
                              "ids": ["IPCC_AR6_WGI_SPM_p21_c0"]}]
    assert "[AR6 WGI SPM, p.21]" in fake_claude.requests[0]["messages"][0]["content"]


@pytest.mark.parametrize("payload", [{"question": "hi"}, {"question": "x" * 1001}, {"question": "valid?", "mode": "x"}, {}])
def test_invalid_requests_are_rejected_before_any_llm_call(client, fake_claude, payload):
    assert client.post("/ask", json=payload).status_code == 422
    assert fake_claude.requests == []


def _api_error(cls, status):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("error", response=httpx.Response(status, request=request), body=None)


@pytest.mark.parametrize(("error", "status"), [
    (_api_error(anthropic.AuthenticationError, 401), 503),
    (_api_error(anthropic.RateLimitError, 429), 429),
    (_api_error(anthropic.InternalServerError, 500), 502),
])
def test_llm_errors_become_clear_http_errors(client, monkeypatch, error, status):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(agent, "run", fail)
    assert client.post("/ask", json={"question": "Will Lecce flood?"}).status_code == status


def test_feedback_is_logged(client, tmp_path):
    rid = "0123456789abcdef0123456789abcdef"
    r = client.post("/feedback", json={"request_id": rid, "rating": -1, "comment": "wrong year"})
    assert r.json() == {"status": "recorded"}
    assert json.loads((tmp_path / "feedback.jsonl").read_text())["comment"] == "wrong year"
    assert client.post("/feedback", json={"request_id": rid, "rating": 5}).status_code == 422
    assert client.post("/feedback", json={"request_id": "not-an-id", "rating": 1}).status_code == 422


def test_flood_endpoint_filters_and_validates(client):
    body = client.get("/flood", params={"area": "Idume", "return_period_years": 100,
                                        "scenario": "SSP5-8.5", "year": 2080}).json()
    assert [r["flooded_area_km2"] for r in body["rows"]] == [0.8462] and "Lecce" in body["source"]
    assert client.get("/flood", params={"year": 2100}).status_code == 422
    assert client.get("/flood", params={"return_period_years": 20}).status_code == 422
    assert client.get("/flood", params={"area": "Rome"}).status_code == 422


def test_openapi_documents_the_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/ask", "/feedback", "/flood", "/health", "/livez", "/readyz"} <= set(paths)


def test_missing_key_is_503_without_calling_the_llm(client, fake_claude, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert client.post("/ask", json={"question": "Will Lecce flood?"}).status_code == 503
    assert fake_claude.requests == []


def test_chat_page_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Coastal climate-risk assistant" in r.text and "/feedback" in r.text


def test_rate_limit_per_client(client, fake_claude, monkeypatch):
    from coastal import limits
    monkeypatch.setattr(limits, "RATE_LIMIT_PER_MINUTE", 2)
    fake_claude.replies = [reply([text("a")]), reply([text("b")])]
    codes = [client.post("/ask", json={"question": "Will Lecce flood?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429] and len(fake_claude.requests) == 2


def test_daily_budget_stops_paid_calls(client, fake_claude, monkeypatch):
    from coastal import limits
    monkeypatch.setattr(limits, "DAILY_BUDGET_USD", 0.0001)
    fake_claude.replies = [reply([text("a")], input_tokens=10_000, output_tokens=1_000)]   # ~$0.0015
    assert client.post("/ask", json={"question": "Will Lecce flood?"}).status_code == 200
    assert client.post("/ask", json={"question": "And in 2080?"}).status_code == 503
    assert len(fake_claude.requests) == 1


def test_sliding_window_forgets_old_requests():
    from coastal import limits
    limits.reset()
    assert all(limits.allow_request("ip", now=t) for t in range(limits.RATE_LIMIT_PER_MINUTE))
    assert not limits.allow_request("ip", now=30)
    assert limits.allow_request("ip", now=61)


def test_ask_returns_where_the_time_went(client, fake_claude):
    fake_claude.replies = [reply([tool_use("t1", "flood_metrics", {"area": "Idume", "year": 2080})],
                                 stop_reason="tool_use"),
                           reply([text("0.85 km2 [Lecce flood model].")])]
    r = client.post("/ask", json={"question": "How much of Idume floods in 2080?"})
    body = r.json()
    t = body["timings_ms"]
    assert "tool.flood_metrics" in t and t["total"] == body["latency_ms"]
    parts = sum(v for k, v in t.items() if k != "total")
    assert abs(parts - t["total"]) <= len(t)            # steps + app = total (up to 1 ms rounding each)
    assert "tool.flood_metrics;dur=" in r.headers["server-timing"] and "total;dur=" in r.headers["server-timing"]


def test_liveness_checks_no_dependency(client, monkeypatch):
    from qdrant_client import QdrantClient

    def down(*args, **kwargs):
        raise ConnectionError("qdrant is down")

    monkeypatch.setattr(QdrantClient, "collection_exists", down)
    assert client.get("/livez").json() == {"status": "alive"}
    assert client.get("/health").json()["status"] == "degraded"   # /health reports it; liveness ignores it


def test_readiness_is_503_until_warmed_up_and_retries(client, monkeypatch):
    assert client.get("/readyz").status_code == 200        # WARM_UP=0 in tests: ready at once
    retried = threading.Event()
    monkeypatch.setattr(api, "warm_up", retried.set)
    api._warmed_up.clear()
    try:
        r = client.get("/readyz")
        assert r.status_code == 503 and r.json() == {"ready": False, "warmed_up": False}
        assert retried.wait(timeout=2)                      # the retry runs in a background thread
    finally:
        api._warmed_up.set()


def test_idempotency_key_replays_without_a_second_llm_call(client, fake_claude, tmp_path):
    fake_claude.replies = [reply([text("0.85 km2 [Lecce flood model].")])]
    headers = {"Idempotency-Key": "q-123"}
    first = client.post("/ask", json={"question": "How much of Idume floods?"}, headers=headers)
    again = client.post("/ask", json={"question": "How much of Idume floods?"}, headers=headers)
    assert first.status_code == again.status_code == 200 and again.headers["idempotent-replayed"] == "true"
    assert again.json()["request_id"] == first.json()["request_id"] and len(fake_claude.requests) == 1
    assert len((tmp_path / "requests.jsonl").read_text().splitlines()) == 1
    other = client.post("/ask", json={"question": "A different question?"}, headers=headers)
    assert other.status_code == 422


def test_failed_request_releases_its_key_and_is_logged(client, monkeypatch, tmp_path):
    calls = []

    def flaky(question, model):
        calls.append(question)
        if len(calls) == 1:
            raise _api_error(anthropic.InternalServerError, 500)
        return {"answer": "ok", "steps": [], "llm_calls": 1, "usage": {"input_tokens": 1, "output_tokens": 1}}

    monkeypatch.setattr(agent, "run", flaky)
    headers = {"Idempotency-Key": "q-456"}
    assert client.post("/ask", json={"question": "Will Lecce flood?"}, headers=headers).status_code == 502
    assert client.post("/ask", json={"question": "Will Lecce flood?"}, headers=headers).status_code == 200
    assert json.loads((tmp_path / "errors.jsonl").read_text())["status"] == 502


def test_feedback_with_idempotency_key_is_recorded_once(client, tmp_path):
    body = {"request_id": "0123456789abcdef0123456789abcdef", "rating": 1}
    for _ in range(2):
        assert client.post("/feedback", json=body, headers={"Idempotency-Key": "fb-1"}).status_code == 200
    assert len((tmp_path / "feedback.jsonl").read_text().splitlines()) == 1


def test_answer_reports_retries_and_fallbacks(client, fake_claude):
    fake_claude.replies = [reply([text("a")])]
    body = client.post("/ask", json={"question": "Will Lecce flood?"}).json()
    assert body["retries"] == 0 and body["fallbacks"] == 0
