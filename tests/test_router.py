"""Model router: easy questions go to the fast model, hard ones to the strong model; off by default."""
import pytest
from conftest import reply, text
from fastapi.testclient import TestClient

from coastal import agent, api, llm, router


@pytest.mark.parametrize("question", [
    "How much land floods at Frigole in a 100-year storm in 2060 under SSP5-8.5?",   # one flood-table lookup
    "What is proactive managed retreat?",
    "Give me a recipe for lasagna.",
])
def test_easy_questions_go_to_the_fast_model(question):
    assert router.route(question, "agent") == (router.EASY_MODEL, "easy")


@pytest.mark.parametrize(("question", "reason"), [
    ("Compare flooding at Frigole and Idume in 2080.", "compare"),
    ("Why does the flooded area grow faster under SSP5-8.5?", "why"),
    ("What is the flood depth at Idume? And how much land floods there?", "2 sub-questions"),
    ("How deep is a 100-year storm at Frigole in 2080, and what does the IPCC project for global sea level?",
     "topics: flood numbers + ipcc science"),
    (" ".join(["word"] * (router.LONG_QUESTION_WORDS + 1)), "long"),
])
def test_hard_questions_go_to_the_strong_model(question, reason):
    model, why = router.route(question, "rag")
    assert model == router.HARD_MODEL and why.startswith("hard:") and reason in why


def test_default_models_are_the_ones_already_in_use():
    assert router.EASY_MODEL == llm.FAST_MODEL and router.HARD_MODEL == llm.STRONG_MODEL


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("WARM_UP", "0")
    monkeypatch.setattr(api, "LOG_DIR", tmp_path)
    from coastal import limits
    limits.reset()
    api._ask_keys.clear()
    with TestClient(api.app) as c:
        yield c


HARD = "Compare the flooded area at Frigole and Idume in a 100-year storm in 2080."


def test_router_off_keeps_the_fixed_model(client, fake_claude, monkeypatch):
    monkeypatch.setattr(api, "ROUTER", False)
    fake_claude.replies = [reply([text("ok")])]
    body = client.post("/ask", json={"question": HARD}).json()
    assert body["model"] == agent.MODEL and body["route_reason"] is None
    assert fake_claude.requests[0]["model"] == agent.MODEL


def test_router_on_sends_hard_questions_to_the_strong_model(client, fake_claude, monkeypatch):
    monkeypatch.setattr(api, "ROUTER", True)
    fake_claude.replies = [reply([text("ok")], input_tokens=1000, output_tokens=100)]
    body = client.post("/ask", json={"question": HARD}).json()
    assert body["model"] == router.HARD_MODEL and body["route_reason"].startswith("hard: compare")
    assert fake_claude.requests[0]["model"] == router.HARD_MODEL          # the call really used it
    assert body["cost_usd"] == pytest.approx((1000 * 2.0 + 100 * 10.0) / 1e6)   # priced as Sonnet


def test_router_on_keeps_easy_questions_on_the_fast_model(client, fake_claude, monkeypatch):
    monkeypatch.setattr(api, "ROUTER", True)
    fake_claude.replies = [reply([text("ok")])]
    body = client.post("/ask", json={"question": "What is proactive managed retreat?"}).json()
    assert body["model"] == router.EASY_MODEL and body["route_reason"] == "easy"
