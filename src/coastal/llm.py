"""Claude client shared by the agent, the RAG answer step and the re-ranker.

Models (override in .env):
- FAST_MODEL   claude-haiku-5-5   ($0.10 / $0.50 per 1M input / output tokens): agent, answers, re-ranking
- STRONG_MODEL claude-sonnet-5-5  ($2 / $10): LLM judge and the "strong" side of the cheap-vs-strong test

The key is read from ANTHROPIC_API_KEY in .env (never committed). For Claude Sonnet 5.5 the request opts into
server-side fallbacks: if a safety classifier declines the request, the API retries it on a substitute model.
Claude Haiku 5.5 has no server-side fallback, so callers must check for stop_reason == "refusal".
"""
import os

import anthropic
from dotenv import load_dotenv

load_dotenv()

from coastal import tracing  # noqa: E402  (reads the Langfuse keys loaded above)

FAST_MODEL = os.getenv("FAST_MODEL", "claude-haiku-5-5")
STRONG_MODEL = os.getenv("STRONG_MODEL", "claude-sonnet-5-5")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5"}

# USD per 1M tokens (input, output). Used to report the cost of every request.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0)}

_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


@tracing.traced("claude", as_type="generation")
def create(model: str, **params):
    """messages.create, with server-side fallbacks switched on where the model supports them; traced in Langfuse."""
    with tracing.step("llm"):   # time spent waiting on Claude
        if model in FALLBACK_MODELS:
            response = client().beta.messages.create(model=model, betas=[FALLBACK_BETA], fallbacks="default",
                                                     **params)
        else:
            response = client().messages.create(model=model, **params)
    usage = usage_of(response)
    tracing.generation(getattr(response, "model", model), usage, cost_usd(model, usage), text_of(response),
                       response.stop_reason)
    return response


def text_of(response) -> str:
    """The text of a response (thinking and tool blocks are skipped)."""
    return "".join(b.text for b in response.content if b.type == "text").strip()


def usage_of(response) -> dict:
    u = response.usage
    return {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens}


def cost_usd(model: str, usage: dict) -> float | None:
    """Price of the given token usage; None for a model without a known price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return round((usage["input_tokens"] * price_in + usage["output_tokens"] * price_out) / 1e6, 6)
