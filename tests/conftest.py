"""Shared fixtures. No test calls a real API: Claude is replaced by scripted fake responses."""
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-real")   # the SDK client needs some key to start
os.environ.pop("TAVILY_API_KEY", None)


def block(type_, **fields):
    return SimpleNamespace(type=type_, **fields)


def reply(content, stop_reason="end_turn", input_tokens=100, output_tokens=20):
    """A fake Claude response with the attributes our code reads."""
    return SimpleNamespace(content=content, stop_reason=stop_reason,
                           usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens))


def text(t):
    return block("text", text=t)


def tool_use(id_, name, input_):
    return block("tool_use", id=id_, name=name, input=input_)


@pytest.fixture
def fake_claude(monkeypatch):
    """Replace coastal.llm.create with a script of replies; records every request it receives."""
    from coastal import llm

    class Fake:
        def __init__(self):
            self.replies, self.requests = [], []

        def __call__(self, model, **params):
            self.requests.append({"model": model, **params})
            return self.replies.pop(0)

    fake = Fake()
    monkeypatch.setattr(llm, "create", fake)
    return fake
