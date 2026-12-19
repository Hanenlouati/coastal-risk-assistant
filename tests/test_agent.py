"""The agent loop, driven by scripted Claude replies (no API calls, no search indexes)."""
from conftest import block, reply, text, tool_use

from coastal import agent


def test_tool_call_then_answer(fake_claude):
    fake_claude.replies = [
        reply([block("thinking", thinking="", signature="sig"),
               tool_use("t1", "flood_metrics", {"area": "Idume", "return_period_years": 100,
                                                "scenario": "SSP5-8.5", "year": 2080})],
              stop_reason="tool_use"),
        reply([text("About 0.85 km2 at Idume [Lecce flood model].")]),
    ]
    out = agent.run("How much floods in 2080?")
    assert out["answer"] == "About 0.85 km2 at Idume [Lecce flood model]."
    assert out["llm_calls"] == 2 and [s["tool"] for s in out["steps"]] == ["flood_metrics"]
    assert out["usage"] == {"input_tokens": 200, "output_tokens": 40}

    second = fake_claude.requests[1]["messages"]
    assert second[1]["content"][0].type == "thinking"         # assistant turn sent back unchanged
    result = second[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "t1"
    assert "0.8462" in result["content"] and "is_error" not in result


def test_first_request_has_tools_system_prompt_and_auto_choice(fake_claude):
    fake_claude.replies = [reply([text("I only help with coastal climate risk.")])]
    agent.run("Give me a pasta recipe")
    req = fake_claude.requests[0]
    assert {t["name"] for t in req["tools"]} == {"search_ipcc", "search_papers", "flood_metrics", "explain_method", "web_search"}
    assert all("input_schema" in t for t in req["tools"])
    assert req["tool_choice"] == {"type": "auto"} and "Today is" in req["system"][0]["text"]


def test_parallel_tool_calls_go_back_in_one_message(fake_claude, monkeypatch):
    monkeypatch.setitem(agent.FUNCTIONS, "search_ipcc", lambda query: (f"ipcc:{query}", ["c1"]))
    monkeypatch.setitem(agent.FUNCTIONS, "search_papers", lambda query: (f"papers:{query}", ["p1"]))
    fake_claude.replies = [
        reply([tool_use("a", "search_ipcc", {"query": "SLR"}), tool_use("b", "search_papers", {"query": "Lecce"})],
              stop_reason="tool_use"),
        reply([text("done")]),
    ]
    out = agent.run("q")
    results = fake_claude.requests[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]
    assert [s["ids"] for s in out["steps"]] == [["c1"], ["p1"]]


def test_failing_tool_is_reported_as_error_not_crash(fake_claude):
    fake_claude.replies = [
        reply([tool_use("t1", "flood_metrics", {"month": 3})], stop_reason="tool_use"),   # unknown argument
        reply([tool_use("t2", "no_such_tool", {})], stop_reason="tool_use"),
        reply([text("Sorry, I could not get the data.")]),
    ]
    out = agent.run("q")
    for i in (1, 2):
        result = fake_claude.requests[i]["messages"][-1]["content"][0]
        assert result["is_error"] is True and result["content"].startswith("ERROR:")
    assert out["answer"].startswith("Sorry")


def test_web_search_without_key_explains_itself():
    assert agent.web_search("news").startswith("ERROR: web search is not available")


def test_refusal(fake_claude):
    fake_claude.replies = [reply([], stop_reason="refusal")]
    assert agent.run("q")["answer"] == "I can't help with this request."


def test_cut_answer_is_flagged(fake_claude):
    fake_claude.replies = [reply([text("Partial")], stop_reason="max_tokens")]
    assert agent.run("q")["answer"].endswith("[answer cut: output limit reached]")


def test_last_round_forces_an_answer(fake_claude):
    loop = reply([tool_use("t", "flood_metrics", {"year": 2020})], stop_reason="tool_use")
    fake_claude.replies = [loop] * agent.MAX_STEPS + [reply([text("final")])]
    out = agent.run("q")
    assert out["answer"] == "final" and out["llm_calls"] == agent.MAX_STEPS + 1
    assert fake_claude.requests[-1]["tool_choice"] == {"type": "none"}
    assert all(r["tool_choice"] == {"type": "auto"} for r in fake_claude.requests[:-1])


def test_requests_carry_prompt_cache_breakpoints(fake_claude):
    """Tools + system get a breakpoint (shared by every question), the history gets the top-level one; the
    system bytes are the same on every round, otherwise each round would miss the cache."""
    from types import SimpleNamespace
    cached = SimpleNamespace(input_tokens=50, output_tokens=20, cache_creation_input_tokens=0,
                             cache_read_input_tokens=2000)
    fake_claude.replies = [
        reply([tool_use("t1", "flood_metrics", {"area": "Idume"})], stop_reason="tool_use"),
        SimpleNamespace(content=[text("ok")], stop_reason="end_turn", usage=cached),
    ]
    out = agent.run("How much floods at Idume?")
    first, second = fake_claude.requests
    for req in (first, second):
        assert req["cache_control"] == {"type": "ephemeral"}
        assert req["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert first["system"] == second["system"] and first["tools"] == second["tools"]
    assert out["usage"] == {"input_tokens": 150, "output_tokens": 40, "cache_read_input_tokens": 2000}
