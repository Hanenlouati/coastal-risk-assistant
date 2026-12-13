"""The LangChain agent exposes the same tools, with the same schemas, as the hand-written one (no API calls)."""
from langchain_core.messages import ToolMessage

from coastal import agent, agent_langchain


def test_same_tools_and_schemas():
    tools = {t["name"]: agent_langchain._tool(t["name"]) for t in agent.TOOLS}
    assert set(tools) == {"search_ipcc", "search_papers", "flood_metrics", "explain_method", "web_search"}
    for spec in agent.TOOLS:
        assert tools[spec["name"]].args_schema == spec["input_schema"]


def test_tool_returns_text_and_artifact(monkeypatch):
    monkeypatch.setitem(agent.FUNCTIONS, "search_ipcc", lambda query: (f"passages for {query}", ["c1", "c2"]))
    msg = agent_langchain._tool("search_ipcc").invoke(
        {"type": "tool_call", "id": "t1", "name": "search_ipcc", "args": {"query": "SLR"}})
    assert isinstance(msg, ToolMessage)
    assert msg.content == "passages for SLR" and msg.artifact == ["c1", "c2"]


def test_flood_tool_through_langchain():
    msg = agent_langchain._tool("flood_metrics").invoke(
        {"type": "tool_call", "id": "t2", "name": "flood_metrics",
         "args": {"area": "Idume", "return_period_years": 100, "scenario": "SSP5-8.5", "year": 2080}})
    assert "Idume,100,SSP5-8.5,2080,0.8462" in msg.content and msg.artifact == []
