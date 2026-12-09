"""The same agent built with LangChain (create_agent, LangGraph runtime) instead of the hand-written loop.

Same model, system prompt, tools and step limit as coastal/agent.py, so the two can be compared on the same
questions (scripts/compare_agents.py). Search tools return their chunk ids as LangChain artifacts, so the
evaluation can check which sources were retrieved, exactly as for the hand-written agent.

    PYTHONPATH=src uv run python -m coastal.agent_langchain "How deep does Idume flood in 2080?"
"""
import sys
from datetime import date

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool

from coastal import agent


def _tool(name: str) -> StructuredTool:
    spec = next(t for t in agent.TOOLS if t["name"] == name)
    func = agent.FUNCTIONS[name]

    def run(**kwargs):
        out = func(**kwargs)
        return out if isinstance(out, tuple) else (out, [])      # (text for the model, chunk ids)

    return StructuredTool.from_function(func=run, name=name, description=spec["description"],
                                        args_schema=spec["input_schema"], response_format="content_and_artifact",
                                        handle_tool_error=lambda e: f"ERROR: {type(e).__name__}: {e}")


def build(model: str = agent.MODEL):
    llm = ChatAnthropic(model=model, max_tokens=agent.MAX_TOKENS)
    return create_agent(llm, tools=[_tool(t["name"]) for t in agent.TOOLS],
                        system_prompt=agent.SYSTEM.format(today=date.today().isoformat()))


def run(question: str, model: str = agent.MODEL) -> dict:
    """Same output shape as coastal.agent.run: {"answer", "steps", "llm_calls", "usage"}."""
    state = build(model).invoke({"messages": [{"role": "user", "content": question}]},
                                config={"recursion_limit": 2 * agent.MAX_STEPS + 2})
    messages = state["messages"]
    calls = {c["id"]: c for m in messages if isinstance(m, AIMessage) for c in m.tool_calls}
    steps = []
    for m in messages:
        if isinstance(m, ToolMessage):
            args = calls.get(m.tool_call_id, {}).get("args", {})
            steps.append({"tool": m.name, "query": args.get("query", str(args)), "result": m.content,
                          "ids": list(m.artifact or [])})
    ai = [m for m in messages if isinstance(m, AIMessage)]
    usage = {"input_tokens": sum((m.usage_metadata or {}).get("input_tokens", 0) for m in ai),
             "output_tokens": sum((m.usage_metadata or {}).get("output_tokens", 0) for m in ai)}
    return {"answer": ai[-1].text.strip() if ai else "", "steps": steps, "llm_calls": len(ai), "usage": usage}


if __name__ == "__main__":
    out = run(" ".join(sys.argv[1:]) or "How deep does Idume flood in a 100-year storm in 2080 under SSP5-8.5?")
    print(out["answer"], "\n", [s["tool"] for s in out["steps"]], out["usage"])
