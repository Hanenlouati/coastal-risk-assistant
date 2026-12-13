"""explain_method: the flood model's equations, word for word from data/public/flood_method.json (no API calls)."""
import json

from conftest import reply, text, tool_use
from langchain_core.messages import ToolMessage

from coastal import agent, agent_langchain, method

TOPICS = ["overview", "sea_level", "candidate_cells", "connectivity", "friction", "attenuation", "k_coefficient",
          "sensitivity", "scenarios", "terrain"]


def test_file_is_valid_and_every_topic_cites_a_source():
    raw = json.loads(method.JSON.read_text())
    assert [t["id"] for t in raw["topics"]] == TOPICS == method.topic_ids()
    for t in method.method().topics:
        assert t.sources and all(s.file and s.section for s in t.sources), t.id
        assert all(e.plain and e.latex for e in t.equations), t.id


def test_v2_is_the_method_and_v1_only_formulas_are_left_out():
    for t in method.method().topics:
        assert t.version.startswith("v2"), t.id
    everything = "\n".join(agent.explain_method(t) for t in TOPICS)
    assert "slope_norm" not in everything and "P95(cost)" not in everything     # v1 friction and damping
    assert "[v2, same step as v1]" in agent.explain_method("candidate_cells")


def test_key_values_match_the_flood_model_repository():
    params = {p.symbol: p.value for t in method.method().topics for p in t.parameters}
    assert params["k"] == "0.005"
    assert params["DEFAULT_N"] == "0.05" and params["alpha (ALPHA)"] == "1.0"
    assert params["k grid"] == "0, 0.001, 0.002, 0.003, 0.005, 0.01, 0.03, 0.1"
    assert params["alpha grid"] == "0, 1, 2, 5, 10"
    assert params["resolution"] == "1" and params["datum correction"] == "+0.367"
    plain = {e.name: e.plain for t in method.method().topics for e in t.equations}
    assert plain["attenuated water level"] == "WL = WL0 - k x D_f"
    assert plain["cost per cell"] == "cost = n x (1 + alpha x S)"
    assert plain["run count"].endswith("= 82")


def test_tool_quotes_equations_values_and_source():
    out = agent.explain_method("attenuation")
    assert "WL = WL0 - k x D_f" in out and "WL = WL_0 - k\\,D_f" in out
    assert "depth = WL - max(z, 0) where WL > z" in out
    assert "= 0.005" in out and "[Lecce flood model, method]" in out
    assert "v2_attenuation/README.md § Equations" in out and "commit 50f8d78" in out


def test_unknown_topic_lists_the_topics():
    out = agent.explain_method("manning table")
    assert out.startswith("Unknown topic 'manning table'")
    assert all(f"- {t}:" in out for t in TOPICS)


def test_topic_is_case_and_space_tolerant():
    assert agent.explain_method(" K_Coefficient ").startswith("The attenuation coefficient k")


def test_tool_schema_and_system_prompt():
    spec = next(t for t in agent.TOOLS if t["name"] == "explain_method")
    assert spec["input_schema"]["required"] == ["topic"]
    assert spec["input_schema"]["properties"]["topic"]["enum"] == TOPICS
    prompt = agent.system_prompt()
    assert "explain_method" in prompt and "k_coefficient" in prompt and "{" not in prompt


def test_agent_uses_the_tool_for_a_method_question(fake_claude):
    fake_claude.replies = [
        reply([tool_use("m1", "explain_method", {"topic": "k_coefficient"})], stop_reason="tool_use"),
        reply([text("k = 0.005 [Lecce flood model, method].")]),
    ]
    out = agent.run("What value of k does the flood model use?")
    assert [s["tool"] for s in out["steps"]] == ["explain_method"]
    assert out["answer"] == "k = 0.005 [Lecce flood model, method]."
    result = fake_claude.requests[1]["messages"][-1]["content"][0]
    assert result["tool_use_id"] == "m1" and "k = 0.005 was chosen after the sensitivity test" in result["content"]
    assert "explain_method" in {t["name"] for t in fake_claude.requests[0]["tools"]}


def test_same_tool_through_langchain():
    msg = agent_langchain._tool("explain_method").invoke(
        {"type": "tool_call", "id": "t3", "name": "explain_method", "args": {"topic": "friction"}})
    assert isinstance(msg, ToolMessage)
    assert "cost = n x (1 + alpha x S)" in msg.content and msg.artifact == []


def test_eval_set_method_answers_are_in_the_tool_output():
    import csv
    from pathlib import Path
    rows = [r for r in csv.DictReader((Path(__file__).resolve().parents[1] / "data/eval/agent_eval_set.csv").open())
            if r["group"] == "method"]
    assert len(rows) == 6 and {r["split"] for r in rows} == {"validation", "test"}
    everything = "\n".join(agent.explain_method(t) for t in TOPICS)
    for r in rows:
        assert r["expected"] in everything, r["question"]
