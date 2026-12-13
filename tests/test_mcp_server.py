"""The MCP server, called through the official MCP client (in-process, no subprocess)."""
import anyio
from mcp import Client

from coastal.mcp_server import server


def call(fn):
    async def main():
        async with Client(server) as c:
            return await fn(c)
    return anyio.run(main)


def test_tool_is_listed_read_only_with_typed_inputs():
    tools = call(lambda c: c.list_tools()).tools
    assert [t.name for t in tools] == ["flood_metrics", "explain_method"]
    tool = tools[0]
    assert tool.annotations.read_only_hint is True and tool.output_schema
    assert set(tool.input_schema["properties"]) == {"area", "return_period_years", "scenario", "year"}


def test_tool_returns_structured_rows():
    result = call(lambda c: c.call_tool("flood_metrics", {"area": "Idume", "return_period_years": 100,
                                                         "scenario": "SSP5-8.5", "year": 2080}))
    assert not result.is_error
    assert result.structured_content["result"][0]["flooded_area_km2"] == 0.8462


def test_invalid_inputs_are_error_results():
    assert call(lambda c: c.call_tool("flood_metrics", {"year": 2100})).is_error
    assert call(lambda c: c.call_tool("flood_metrics", {"area": "Rome"})).is_error


def test_method_resource():
    contents = call(lambda c: c.read_resource("flood://lecce/method")).contents
    assert "[Lecce flood model]" in contents[0].text


def test_method_tool_returns_the_exact_equations():
    result = call(lambda c: c.call_tool("explain_method", {"topic": "attenuation_v2"}))
    assert not result.is_error
    eqs = {e["name"]: e["plain"] for e in result.structured_content["equations"]}
    assert eqs["attenuated water level"] == "WL = WL0 - k x D_f"
    assert call(lambda c: c.call_tool("explain_method", {"topic": "manning table"})).is_error
