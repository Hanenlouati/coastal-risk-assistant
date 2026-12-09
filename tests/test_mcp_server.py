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
    assert [t.name for t in tools] == ["flood_metrics"]
    tool = tools[0]
    assert tool.annotations.read_only_hint is True and tool.output_schema
    assert set(tool.input_schema["properties"]) == {"sea_level", "scenario", "vertical_land_movement", "year"}


def test_tool_returns_structured_rows():
    result = call(lambda c: c.call_tool("flood_metrics", {"sea_level": "extreme", "scenario": "SSP5-8.5",
                                                         "vertical_land_movement": "with", "year": 2080}))
    assert not result.is_error
    assert result.structured_content["result"][0]["flooded_area_km2"] == 4.392


def test_invalid_year_is_an_error_result():
    assert call(lambda c: c.call_tool("flood_metrics", {"year": 2100})).is_error


def test_method_resource():
    contents = call(lambda c: c.read_resource("flood://lecce/method")).contents
    assert "[Lecce flood model]" in contents[0].text
