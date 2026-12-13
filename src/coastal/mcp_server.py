"""MCP server exposing my Lecce flood results, so any MCP client (Claude Desktop, Claude Code, an IDE)
can query them as a tool.

    PYTHONPATH=src uv run python -m coastal.mcp_server            # stdio (clients launch it)
    PYTHONPATH=src uv run python -m coastal.mcp_server --http     # streamable HTTP on :8001/mcp

Claude Code:  claude mcp add lecce-flood -- uv --directory <repo> run python -m coastal.mcp_server
"""
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from coastal import flood, method

server = MCPServer(
    name="lecce-flood",
    instructions=("Storm-flood results for Lecce (Italy) from an attenuated-bathtub model: flooded area, depth and "
                  "volume for the whole coast and 8 areas, by storm return period, SSP scenario and year (2020-2080). "
                  "Cite results as [Lecce flood model]. explain_method gives the model's equations and parameters word "
                  "for word; quote them exactly and cite as [Lecce flood model, method]."),
)


@server.tool(annotations=ToolAnnotations(title="Lecce flood results", readOnlyHint=True, openWorldHint=False))
def flood_metrics(area: flood.Area | None = None, return_period_years: flood.ReturnPeriod | None = None,
                  scenario: flood.Scenario | None = None, year: flood.Year | None = None) -> list[flood.FloodRow]:
    """Storm-flood results for the Lecce coast (Italy): flooded area (km2), mean and max depth (m), volume
    (million m3), for the whole coast or one of 8 areas, by storm return period (10/50/100-year), SSP scenario and
    year. Areas overlap slightly: do not add them up. Leave a filter empty to get all matching rows."""
    return flood.query(area, return_period_years, scenario, year)


@server.tool(annotations=ToolAnnotations(title="Lecce flood model equations", readOnlyHint=True,
                                         openWorldHint=False))
def explain_method(topic: str) -> method.Topic:
    """Equations and parameters of the Lecce flood model, word for word from its repository, with meaning, unit
    and value of each parameter and the file/section to cite. Current method: v2 (absolute water-level
    attenuation). Topics: overview, sea_level, candidate_cells, connectivity, friction, attenuation, k_coefficient,
    sensitivity, scenarios, terrain."""
    found = method.get(topic)
    if found is None:
        raise ValueError(f"unknown topic {topic!r}; available: {', '.join(method.topic_ids())}")
    return found


@server.resource("flood://lecce/method", name="method", mime_type="text/plain")
def method_note() -> str:
    """How the flood results were produced, and how to cite them."""
    return flood.NOTE


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="0.0.0.0", port=8001)
    else:
        server.run()
