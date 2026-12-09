"""MCP server exposing my Lecce flood results, so any MCP client (Claude Desktop, Claude Code, an IDE)
can query them as a tool.

    PYTHONPATH=src uv run python -m coastal.mcp_server            # stdio (clients launch it)
    PYTHONPATH=src uv run python -m coastal.mcp_server --http     # streamable HTTP on :8001/mcp

Claude Code:  claude mcp add lecce-flood -- uv --directory <repo> run python -m coastal.mcp_server
"""
import sys

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from coastal import flood

server = MCPServer(
    name="lecce-flood",
    instructions=("Coastal-flood results for Lecce (Italy) from an enhanced-bathtub model: flooded area, depth and "
                  "volume by sea level, SSP scenario, land subsidence and year (2020-2080). "
                  "Cite results as [Lecce flood model]."),
)


@server.tool(annotations=ToolAnnotations(title="Lecce flood results", readOnlyHint=True, openWorldHint=False))
def flood_metrics(sea_level: flood.SeaLevel | None = None, scenario: flood.Scenario | None = None,
                  vertical_land_movement: flood.LandMovement | None = None,
                  year: flood.Year | None = None) -> list[flood.FloodRow]:
    """Flood results for the Lecce coast: flooded area (km2), mean and max depth (m), volume (million m3).
    extreme = 100-year storm event, mean = permanent sea-level rise; vertical_land_movement 'with' includes
    land subsidence. Leave a filter empty to get all matching rows."""
    return flood.query(sea_level, scenario, vertical_land_movement, year)


@server.resource("flood://lecce/method", name="method", mime_type="text/plain")
def method() -> str:
    """How the flood results were produced, and how to cite them."""
    return flood.NOTE


if __name__ == "__main__":
    if "--http" in sys.argv:
        server.run(transport="streamable-http", host="0.0.0.0", port=8001)
    else:
        server.run()
