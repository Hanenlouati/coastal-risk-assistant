"""My Lecce coastal-flooding results as a typed, filterable table.

One source of truth for three consumers: the agent's flood_metrics tool, the FastAPI /flood endpoint
and the MCP server (coastal/mcp_server.py).
"""
import csv
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CSV = Path(__file__).resolve().parents[2] / "data" / "public" / "lecce_flood_results.csv"

NOTE = """Source: my coastal-flooding model of the Lecce coast (github.com/Hanenlouati/coastal-flooding, v1).
Cite as [Lecce flood model]. Enhanced bathtub on a 1 m terrain model: only cells connected to the sea flood,
and depth is reduced by terrain friction (slope x land-cover roughness). Sea levels: AdriaClimPlus projections
(mean sea level; 100-year extreme sea level with storm surge and waves). Coast from Torre Rinalda to Frigole;
hot spots: Idume and the Acquatina lagoon. Projections stop at 2080."""

SeaLevel = Literal["extreme", "mean"]
Scenario = Literal["SSP2-4.5", "SSP5-8.5"]
LandMovement = Literal["with", "without"]
Year = Literal[2020, 2040, 2060, 2080]


class FloodRow(BaseModel):
    sea_level: SeaLevel = Field(description="extreme = 100-year storm event; mean = permanent sea-level rise")
    return_period_years: int | None = Field(description="100 for the extreme sea level, empty for mean sea level")
    scenario: Scenario
    vertical_land_movement: LandMovement = Field(description="with = includes land subsidence")
    year: Year
    flooded_area_km2: float
    mean_depth_m: float
    max_depth_m: float
    volume_million_m3: float

    @field_validator("year", mode="before")
    @classmethod
    def _year_from_text(cls, v):   # the CSV gives "2020"; Literal[2020, ...] does not coerce text
        return int(v) if isinstance(v, str) and v.isdigit() else v


@cache
def rows() -> tuple[FloodRow, ...]:
    with CSV.open() as f:
        return tuple(FloodRow(**{k: (v or None) for k, v in r.items()}) for r in csv.DictReader(f))


def query(sea_level: SeaLevel | None = None, scenario: Scenario | None = None,
          vertical_land_movement: LandMovement | None = None, year: Year | None = None) -> list[FloodRow]:
    """Rows matching every given filter; a filter left empty matches everything."""
    wanted = {"sea_level": sea_level, "scenario": scenario,
              "vertical_land_movement": vertical_land_movement, "year": year}
    return [r for r in rows()
            if all(v in (None, "") or str(getattr(r, k)) == str(v) for k, v in wanted.items())]


def as_text(found: list[FloodRow]) -> str:
    """CSV text plus the source note: what the LLM reads."""
    if not found:
        return "No rows for these filters. " + NOTE
    cols = list(FloodRow.model_fields)
    lines = [",".join(cols)] + [",".join("" if getattr(r, c) is None else str(getattr(r, c)) for c in cols)
                                for r in found]
    return NOTE + "\n\n" + "\n".join(lines)
