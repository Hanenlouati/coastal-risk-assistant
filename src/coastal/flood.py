"""My Lecce coastal-flooding results (v2 model) as a typed, filterable table.

One source of truth for three consumers: the agent's flood_metrics tool, the FastAPI /flood endpoint
and the MCP server (coastal/mcp_server.py). Built by scripts/build_flood_by_area.py from the v2 rasters.
"""
import csv
from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CSV = Path(__file__).resolve().parents[2] / "data" / "public" / "lecce_flood_by_area.csv"
WHOLE = "Lecce coast (whole domain)"

NOTE = f"""Source: my coastal-flooding model of the Lecce coast, v2 (github.com/Hanenlouati/coastal-flooding).
Cite as [Lecce flood model]. Connected bathtub on a 1 m terrain model with absolute attenuation: the water level
drops by k x friction distance from the shore (k = 0.005, Manning roughness by land cover). Extreme sea levels only
(10-, 50- and 100-year return levels, storm surge and waves; AdriaClimPlus projections, SSP2-4.5 and SSP5-8.5,
2020-2080), +0.367 m datum correction, vertical land movement included. Areas, north to south: Torre Rinalda,
Spiaggiabella, Idume, Torre Chianca, Zona Montegrappa, Acquatina N, Acquatina S, Frigole. Neighbouring areas
overlap slightly: never add areas up; use "{WHOLE}" for the whole coast. Projections stop at 2080."""

Area = Literal["Lecce coast (whole domain)", "Torre Rinalda", "Spiaggiabella", "Idume", "Torre Chianca",
               "Zona Montegrappa", "Acquatina N", "Acquatina S", "Frigole"]
ReturnPeriod = Literal[10, 50, 100]
Scenario = Literal["SSP2-4.5", "SSP5-8.5"]
Year = Literal[2020, 2040, 2060, 2080]


class FloodRow(BaseModel):
    area: Area
    sea_level: Literal["extreme"] = "extreme"
    return_period_years: ReturnPeriod = Field(description="storm return level: 10-, 50- or 100-year event")
    scenario: Scenario
    vertical_land_movement: Literal["with"] = Field("with", description="land subsidence included")
    year: Year
    flooded_area_km2: float
    mean_depth_m: float
    max_depth_m: float
    volume_million_m3: float

    @field_validator("return_period_years", "year", mode="before")
    @classmethod
    def _int_from_text(cls, v):   # the CSV gives "2020"; Literal[2020, ...] does not coerce text
        return int(v) if isinstance(v, str) and v.isdigit() else v


@cache
def rows() -> tuple[FloodRow, ...]:
    with CSV.open() as f:
        return tuple(FloodRow(**r) for r in csv.DictReader(f))


def query(area: Area | None = None, return_period_years: ReturnPeriod | None = None,
          scenario: Scenario | None = None, year: Year | None = None) -> list[FloodRow]:
    """Rows matching every given filter; a filter left empty matches everything."""
    wanted = {"area": area, "return_period_years": return_period_years, "scenario": scenario, "year": year}
    return [r for r in rows()
            if all(v in (None, "") or str(getattr(r, k)) == str(v) for k, v in wanted.items())]


def as_text(found: list[FloodRow]) -> str:
    """CSV text plus the source note: what the LLM reads (constant columns left out)."""
    if not found:
        return "No rows for these filters. " + NOTE
    cols = [c for c in FloodRow.model_fields if c not in ("sea_level", "vertical_land_movement")]
    lines = [",".join(cols)] + [",".join(str(getattr(r, c)) for c in cols) for r in found]
    return NOTE + "\n\n" + "\n".join(lines)
