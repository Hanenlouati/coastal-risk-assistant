"""Build the public flood-results table from my coastal-flooding v1 run statistics.

Source: coastal_flood_stats.txt (one line per GeoTIFF, computed from the final v1 results;
the same numbers as the published tables in github.com/Hanenlouati/coastal-flooding).
Output: data/public/lecce_flood_results.csv (32 rows).

    PYTHONPATH=src uv run python scripts/build_flood_table.py [path/to/coastal_flood_stats.txt]
"""
import csv
import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Documents" / "coastal_flood_stats.txt"
OUT = Path(__file__).resolve().parents[1] / "data" / "public" / "lecce_flood_results.csv"

LINE = re.compile(
    r"FULL_base_(?P<level>esl|msl)_(?P<vlm>VLM_)?tsl_corr36_7cm_(?P<ssp>ssp\d+)_(?:rl(?P<rl>\d+)yr_)?"
    r"(?P<year>\d{4})_advanced_depth_cost\.tif\s+"
    r"(?P<area>[\d.]+) km2\s+(?P<mean>[\d.]+) m mean\s+(?P<max>[\d.]+) max\s+(?P<vol>[\d.]+) Mm3",
    re.IGNORECASE,
)

FIELDS = ["sea_level", "return_period_years", "scenario", "vertical_land_movement", "year",
          "flooded_area_km2", "mean_depth_m", "max_depth_m", "volume_million_m3"]


def parse(text: str) -> list[dict]:
    rows = []
    for n, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        m = LINE.fullmatch(line.strip())
        if not m:
            raise ValueError(f"line {n} not understood: {line!r}")
        ssp = m["ssp"].lower()
        rows.append({
            "sea_level": "extreme" if m["level"].lower() == "esl" else "mean",
            "return_period_years": int(m["rl"]) if m["rl"] else "",
            "scenario": f"SSP{ssp[3]}-{ssp[4]}.{ssp[5]}",
            "vertical_land_movement": "with" if m["vlm"] else "without",
            "year": int(m["year"]),
            "flooded_area_km2": float(m["area"]),
            "mean_depth_m": float(m["mean"]),
            "max_depth_m": float(m["max"]),
            "volume_million_m3": float(m["vol"]),
        })
    return rows


def main() -> None:
    rows = parse(SRC.read_text())
    keys = {(r["sea_level"], r["scenario"], r["vertical_land_movement"], r["year"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate scenario rows")
    rows.sort(key=lambda r: (r["sea_level"], r["scenario"], r["vertical_land_movement"], r["year"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
