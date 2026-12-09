"""Per-area flood results from my coastal-flooding v2 rasters (extreme sea level, k = 0.005).

For each of the 24 extreme-sea-level runs (SSP2-4.5 / SSP5-8.5, 10 / 50 / 100-year return level,
2020-2080) it reads the v2 attenuated depth raster and computes, for each coastal sector and for the whole
domain: flooded area, mean and max depth, volume. Same definition as coastal-flooding/v2_attenuation:
a cell is flooded when its depth is not NaN; 1 m cells, so area = cells x 1 m2.

Inputs stay outside the repo (rasters: my results folder; sector polygons: internal files, not published).
Only the aggregated table is written: data/public/lecce_flood_by_area.csv

    uv run python scripts/build_flood_by_area.py <raster_dir> <sector_dir>
Needs the GDAL command-line tools (gdal_rasterize, gdal_translate).
"""
import csv
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public" / "lecce_flood_by_area.csv"
WHOLE = "Lecce coast (whole domain)"
NAME = re.compile(r"_SSP(\d)(\d)(\d)_rl(\d+)yr_(\d{4})_attenuated_depth\.tif$")


def grid(tif: Path) -> tuple[list[str], tuple[int, int]]:
    """gdal_rasterize options that reproduce the raster's grid, and its (rows, cols)."""
    info = subprocess.run(["gdalinfo", str(tif)], capture_output=True, text=True, check=True).stdout
    cols, rows = map(int, re.search(r"Size is (\d+), (\d+)", info).groups())
    x0, y0 = map(float, re.search(r"Origin = \(([-\d.]+),([-\d.]+)\)", info).groups())
    dx, dy = map(float, re.search(r"Pixel Size = \(([-\d.]+),([-\d.]+)\)", info).groups())
    extent = [x0, y0 + dy * rows, x0 + dx * cols, y0]
    return ["-te", *map(str, extent), "-ts", str(cols), str(rows)], (rows, cols)


def read(path: Path, dtype: str, shape: tuple[int, int], tmp: Path) -> np.ndarray:
    raw = tmp / "band.bin"
    subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-ot", dtype, str(path), str(raw)], check=True)
    return np.fromfile(raw, dtype={"Float32": np.float32, "Byte": np.uint8}[dtype]).reshape(shape)


def sector_masks(sector_dir: Path, opts: list[str], shape, tmp: Path) -> dict[str, np.ndarray]:
    masks = {}
    for shp in sorted(sector_dir.glob("*.shp")):
        label = subprocess.run(["ogrinfo", "-q", "-geom=NO", str(shp), shp.stem], capture_output=True, text=True,
                               check=True).stdout
        name = re.search(r"label \(String\) = (.+)", label).group(1).strip()
        tif = tmp / f"{shp.stem}.tif"
        subprocess.run(["gdal_rasterize", "-q", "-burn", "1", "-ot", "Byte", "-init", "0", *opts,
                        str(shp), str(tif)], check=True)
        masks[name] = read(tif, "Byte", shape, tmp).astype(bool)
    return masks


def stats(depth: np.ndarray) -> dict:
    d = depth[~np.isnan(depth)]
    if d.size == 0:
        return {"flooded_area_km2": 0.0, "mean_depth_m": 0.0, "max_depth_m": 0.0, "volume_million_m3": 0.0}
    return {"flooded_area_km2": round(d.size / 1e6, 4), "mean_depth_m": round(float(d.mean()), 3),
            "max_depth_m": round(float(d.max()), 2), "volume_million_m3": round(float(d.sum()) / 1e6, 4)}


def main(raster_dir: Path, sector_dir: Path) -> None:
    tifs = sorted(raster_dir.rglob("*_attenuated_depth.tif"))
    assert len(tifs) == 24, f"expected 24 v2 runs, found {len(tifs)}"
    rows = []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        opts, shape = grid(tifs[0])
        masks = sector_masks(sector_dir, opts, shape, tmp)
        overlap = sum(masks.values()) > 1
        print(f"{len(masks)} sectors; cells in more than one sector: {int(overlap.sum())}")
        for tif in tifs:
            a, b, c, rl, year = NAME.search(tif.name).groups()
            depth = read(tif, "Float32", shape, tmp)
            meta = {"sea_level": "extreme", "return_period_years": int(rl), "scenario": f"SSP{a}-{b}.{c}",
                    "vertical_land_movement": "with", "year": int(year)}
            rows.append({"area": WHOLE, **meta, **stats(depth)})
            for name, m in masks.items():
                rows.append({"area": name, **meta, **stats(np.where(m, depth, np.nan))})
            whole = rows[-len(masks) - 1]
            print(f"{meta['scenario']} rl{rl} {year}: {whole['flooded_area_km2']:.2f} km2, "
                  f"{whole['mean_depth_m']:.2f} m")
    rows.sort(key=lambda r: (r["scenario"], r["return_period_years"], r["year"], r["area"] != WHOLE))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
