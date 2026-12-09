import csv

from coastal import flood
from coastal.agent import flood_metrics

AREAS = ["Lecce coast (whole domain)", "Torre Rinalda", "Spiaggiabella", "Idume", "Torre Chianca",
         "Zona Montegrappa", "Acquatina N", "Acquatina S", "Frigole"]
COLUMNS = ["area", "sea_level", "return_period_years", "scenario", "vertical_land_movement", "year",
           "flooded_area_km2", "mean_depth_m", "max_depth_m", "volume_million_m3"]


def rows():
    return list(csv.DictReader(flood.CSV.open()))


def test_table_is_complete():
    data = rows()
    assert list(data[0]) == COLUMNS
    assert len(data) == 9 * 24   # 9 areas x (2 scenarios x 3 return periods x 4 years)
    keys = {(r["area"], r["return_period_years"], r["scenario"], r["year"]) for r in data}
    assert len(keys) == len(data) and {r["area"] for r in data} == set(AREAS)
    assert {r["sea_level"] for r in data} == {"extreme"}   # storms only, no mean sea level


def test_values_are_physical():
    for r in rows():
        assert float(r["flooded_area_km2"]) >= 0
        assert 0 <= float(r["mean_depth_m"]) <= float(r["max_depth_m"])


def test_area_grows_with_storm_size():
    for area in AREAS:
        for scenario in ("SSP2-4.5", "SSP5-8.5"):
            for year in (2020, 2040, 2060, 2080):
                sizes = [flood.query(area, rp, scenario, year)[0].flooded_area_km2 for rp in (10, 50, 100)]
                assert sizes == sorted(sizes), (area, scenario, year)


def test_one_row_with_citation_note():
    out = flood_metrics(area="Idume", return_period_years=100, scenario="SSP5-8.5", year=2080)
    data_lines = out.split("\n\n")[-1].splitlines()
    assert data_lines[0].startswith("area,return_period_years,scenario,year")   # constant columns left out
    assert data_lines[1] == "Idume,100,SSP5-8.5,2080,0.8462,0.411,0.98,0.348"
    assert "[Lecce flood model]" in out and "never add areas up" in out


def test_empty_filters_return_everything():
    out = flood_metrics(area="", scenario=None, year=2060)
    assert len(out.split("\n\n")[-1].splitlines()) == 1 + 9 * 2 * 3


def test_no_match_says_so():
    assert flood_metrics(year=2100).startswith("No rows")


def test_typed_rows():
    whole = flood.query(area=flood.WHOLE, return_period_years=100, scenario="SSP5-8.5", year=2080)
    assert len(whole) == 1 and whole[0].flooded_area_km2 == 3.932 and whole[0].year == 2080
