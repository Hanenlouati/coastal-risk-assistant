import csv

from coastal import flood
from coastal.agent import flood_metrics

COLUMNS = ["sea_level", "return_period_years", "scenario", "vertical_land_movement", "year",
           "flooded_area_km2", "mean_depth_m", "max_depth_m", "volume_million_m3"]


def rows():
    return list(csv.DictReader(flood.CSV.open()))


def test_table_is_complete():
    data = rows()
    assert list(data[0]) == COLUMNS
    assert len(data) == 32   # 2 sea levels x 2 scenarios x 2 land-movement options x 4 years
    keys = {(r["sea_level"], r["scenario"], r["vertical_land_movement"], r["year"]) for r in data}
    assert len(keys) == 32


def test_values_are_physical():
    for r in rows():
        assert float(r["flooded_area_km2"]) >= 0
        assert 0 <= float(r["mean_depth_m"]) <= float(r["max_depth_m"])


def test_all_filters_return_one_row_with_citation_note():
    out = flood_metrics(sea_level="extreme", scenario="SSP5-8.5", vertical_land_movement="with", year=2080)
    data_lines = out.split("\n\n")[-1].splitlines()
    assert data_lines[0] == ",".join(COLUMNS)
    assert len(data_lines) == 2 and "4.392" in data_lines[1]
    assert "[Lecce flood model]" in out


def test_empty_filters_return_everything():
    out = flood_metrics(sea_level="mean", scenario="", year=None)
    assert len(out.split("\n\n")[-1].splitlines()) == 1 + 16


def test_no_match_says_so():
    assert flood_metrics(year=2100).startswith("No rows")


def test_typed_rows_match_the_csv():
    typed = flood.rows()
    assert len(typed) == 32 and typed[0].year == 2020 and isinstance(typed[0].flooded_area_km2, float)
    assert {r.return_period_years for r in typed} == {100, None}


def test_query_filters_typed_rows():
    found = flood.query(scenario="SSP2-4.5", year=2060)
    assert len(found) == 4 and all(r.scenario == "SSP2-4.5" and r.year == 2060 for r in found)
