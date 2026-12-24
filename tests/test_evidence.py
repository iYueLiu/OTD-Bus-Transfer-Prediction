"""The manuscript's landmark results are regression fixtures."""

from pathlib import Path
import csv, json
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results/tables" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_population():
    samples = rows("table01_samples")
    assert sum(int(r["main"]) for r in samples) == 3942562
    assert sum(int(r["test"]) for r in samples) == 1294233
    for row in samples:
        assert int(row["main"]) == int(row["pool"]) + int(row["test"])


def test_bundle():
    js = (ROOT / "docs/data/series.js").read_text(encoding="utf8")
    data = json.loads(js.removeprefix("window.OTD=").strip().removesuffix(";"))["cities"]
    for name, key, cols in [
        ("fig05_distance", "length", "length_km observed_km observed_out"),
        ("fig06_radial", "radial", "t discrepancy gain_change predicted_change"),
        ("fig07_mixes", "mixes", "path_magnitude discrepancy plus_change minus_change"),
        ("fig09_updates", "updates", "n U3 U3_sd U3_wins G23 G23_sd G23_win_share"),
    ]:
        records = rows(name)
        for city, d in data.items():
            saved = [[float(r[k]) for k in cols.split()] for r in records if r["city"] == city]
            np.testing.assert_array_equal(saved, d[key])
    for city, turn in zip(("xian", "santiago", "salvador"), (84, 97, 272)):
        u = data[city]["updates"]
        assert len(u) == 5001 and data[city]["turn"] == turn
        assert u[25][1] < 0 and u[500][3] == 50
        assert u[turn - 1][1] <= 0 and all(r[1] > 0 for r in u[turn:])
    assert data["salvador"]["updates"][100][1] == pytest.approx(-0.03639, abs=5e-6)
    assert data["santiago"]["mixes"][-1][1] == pytest.approx(0.27453, abs=5e-6)


def test_week_vs_sample():
    week = rows("table03_bearing")
    assert [round(float(r["G23"]), 5) for r in week] == [0.09081, 0.64371, 0.26293]
    study = [r for r in rows("fig09_updates") if r["n"] == "0"]
    assert [round(float(r["G23"]), 5) for r in study] == [0.06949, 0.65199, 0.26192]
