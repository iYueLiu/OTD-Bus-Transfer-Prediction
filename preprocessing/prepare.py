"""Create private daily OTD arrays from one locally obtained release at a time."""

import argparse
from zipfile import ZipFile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from pyproj import Transformer
from . import dtpm, sunt
from .contract import save_day, save_coordinates


def santiago(journeys, stages, folder, days=None):
    conf = SimpleNamespace(settings=dict(mode="BUS", source_coordinate_system="WGS84 UTM metres"))
    with ZipFile(journeys) as j, ZipFile(stages) as s:
        jm = dtpm.daily_members(j, "viajes")
        sm = dtpm.daily_members(s, "etapas")
        if not jm or jm.keys() != sm.keys():
            raise ValueError("Check DTPM release dates and archive names")
        for day in days or sorted(jm):
            candidates, _ = dtpm.read_candidates(j, jm[day], None)
            linked, _ = dtpm.match_stages(s, sm[day], candidates)
            pairs = dtpm.pair_stages(linked, candidates)
            frame, _ = dtpm.qualified_pairs(pairs, conf, day)
            save_day(frame, folder, day)


def salvador(boarding, alighting, bus_stops, gtfs_stops, folder):
    day = Path(boarding).stem.removeprefix("boarding-")
    if Path(alighting).stem != "alighting-" + day:
        raise ValueError("Boarding and alighting dates must match")
    conf = SimpleNamespace(
        settings=dict(
            service_date=day, projection="EPSG:31984", max_transfer_seconds=1800, max_transfer_metres=500
        )
    )
    a = pd.read_parquet(boarding, columns=sunt.BOARDING)
    b = pd.read_parquet(alighting, columns=sunt.ALIGHTING)
    lookup, _ = sunt.read_station_lookup(dict(gtfs_stops=gtfs_stops, bus_stops=bus_stops))
    pairs, _ = sunt.isolated_integrated_pairs(sunt.prepare_rides(a, b), "onibus")
    frame, _ = sunt.select_journeys(pairs, lookup, conf)
    save_day(frame, folder, day)


def xian(analysis, folder):
    cols = ["起点经度X1", "起点纬度Y1", "换乘点经度X2", "换乘点纬度Y2", "终点经度X3", "终点纬度Y3"]
    data = pd.read_csv(analysis, usecols=["上车时间", *cols], low_memory=False)
    dates = pd.to_datetime(data["上车时间"]).dt.strftime("%Y-%m-%d")
    project = Transformer.from_crs(4326, 32649, always_xy=True)
    for day, frame in data.groupby(dates):
        points = [
            project.transform(frame[x].to_numpy(), frame[y].to_numpy())
            for x, y in zip(cols[::2], cols[1::2])
        ]
        save_coordinates(np.column_stack([v for pair in points for v in pair]), folder, day)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("private"))
    sub = parser.add_subparsers(required=True)
    for fn, args in [
        (santiago, "journeys stages"),
        (salvador, "boarding alighting bus_stops gtfs_stops"),
        (xian, "analysis"),
    ]:
        cmd = sub.add_parser(fn.__name__)
        cmd.set_defaults(run=fn)
        for name in args.split():
            cmd.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    run = args.pop("run")
    folder = args.pop("out") / run.__name__
    folder.mkdir(parents=True, exist_ok=True)
    run(**args, folder=folder)
