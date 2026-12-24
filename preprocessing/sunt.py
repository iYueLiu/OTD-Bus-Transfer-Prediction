"""Build confirmed adjacent regular-bus chains from the SUNT processed release."""

import numpy as np
import pandas as pd
from pyproj import Transformer

from .contract import assemble_journeys


INPUTS = ("boarding", "alighting", "bus_stops", "gtfs_stops")
BOARDING = [
    "tripuserid",
    "cod_card",
    "type_bus",
    "stop_time",
    "register_time",
    "route_short_name",
    "stop_id",
    "target_boarding",
    "integration",
    "stop_time_nb",
    "stop_id_nb",
    "route_short_name_nb",
]
ALIGHTING = ["tripuserid", "stop_time_ali", "stop_id_ali", "target_alighting", "walk_dis", "wait_time"]
POINT_COLUMNS = {
    "o": ("stop_id", "stop_time"),
    "t_alight": ("stop_id_ali", "stop_time_ali"),
    "t_board": ("stop_id_next", "stop_time_next"),
    "d": ("stop_id_ali_next", "stop_time_ali_next"),
}


def station_lookup(gtfs, topique):
    stations = pd.concat([gtfs, topique], ignore_index=True).dropna()
    stations = stations.drop_duplicates()
    conflicts = stations["stop_id"].duplicated(keep=False)
    return stations.loc[~conflicts].set_index("stop_id"), stations.loc[conflicts, "stop_id"].nunique()


def prepare_rides(boarding, alighting):
    boarding = boarding.copy()
    # The June release serializes the March Boolean field as "True" and "False".
    flags = boarding["integration"].astype("string")
    if (flags.notna() & ~flags.isin(("True", "False"))).any():
        raise ValueError("Unexpected SUNT integration flag; expected True or False.")
    boarding["integration"] = flags.eq("True")
    for name in ("stop_id", "stop_id_nb", "route_short_name", "route_short_name_nb"):
        boarding[name] = boarding[name].astype("string")
    boarding["unique_boarding"] = ~boarding["tripuserid"].duplicated(keep=False)
    unique_alighting = alighting.drop_duplicates("tripuserid", keep=False).copy()
    unique_alighting["stop_id_ali"] = unique_alighting["stop_id_ali"].astype("string")
    rides = boarding.merge(unique_alighting, on="tripuserid", how="left", validate="many_to_one")
    rides = rides.sort_values(["cod_card", "register_time", "stop_time"], kind="stable")
    return rides.reset_index(drop=True)


def isolated_integrated_pairs(rides, mode):
    following = rides.shift(-1)
    same_card = rides["cod_card"].eq(following["cod_card"]).fillna(False)
    fare_links = (same_card & following["integration"].eq(True)).fillna(False).astype(bool)
    isolated = (
        fare_links & ~fare_links.shift(1, fill_value=False) & ~fare_links.shift(-1, fill_value=False)
    )
    regular_bus = rides["type_bus"].eq(mode) & following["type_bus"].eq(mode)
    matched_neighbour = (
        rides["stop_time_nb"].eq(following["stop_time"])
        & rides["route_short_name_nb"].eq(following["route_short_name"])
        & rides["stop_id_nb"].eq(following["stop_id"])
    ).fillna(False)
    valid = isolated & regular_bus & matched_neighbour & rides["unique_boarding"]
    valid &= following["unique_boarding"].eq(True)
    selected = rides.loc[valid].join(following.loc[valid].add_suffix("_next"))
    return selected, {
        "integrated_adjacent_links": int(fare_links.sum()),
        "isolated_integrated_links": int(isolated.sum()),
        "confirmed_regular_bus_pairs": len(selected),
    }


def _quality_pairs(pairs, max_seconds):
    quality = pairs[["target_boarding", "target_boarding_next"]].eq("regular").all(axis=1)
    quality &= pairs[["target_alighting", "target_alighting_next"]].eq("ok").all(axis=1)
    gap = (pairs["stop_time_next"] - pairs["stop_time_ali"]).dt.total_seconds()
    valid = quality & gap.between(0, max_seconds)
    valid &= pairs["stop_time_ali"].ge(pairs["stop_time"])
    valid &= pairs["stop_time_ali_next"].ge(pairs["stop_time_next"])
    selected = pairs.loc[valid].copy()
    selected["transfer_interval_seconds"] = gap.loc[valid]
    return selected


def _project_pairs(pairs, lookup, projection):
    transformer = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    coordinates = {}
    for point, (stop, _) in POINT_COLUMNS.items():
        lon = pairs[stop].map(lookup["longitude"]).to_numpy(dtype=float)
        lat = pairs[stop].map(lookup["latitude"]).to_numpy(dtype=float)
        x, y = transformer.transform(lon, lat)
        coordinates[f"{point}_x_m"] = x
        coordinates[f"{point}_y_m"] = y
    return coordinates


def select_journeys(pairs, lookup, config):
    settings = config.settings
    pairs = _quality_pairs(pairs, settings["max_transfer_seconds"])
    prepared = pd.DataFrame(
        {
            "service_date": settings["service_date"],
            "journey_id": pairs["tripuserid"],
            "passenger_id": pairs["cod_card"],
            "route_1": pairs["route_short_name"],
            "route_2": pairs["route_short_name_next"],
            "mode_1": "BUS",
            "mode_2": "BUS",
            "transfer_interval_seconds": pairs["transfer_interval_seconds"],
            "source_walk_m": pairs["walk_dis"] * 1000,
            "source_wait_seconds": pairs["wait_time"] * 60,
        }
    )
    for point, (stop, time) in POINT_COLUMNS.items():
        prepared[f"{point}_stop_id"] = pairs[stop]
        prepared[f"{point}_time"] = pairs[time]
    prepared["boarding_source"] = "SUNT matched boarding"
    prepared["alighting_source"] = "SUNT inferred alighting"
    prepared["pair_evidence"] = "adjacent fare integration and author neighbour fields"
    places = _project_pairs(pairs, lookup, settings["projection"])
    located = np.isfinite(np.stack(tuple(places.values()))).all(axis=0)
    prepared = assemble_journeys(
        prepared.loc[located].copy(),
        {key: array[located] for key, array in places.items()},
        config,
        settings["projection"],
    )
    walk = np.hypot(
        prepared["t_alight_x_m"] - prepared["t_board_x_m"],
        prepared["t_alight_y_m"] - prepared["t_board_y_m"],
    )
    prepared["transfer_air_distance_m"] = walk
    eligible = walk.le(settings["max_transfer_metres"]) & prepared["od_m"].gt(0)
    return prepared.loc[eligible], {
        "quality_and_time_pairs": len(pairs),
        "pairs_with_four_mapped_stops": len(prepared),
        "zero_od_exclusions": int(prepared["od_m"].eq(0).sum()),
        "over_walking_distance_limit": int(walk.gt(settings["max_transfer_metres"]).sum()),
    }


def read_station_lookup(inputs):
    gtfs = pd.read_csv(
        inputs["gtfs_stops"], usecols=["stop_id", "stop_lat", "stop_lon"], dtype={"stop_id": "string"}
    ).rename(columns={"stop_lat": "latitude", "stop_lon": "longitude"})
    topique = pd.read_parquet(inputs["bus_stops"], columns=["stop_id", "lat", "lon"])
    topique = topique.rename(columns={"lat": "latitude", "lon": "longitude"})
    topique["stop_id"] = topique["stop_id"].astype("string")
    return station_lookup(gtfs, topique)
