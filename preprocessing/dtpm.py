"""Build Santiago bus journeys from the official journey and stage tables."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from .contract import assemble_journeys


INPUTS = ("journeys", "stages")
KEYS = ["id_tarjeta", "id_viaje"]
STAGE_FIELDS = [
    "correlativo_etapas",
    "tipo_transporte",
    "tiene_bajada",
    "servicio_subida",
    "parada_subida",
    "parada_bajada",
    "tiempo_subida",
    "tiempo_bajada",
    "x_subida",
    "y_subida",
    "x_bajada",
    "y_bajada",
]
PAIR_STOPS = ("paradero_subida_1", "paradero_bajada_1", "paradero_subida_2", "paradero_bajada_2")
POINT_MAPPING = {
    "o": ("subida", "1"),
    "t_alight": ("bajada", "1"),
    "t_board": ("subida", "2"),
    "d": ("bajada", "2"),
}


def daily_members(archive, table):
    suffix = f".{table}.csv.gz"
    return {
        member.rsplit("/", 1)[-1].removesuffix(suffix): member
        for member in archive.namelist()
        if member.endswith(suffix)
    }


def read_candidates(archive, member, row_limit):
    modes = ["tipo_transporte_1", "tipo_transporte_2"]
    columns = [*KEYS, "n_etapas", "netapassinbajada", *PAIR_STOPS, *modes]
    strings = {name: "string" for name in [*KEYS, *PAIR_STOPS, *modes]}
    with archive.open(member) as source:
        frame = pd.read_csv(
            source,
            sep="|",
            compression="gzip",
            usecols=columns,
            dtype=strings,
            na_values="-",
            nrows=row_limit,
        )
    candidates = frame.loc[frame["n_etapas"] == 2].dropna(subset=KEYS)
    unique = candidates.drop_duplicates(KEYS, keep=False)
    return unique, {
        "source_journeys": len(frame),
        "two_stage_candidates": int(frame["n_etapas"].eq(2).sum()),
        "duplicate_candidate_key_rows": len(candidates) - len(unique),
        "missing_candidate_key_rows": int(frame["n_etapas"].eq(2).sum()) - len(candidates),
    }


def match_stages(archive, member, candidates):
    source_keys = ["id_etapa", "correlativo_viajes"]
    strings = {
        name: "string"
        for name in [
            *source_keys,
            "parada_subida",
            "parada_bajada",
            "servicio_subida",
            "tipo_transporte",
        ]
    }
    matches, count = [], 0
    with archive.open(member) as source:
        chunks = pd.read_csv(
            source,
            sep="|",
            compression="gzip",
            chunksize=400_000,
            usecols=[*source_keys, *STAGE_FIELDS],
            dtype=strings,
            na_values="-",
        )
        for part in chunks:
            count += len(part)
            part = part.rename(columns=dict(zip(source_keys, KEYS)))
            matches.append(part.merge(candidates[KEYS], on=KEYS, how="inner", validate="many_to_one"))
    return pd.concat(matches, ignore_index=True), count


def pair_stages(stages, candidates):
    exact_two = stages.groupby(KEYS, sort=False)[KEYS[0]].transform("size").eq(2)
    stages = stages.loc[exact_two]
    stage_1 = stages.loc[stages["correlativo_etapas"] == 1].drop_duplicates(KEYS, keep=False)
    stage_2 = stages.loc[stages["correlativo_etapas"] == 2].drop_duplicates(KEYS, keep=False)
    pairs = stage_1.merge(stage_2, on=KEYS, suffixes=("1", "2"), validate="one_to_one")
    return pairs.merge(candidates, on=KEYS, validate="one_to_one")


def _write_ready_pairs(pairs, config, service_date):
    frame = pd.DataFrame(
        {
            "service_date": service_date,
            "journey_id": pairs["id_tarjeta"] + ":" + pairs["id_viaje"],
            "passenger_id": pairs["id_tarjeta"],
            "route_1": pairs["servicio_subida1"],
            "route_2": pairs["servicio_subida2"],
            "mode_1": pairs["tipo_transporte1"],
            "mode_2": pairs["tipo_transporte2"],
        }
    )
    coordinates = {}
    for point, (kind, stage) in POINT_MAPPING.items():
        frame[f"{point}_stop_id"] = pairs[f"parada_{kind}{stage}"]
        frame[f"{point}_time"] = pairs[f"tiempo_{kind}{stage}"]
        for axis in "xy":
            coordinates[f"{point}_{axis}_m"] = pairs[f"{axis}_{kind}{stage}"]
    frame["boarding_source"] = "DTPM reconstructed boarding stage"
    frame["alighting_source"] = "DTPM inferred alighting stage"
    frame["pair_evidence"] = "journey/stage key and two ordered BUS stages"
    return assemble_journeys(frame, coordinates, config, config.settings["source_coordinate_system"])


def qualified_pairs(pairs, config, service_date):
    modes = pairs[["tipo_transporte1", "tipo_transporte2"]].eq(config.settings["mode"]).all(axis=1)
    bus = pairs.loc[modes].copy()
    alighting = bus[["tiene_bajada1", "tiene_bajada2"]].eq(1).all(axis=1)
    coords = [f"{axis}_{kind}{stage}" for kind, stage in POINT_MAPPING.values() for axis in "xy"]
    label_fields = [f"parada_{kind}{stage}" for kind, stage in POINT_MAPPING.values()]
    located = bus[coords].gt(0).all(axis=1) & bus[label_fields].notna().all(axis=1)
    time_fields = [f"tiempo_{kind}{stage}" for kind, stage in POINT_MAPPING.values()]
    candidates = bus.loc[alighting & located & bus["netapassinbajada"].eq(0)].copy()
    times = candidates[time_fields].apply(pd.to_datetime, format="%Y-%m-%d %H:%M:%S", errors="coerce")
    time_order = times.notna().all(axis=1) & (times.diff(axis=1).iloc[:, 1:] >= pd.Timedelta(0)).all(
        axis=1
    )
    candidates[time_fields] = times
    final = _write_ready_pairs(candidates.loc[time_order], config, service_date)
    stage_stops = bus[label_fields].set_axis(PAIR_STOPS, axis=1)
    journey_stops = bus[list(PAIR_STOPS)]
    one_missing = stage_stops.isna() ^ journey_stops.isna()
    stop_mismatch = stage_stops.ne(journey_stops).fillna(False) | one_missing
    return final.loc[final["od_m"] > 0], {
        "bus_pair_count": len(bus),
        "pair_count_with_alightings_and_coordinates": len(candidates),
        "pair_count_with_valid_times": int(time_order.sum()),
        "bus_pairs_with_missing_or_nonpositive_coordinate": int((~bus[coords].gt(0).all(axis=1)).sum()),
        "bus_pairs_with_missing_stage_stop": int(bus[label_fields].isna().any(axis=1).sum()),
        "stop_field_disagreements": int(stop_mismatch.sum().sum()),
        "stop_fields_with_one_side_missing": int(one_missing.sum().sum()),
        "zero_od_exclusions": int(np.count_nonzero(final["od_m"].eq(0))),
    }
