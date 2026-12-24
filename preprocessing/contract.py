"""Keep only transient fields needed to enforce time and distance criteria."""

import numpy as np
from pathlib import Path


def assemble_journeys(frame, coordinates, config, source_coordinate_system):
    for name, values in coordinates.items():
        frame[name] = values
    frame["od_m"] = np.hypot(frame.d_x_m - frame.o_x_m, frame.d_y_m - frame.o_y_m)
    return frame


def save_day(frame, folder, day):
    duration = (frame.t_board_time - frame.t_alight_time).dt.total_seconds()
    same = (
        frame.t_board_stop_id.astype("string").eq(frame.t_alight_stop_id.astype("string")).fillna(False)
    )
    walk = np.hypot(frame.t_board_x_m - frame.t_alight_x_m, frame.t_board_y_m - frame.t_alight_y_m)
    valid = (walk <= 500) & (duration >= 0) & (duration <= np.where(same, 900, 1800))
    fields = [p + "_" + c + "_m" for p in ("o", "t_board", "d") for c in "xy"]
    save_coordinates(frame.loc[valid, fields].to_numpy(float), folder, day)


def save_coordinates(metres, folder, day):
    distance = np.hypot(metres[:, 4] - metres[:, 0], metres[:, 5] - metres[:, 1])
    rows = metres[(distance >= 1000) & (distance < 20000)] / 1000
    if not len(rows) or not np.isfinite(rows).all():
        raise ValueError(f"Missing or invalid data for {day}")
    with (Path(folder) / f"{day}.npy").open("xb") as out:
        np.save(out, rows, allow_pickle=False)
    print(day, len(rows))
