import pytest
import numpy as np

pd = pytest.importorskip("pandas")
from preprocessing.contract import save_day


def test_time_and_length_limits(tmp_path):
    time = pd.Timestamp("2025-01-01")
    rows = []
    for distance, walk, gap, same in [
        (1000, 500, 900, True),
        (1000, 501, 900, True),
        (1000, 10, 901, True),
        (19999, 50, 1800, False),
        (20000, 50, 900, False),
        (1400, 100, 1801, False),
    ]:
        rows.append(
            dict(
                t_board_time=time + pd.Timedelta(seconds=gap),
                t_alight_time=time,
                t_alight_stop_id="A",
                t_board_stop_id="A" if same else "B",
                o_x_m=0,
                o_y_m=0,
                t_board_x_m=walk,
                t_alight_x_m=0,
                t_board_y_m=0,
                t_alight_y_m=0,
                d_x_m=distance,
                d_y_m=0,
            )
        )
    save_day(pd.DataFrame(rows), tmp_path, "day")
    values = np.load(tmp_path / "day.npy")
    assert values.shape == (2, 6)
    np.testing.assert_allclose(values[:, -2], [1, 19.999])
    with pytest.raises(FileExistsError):
        save_day(pd.DataFrame(rows), tmp_path, "day")
