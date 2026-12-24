import numpy as np
import pytest
from otd import Forecast, prepare, orientation_gain, select
from otd.synthetic import journeys
from otd.paths import losses
from otd.coordinates import MODELS, design, L_REF
from otd.bearing import composition, predict_change
from otd import kernel

a, b, test = (journeys(i, 240) for i in (42, 43, 44))


def test_direction_scale_and_inverse():
    x = prepare([[0, 0, -1, 3, 0, 6], [0, 0, 3, 1, 6, 0]])
    np.testing.assert_allclose(design(x, "M3")[:, :2], [[0, 1 / L_REF]] * 2)
    np.testing.assert_allclose(design(x, "M4")[:, :2], [[0, 1 / 6]] * 2)
    assert design(x, "M2").shape == (2, 5)
    with pytest.raises(ValueError):
        prepare([[1, 2, 3, 4, 1, 2]])


def test_equal_loss_and_sides():
    assert orientation_gain(1, 1, 1, 1, 2) == 0
    assert orientation_gain(1, 0.5, 4, 1, 2) == 0
    assert orientation_gain(1, 1, 4, 1, 2) > 0
    assert orientation_gain(1, 0, 4, 1, 2) < 0
    assert orientation_gain(1, 1, 4, 1, 0) == 0


@pytest.mark.parametrize("name", MODELS + ("M2c", "M5c"))
def test_map_mass(name):
    f = Forecast.fit(a, b, name, 2, 4 if name.endswith("c") else 0)
    g = np.linspace(-22, 22, 201)
    xy = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
    mass = f.density_at([-3, 0], [3, 0], xy).sum() * (g[1] - g[0]) ** 2
    assert mass == pytest.approx(1.0, abs=0.002)


@pytest.mark.parametrize("name,base", [("M2c", "M1"), ("M5c", "M3")])
def test_circular_zero(name, base):
    f = Forecast.fit(a, b, name, 2, 0)
    expected = Forecast.fit(a, b, base, 2).log_density(test)
    np.testing.assert_allclose(f.log_density(test), expected)


def test_rotating_entire_journey():
    f = Forecast.fit(a, b)
    rotated = test.reshape(-1, 2) @ np.array([[0.0, 1.0], [-1.0, 0.0]])
    np.testing.assert_allclose(f.log_density(rotated.reshape(-1, 6)), f.log_density(test), atol=1e-10)


@pytest.mark.parametrize("name", ["M2", "M3"])
def test_gain_prefix_against_api(name):
    model = Forecast.fit(a, b, name, k=2).tune(a[:80], b[:80])
    path = losses(model, prepare(test[:25]), prepare(test[25:]))
    for i in (0, 1, 10, 25):
        result = model.calibrate(test[:i])
        assert path[i] == pytest.approx(-result.log_density(test[25:]).mean(), abs=1.0e-10)
    assert model.local is None
    assert np.allclose(model.log_density(test), model.calibrate(test[:0]).log_density(test))


def test_selection_without_target():
    f, grid = select(a, b, "M3", orders=[2, 4])
    assert len(f.bank[0].weight) == min(grid, key=lambda row: row["loss"])["k"]


def test_composition_uses_endpoints_only():
    ev = prepare(test)
    sources = [prepare(a), prepare(b)]
    gap, radius, rad, rho, tan = composition(ev, sources)
    assert gap > 0 and 0 < rho <= 1 and 0 < radius <= 1
    shifted = test.copy()
    shifted[:, 2:4] += 100
    other = composition(prepare(shifted), sources)
    np.testing.assert_allclose(tan, other[-1])
    assert max(abs(tan)) <= 1 + 1e-11
    for power in range(7):
        assert abs(tan @ ev[:, 2] ** power) < 1e-8
    assert abs(predict_change(ev, sources, [np.ones(len(a)), np.ones(len(b))], rad)) < 1e-10


def test_matched_kernel_scores():
    x, y = prepare(a[:25]), prepare(b[:25])
    settings, _, _ = kernel.tune(x, y)
    scores = kernel.predict(prepare(test[:40]), x, y, settings)
    assert scores.shape == (40, 5)
    assert np.isfinite(scores).all()
