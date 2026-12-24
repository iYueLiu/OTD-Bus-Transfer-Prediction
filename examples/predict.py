"""A self-contained two-source experiment with an independent target week."""

from otd import Forecast
from otd.synthetic import journeys

a, b = journeys(42, 800), journeys(43, 800, 0.04)
local, test = journeys(44, 500, 0.09), journeys(45, 600, 0.09)
for name, k in [("M2", 2), ("M3", 4)]:
    initial = Forecast.fit(a, b, model=name, k=k).tune(a[:250], b[:250])
    for n in (0, 25, 100, 500):
        forecast = initial.calibrate(local[:n])
        print(f"{name}  n={n:3d}  synthetic mean log loss = {-forecast.log_density(test).mean():.5f}")
print("M3 density at three points (per square km):")
print(forecast.density_at([0, 0], [6, 2], [[1, 0], [3, 1], [5, 2]]))
