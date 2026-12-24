"""Artificial journeys for software examples only."""

import numpy as np


def journeys(seed, n, shift=0.0):
    rng = np.random.default_rng(seed)
    origins = rng.uniform(-10, 10, size=(n, 2))
    angle = rng.uniform(-np.pi, np.pi, n)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    length = rng.uniform(1, 19.9, size=(n, 1))
    destinations = origins + length * unit
    fraction = rng.choice([0.22, 0.75], size=(n, 1)) + rng.normal(shift, 0.16, (n, 1))
    offset = rng.normal(size=(n, 1)) * (0.38 + 0.04 * length)
    transfers = origins + unit * length * fraction + offset * np.column_stack((-unit[:, 1], unit[:, 0]))
    return np.column_stack((origins, transfers, destinations))
