"""Projected coordinates in km, with a directed O→D axis and leftward positive offsets."""

import numpy as np

L_REF = np.sqrt(20.0)
MODELS = ("M1", "M2", "M3", "M4", "M5")
CITIES = ("xian", "santiago", "salvador")


def prepare(records):
    """Map [Ox,Oy,Tx,Ty,Dx,Dy] to V/L0, log length, direction, H/L0 and H/L."""
    a = np.asarray(records, float)
    if a.ndim != 2 or a.shape[1] != 6 or not np.isfinite(a).all():
        raise ValueError("Expected finite rows [Ox, Oy, Tx, Ty, Dx, Dy] in km")
    o, t, d = (a[:, i] + 1j * a[:, i + 1] for i in (0, 2, 4))
    length = abs(d - o)
    if np.any(length == 0):
        raise ValueError("Origin and destination must differ")
    u = (d - o) / length
    v = t - (o + d) / 2
    z0, z1, z2 = v / L_REF, v / (u * L_REF), v / (d - o)
    return np.column_stack(
        (z0.real, z0.imag, np.log(length / L_REF), u.real, u.imag, z1.real, z1.imag, z2.real, z2.imag)
    )


def design(a, model):
    start = {"M1": 0, "M2": 0, "M3": 5, "M4": 7, "M5": 5, "M2c": 0, "M5c": 5}[model]
    cols = [start, start + 1, 2]
    if model in ("M2", "M5"):
        cols.extend([3, 4])
    return np.ascontiguousarray(a[:, cols])


def orientation_gain(omega, gamma, a, b, spread):
    """Fixed minus aligned expected log loss. Angles in radians, spread = s1 - s2."""
    if not a >= b > 0 or spread < 0:
        raise ValueError("Require a >= b > 0 and s1 >= s2")
    return 0.5 * (1 / b - 1 / a) * spread * np.sin(omega) * np.sin(2 * gamma - omega)


def history_indices(n, city, seed, count=5000):
    return np.random.default_rng([seed, CITIES.index(city), 0, 0]).permutation(n)[:count]


def evaluation_indices(n, city, count=16384):
    return np.random.default_rng([42, CITIES.index(city), 7301, 0]).choice(n, count, replace=False)
