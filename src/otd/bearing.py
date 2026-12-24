"""Endpoint-only reweighting for the radial and equal-discrepancy experiments."""

import numpy as np
from numpy.polynomial.legendre import legvander
from .coordinates import L_REF


def _basis(a):
    z = a[:, 3] + 1j * a[:, 4]
    return legvander(a[:, 2] / np.log(L_REF), 6), np.column_stack(
        (z.real, z.imag, (z * z).real, (z * z).imag)
    )


def composition(target, donors):
    """Return baseline gap, radial range and vector, tangent range and vector.

    Use prepared matrices. No transfer coordinate or outcome enters a weight.
    """
    poly, y = _basis(target)
    transform = np.linalg.inv(np.linalg.cholesky(poly[:, :4].T @ poly[:, :4] / len(poly))).T
    x = poly[:, :4] @ transform
    fits = []
    for source in donors:
        p, u = _basis(source)
        z = p[:, :4] @ transform
        fits.append(np.linalg.solve(z.T @ z, z.T @ u))
    delta = x.T @ y / len(x) - np.mean(fits, axis=0)
    gap = np.linalg.norm(delta)
    if gap < 1e-12:
        raise ValueError("A nonzero discrepancy is required to define the two directions")
    perp = delta[:, [1, 0, 3, 2]] * [-1, 1, -2, 2]
    perp *= gap / np.linalg.norm(perp)
    z = (x[:, :, None] * y[:, None, :]).reshape(len(x), -1)

    def weights(basis, direction):
        residual = z - basis @ np.linalg.solve(basis.T @ basis, basis.T @ z)
        w = residual @ np.linalg.solve(residual.T @ residual / len(x), direction)
        rho = 1 / max(1.0, np.max(np.linalg.norm(w, axis=1)))
        return rho, rho * w

    radius, radial = weights(x, delta.reshape(-1, 1))
    rho, both = weights(poly, np.column_stack((delta.ravel(), perp.ravel())))
    return gap, radius, radial[:, 0], rho, both[:, 1]


def predict_change(target, weeks, gains, radial):
    """Project held-out donor gains onto target endpoints, giving each donor equal weight."""

    def features(a):
        p, h = _basis(a)
        return (p[:, :4, None] * np.column_stack((np.ones(len(a)), h))[:, None, :]).reshape(len(a), 20)

    gram = np.zeros((20, 20))
    score = np.zeros(20)
    for week, gain in zip(weeks, gains):
        x = features(week)
        gram += x.T @ x / len(x)
        score += x.T @ gain / len(x)
    beta = np.linalg.solve(gram, score)
    return radial @ (features(target) @ beta) / len(target)
