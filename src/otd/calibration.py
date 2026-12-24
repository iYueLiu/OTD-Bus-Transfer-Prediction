"""Reflected Poisson rank calibration. Tune only on reciprocal source predictions."""

from dataclasses import dataclass
from math import exp, log
import numpy as np
from numba import njit
from scipy.optimize import minimize


@dataclass(frozen=True)
class Regularity:
    width: float
    locality: float
    strength: float

    def values(self):
        return np.array([self.width, self.locality, self.strength], float)


def embedding(points):
    u, v = np.pi * points[:, 1], np.pi * points[:, 2]
    return np.ascontiguousarray(
        np.column_stack([points[:, 0], np.cos(u), np.sin(u), np.cos(v), np.sin(v)])
    )


@njit(inline="always")
def poisson(c, d):
    # Equivalent to the Poisson kernel with rho = (1-d)/(1+d).
    t = 1.0 + min(1.0, max(-1.0, c))
    return 2 * d / (2.0 - t + d * d * t)


@njit(inline="always")
def reflected(a, b, d):
    return 0.5 * (poisson(a + b, d) + poisson(a - b, d))


@njit(inline="always")
def joint_update(q, r, d, lam):
    w = exp(-lam * (q[0] - r[0]) ** 2)
    left = reflected(q[1] * r[1], q[2] * r[2], d)
    right = reflected(q[3] * r[3], q[4] * r[4], d)
    return w, w * left, w * right


@njit(cache=True, nogil=True)
def multipliers(queries, training, d, lam, kappa):
    out = np.empty((len(queries), 2))
    for i in range(len(queries)):
        w = a = b = kappa
        for j in range(len(training)):
            v, x, y = joint_update(queries[i], training[j], d, lam)
            w += v
            a += x
            b += y
        out[i, 0] = a / w
        out[i, 1] = b / w
    return out


def rank_cdf(u, v, d):
    """Integral of the reflected kernel from 0 to u; v is the training rank."""

    def A(x):
        return np.arctan2(np.sin(x), d * np.cos(x))

    return (A(0.5 * np.pi * (u - v)) + A(0.5 * np.pi * (u + v))) / np.pi


@njit(inline="always")
def diff_kernel(q, r, k, d):
    a, b = q[k] * r[k], q[k + 1] * r[k + 1]
    p = poisson(a + b, d)
    m = poisson(a - b, d)
    value = (p + m) * 0.5
    grad = value - 0.5 * d * ((1 + a + b) * p * p + (1 + a - b) * m * m)
    return value, grad


@njit(cache=True, nogil=True)
def sequence_score(X, d, lam, kappa):
    # Each label contributes exactly once to the validation criterion. The first
    # prediction in each source task is the unmodified reference.
    value = gd = gt = gk = 0.0
    for seq in X:
        for i in range(1, len(seq)):
            q = seq[i]
            W = A = B = kappa
            dW = dA = dB = pA = pB = 0.0
            for j in range(i):
                r = seq[j]
                t = -lam * (q[0] - r[0]) ** 2
                w = exp(t)
                a, da = diff_kernel(q, r, 1, d)
                b, db = diff_kernel(q, r, 3, d)
                A += w * a
                B += w * b
                W += w
                dW += w * t
                dA += w * t * a
                dB += w * t * b
                pA += w * da
                pB += w * db
            value += 2 * log(W) - log(A) - log(B)
            gd -= pA / A + pB / B
            gt += 2 * dW / W - dA / A - dB / B
            gk += kappa * (2 / W - 1 / A - 1 / B)
    return value / X.shape[0] / X.shape[1], np.array([gd, gt, gk]) / X.shape[0] / X.shape[1]


def optimize(seq, constant=False):
    """Fit the continuous quantities on donor-to-donor prediction only."""
    X = np.ascontiguousarray(np.stack([embedding(row) for row in seq]))
    lo = np.log(np.finfo(float).eps ** 0.5)

    def objective(p):
        d, lam, kappa = np.exp(p)
        val, grad = sequence_score(X, d, 0.0 if constant else lam, kappa)
        if constant:
            grad[1] = 0.0
        return val, grad

    init = np.log([0.2, 1.0, 1.0])
    res = minimize(
        objective,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=[(lo, 0.0), (lo, -lo), (lo, -lo)],
        options=dict(ftol=1.0e-11, gtol=1.0e-7, maxiter=150),
    )
    if not res.success:
        raise ArithmeticError("Calibration fit: " + str(res.message))
    d, lam, kappa = np.exp(res.x)
    if constant:
        lam = 0.0
    setting = Regularity(d, lam, kappa)
    info = dict(
        loss=float(res.fun),
        gradient=res.jac.tolist(),
        iterations=int(res.nit),
        calls=int(res.nfev),
        converged=bool(res.success),
    )
    return setting, info
