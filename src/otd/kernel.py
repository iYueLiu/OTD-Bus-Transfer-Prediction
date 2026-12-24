"""Cauchy kernel comparisons. Inputs use the nine columns of coordinates.prepare."""

from math import sqrt, exp, log, pi
import numpy as np
from numba import njit
from scipy.optimize import minimize
from .coordinates import L_REF, MODELS

Q = 256
SPATIAL = [0, 0, 1, 2, 1]
ANGULAR = [0, 1, 0, 0, 1]


@njit(cache=True, nogil=True)
def distances(q, x):
    out = np.empty((5, len(q), len(x)))
    for i in range(len(q)):
        d0 = 2.0
        for j in range(len(x)):
            out[0, i, j] = (q[i, 2] - x[j, 2]) ** 2
            d = 1.0 - q[i, 3] * x[j, 3] - q[i, 4] * x[j, 4]
            out[1, i, j] = d
            if d < d0:
                d0 = d
            out[2, i, j] = (q[i, 0] - x[j, 0]) ** 2 + (q[i, 1] - x[j, 1]) ** 2
            out[3, i, j] = (q[i, 5] - x[j, 5]) ** 2 + (q[i, 6] - x[j, 6]) ** 2
            out[4, i, j] = (q[i, 7] - x[j, 7]) ** 2 + (q[i, 8] - x[j, 8]) ** 2
        out[1, i] -= d0
    return out


@njit(cache=True, nogil=True, fastmath={"reassoc", "contract"})
def value_grad(D, space, par, use_angle):
    il = exp(-2 * par[0])
    ih = exp(-2 * par[1])
    tau = exp(par[2]) if use_angle else 1.0
    k = tau - 1.0
    n = D.shape[1]
    total = d0 = d1 = d2 = 0.0
    for i in range(n):
        a = b = a0 = b0 = b1 = a2 = b2 = 0.0
        for j in range(D.shape[2]):
            r = 1.0 / (1.0 + il * D[0, i, j])
            y = 1.0 / (1.0 + ih * D[2 + space, i, j])
            e = D[1, i, j] if use_angle else 0.0
            w = r * exp(-k * e) if use_angle else r
            v = w * y * sqrt(y)
            a += w
            b += v
            a0 += w * r
            b0 += v * r
            b1 += v * y
            if use_angle:
                a2 += w * e
                b2 += v * e
        total += log(a / b)
        d0 += 2 * (b0 / b - a0 / a)
        d1 += 3 * (b1 / b) - 1
        if use_angle:
            d2 += tau * (b2 / b - a2 / a)
    return total / n + log(2 * pi) + 2 * par[1], np.array([d0 / n, d1 / n, d2 / n])


def fit(D, mode, init, angle):
    def obj(q):
        val, grad = value_grad(D, mode, q, angle)
        return val, grad[: len(q)]

    bounds = [(np.log(1.0e-5), np.log(100.0))] * 2
    if angle:
        bounds.append((0.0, np.log1p(1.0e5)))
    result = minimize(
        obj,
        np.array(init),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 150, "ftol": 1.0e-10, "gtol": 1.0e-7, "maxls": 40},
    )
    return result


def tune(a, b):
    n = min(Q, len(a))
    d = np.concatenate((distances(b[:n], a), distances(a[:n], b)), axis=1)
    fitted = {}
    losses = {}
    attempts = {}
    for j, m in enumerate(MODELS):
        angle = bool(ANGULAR[j])
        if angle:
            base = {1: 0, 4: 2}[j]
            ref = fitted[base]
            candidates = [(losses[base], ref)]
            starts = [[ref[0], ref[1], np.log(2.0)], [ref[0], ref[1], np.log(17.0)]]
        else:
            scale = len(a) ** (-1.0 / 7.0)
            candidates = []
            starts = [[np.log(scale), np.log(scale / 2)], [np.log(0.15), np.log(0.04)]]
        records = []
        for start in starts:
            res = fit(d, SPATIAL[j], start, angle)
            item = [float(x) for x in res.x] + ([] if angle else [0.0])
            records.append((int(res.status), int(res.nit), float(res.fun)))
            if res.success and np.isfinite(res.fun):
                candidates.append((float(res.fun), item))
        if not candidates:
            raise RuntimeError((m, records))
        candidates.sort(key=lambda pair: pair[0])
        losses[j], fitted[j] = candidates[0]
        attempts[j] = records
    return np.array(list(fitted.values())), list(losses.values()), attempts


@njit(cache=True, nogil=True, fastmath={"contract", "reassoc"})
def score_block(D, par):
    n = D.shape[1]
    out = np.empty((n, len(par)))
    for h in range(len(par)):
        il = exp(-2.0 * par[h, 0])
        ih = exp(-2.0 * par[h, 1])
        k = exp(par[h, 2]) - 1.0
        q = h % 5
        s = 2 if q < 2 else (4 if q == 3 else 3)
        for i in range(n):
            a = b = 0.0
            if k > 0.0:
                for j in range(D.shape[2]):
                    y = 1.0 / (1.0 + ih * D[s, i, j])
                    w = exp(-k * D[1, i, j]) / (1.0 + il * D[0, i, j])
                    a += w
                    b += w * y * sqrt(y)
            else:
                for j in range(D.shape[2]):
                    y = 1.0 / (1.0 + ih * D[s, i, j])
                    w = 1.0 / (1.0 + il * D[0, i, j])
                    a += w
                    b += w * y * sqrt(y)
            out[i, h] = log(a / b) + log(2 * pi) + 2 * par[h, 1]
    return out


def predict(q, a, b, par):
    res = np.empty((len(q), len(par)))
    for start in range(0, len(q), 96):
        cut = slice(start, start + 96)
        p = score_block(distances(q[cut], a), par)
        t = score_block(distances(q[cut], b), par)
        res[cut] = np.log(2) - np.logaddexp(-p, -t)
    res += 2 * np.log(L_REF)
    res[:, 3::5] += 2 * q[:, 2:3]
    if not np.isfinite(res).all():
        raise ValueError("Nonfinite loss")
    return res
