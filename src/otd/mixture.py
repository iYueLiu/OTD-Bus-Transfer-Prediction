"""Full covariance EM with two responses and one or three predictors."""

from dataclasses import dataclass
from math import log, exp
import time
import numpy as np
from scipy.special import logsumexp, ndtr
from sklearn.cluster import KMeans
from numba import njit
from threadpoolctl import threadpool_limits

INITS = (42, 43, 44)
EIG_MIN = 1.0e-4
EM_TOL = 1.0e-4
MAX_ITER = 300


@dataclass
class Mixture:
    weight: np.ndarray
    mean: np.ndarray
    cov: np.ndarray


@njit(cache=True, nogil=True)
def _responsibility(r):
    val = 0.0
    for i in range(len(r)):
        highest = r[i, 0]
        for j in range(1, r.shape[1]):
            highest = max(highest, r[i, j])
        s = 0.0
        for j in range(r.shape[1]):
            r[i, j] = exp(r[i, j] - highest)
            s += r[i, j]
        for j in range(r.shape[1]):
            r[i, j] /= s
        val += highest + log(s)
    return val


def phi(z):
    d = z.shape[1]
    v = np.empty((len(z), 1 + d + d * (d + 1) // 2))
    v[:, 0] = 1.0
    v[:, 1 : 1 + d] = z
    for l, (i, j) in enumerate(zip(*np.triu_indices(d))):
        v[:, 1 + d + l] = z[:, i] * z[:, j]
    return v


def hat(stats, d):
    count = stats[:, 0]
    if np.min(count) <= 0:
        raise ArithmeticError("Empty component")
    mu = stats[:, 1 : 1 + d] / count[:, None]
    ii, jj = np.triu_indices(d)
    cov = np.empty((len(mu), d, d))
    cov[:, ii, jj] = cov[:, jj, ii] = stats[:, 1 + d :] / count[:, None]
    cov -= mu[:, :, None] * mu[:, None, :]
    w, q = np.linalg.eigh(cov)
    cov = (q * np.maximum(EIG_MIN, w)[:, None, :]) @ q.transpose(0, 2, 1)
    return Mixture(count / count.sum(), mu, cov)


def coeff(mix):
    d = mix.mean.shape[1]
    inv = np.linalg.inv(mix.cov)
    lin = np.einsum("kij,kj->ki", inv, mix.mean)
    const = np.log(mix.weight) - 0.5 * (
        d * np.log(2 * np.pi) + np.linalg.slogdet(mix.cov)[1] + (lin * mix.mean).sum(1)
    )
    ii, jj = np.triu_indices(d)
    return np.ascontiguousarray(
        np.column_stack((const, lin, -inv[:, ii, jj] * np.where(ii == jj, 0.5, 1.0))).T
    )


def _fit(z, k, log):
    d = z.shape[1]
    block_size = 32768 if d == 3 else 16384
    v = phi(z)
    if k == 1:
        return hat(v.sum(axis=0)[None], d)
    best = None
    high = -np.inf
    for seed in INITS:
        start = time.perf_counter()
        labs = KMeans(n_clusters=k, random_state=seed, n_init=1, max_iter=100, tol=1.0e-4).fit_predict(z)
        stats = np.stack([np.bincount(labs, weights=a, minlength=k) for a in v.T], axis=1)
        last = -np.inf
        ok = False
        why = "max_iter"
        for it in range(1, MAX_ITER + 1):
            if np.min(stats[:, 0]) <= 0:
                why = "empty_component"
                break
            fitted = hat(stats, d)
            coef = coeff(fitted)
            ll = 0.0
            stats = np.zeros_like(stats)
            for lo in range(0, len(v), block_size):
                x = v[lo : lo + block_size]
                resp = x @ coef
                ll += _responsibility(resp)
                stats += resp.T @ x
            ll /= len(v)
            if not np.isfinite(ll) or ll < last - 1.0e-7:
                why = "likelihood_check"
                break
            if abs(ll - last) < EM_TOL:
                ok = True
                why = "converged"
                break
            last = ll
        log.append(
            dict(
                k=int(k),
                seed=int(seed),
                n=len(z),
                iterations=it,
                converged=ok,
                status=why,
                mean_log_density=float(ll),
                min_eigen=float(np.linalg.eigvalsh(fitted.cov).min()),
                seconds=time.perf_counter() - start,
            )
        )
        if ok and ll > high:
            high = ll
            best = fitted
    if best is None:
        raise ArithmeticError(f"All starts failed, K={k}, d={d}, n={len(z)}")
    return best


def fit(z, k):
    """Fit one source. Use a single BLAS thread to stabilise the selection over starts."""
    if not 1 <= k <= len(z):
        raise ValueError("Each source needs at least K rows")
    with threadpool_limits(1):
        return _fit(z, k, [])


class Condition:
    """Log weights, conditional means, and Rosenblatt ranks after any number of continuous predictors."""

    def __init__(self, bank):
        self.banks = []
        for g in bank:
            v = g.cov[:, 2:, 2:]
            reg = g.cov[:, :2, 2:] @ np.linalg.inv(v)
            a = g.mean[:, :2] - np.einsum("kij,kj->ki", reg, g.mean[:, 2:])
            cov = g.cov[:, :2, :2] - reg @ g.cov[:, 2:, :2]
            mc = Mixture(g.weight, g.mean[:, 2:], v)
            self.banks.append((coeff(mc), a, reg, cov))
        self.offset = np.log(len(bank))
        self.cov = np.concatenate([b[3] for b in self.banks])
        self.sx = np.sqrt(self.cov[:, 0, 0])
        self.sy = np.sqrt(np.linalg.det(self.cov) / self.cov[:, 0, 0])
        self.b = self.cov[:, 1, 0] / self.cov[:, 0, 0]

    def params(self, xc, adjustments=None):
        v = phi(xc)
        weights = []
        xx = []
        yy = []
        for cf, a, reg, cov in self.banks:
            lp = v @ cf
            if adjustments is not None:
                lp += adjustments[len(weights)]
            lp -= logsumexp(lp, axis=1)[:, None] + self.offset
            weights.append(lp)
            xx.append(a[None, :, 0] + xc @ reg[:, 0, :].T)
            yy.append(a[None, :, 1] + xc @ reg[:, 1, :].T)
        return np.concatenate(weights, 1), np.concatenate(xx, 1), np.concatenate(yy, 1)

    def transform(self, z, adjustments=None):
        lp, mu, nu = self.params(z[:, 2:], adjustments)
        dx = z[:, 0:1] - mu
        x = dx / self.sx
        y = (z[:, 1:2] - nu - self.b * dx) / self.sy
        lx = lp - 0.5 * x * x - np.log(self.sx * np.sqrt(2 * np.pi))
        p = logsumexp(lx - 0.5 * y * y - np.log(self.sy * np.sqrt(2 * np.pi)), axis=1)
        u = (np.exp(lp) * ndtr(x)).sum(axis=1)
        v = (np.exp(lx - logsumexp(lx, axis=1)[:, None]) * ndtr(y)).sum(axis=1)
        return np.column_stack((z[:, 2], u.clip(0.0, 1.0), v.clip(0.0, 1.0), p))
