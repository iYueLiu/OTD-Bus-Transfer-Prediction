"""Fit, select and evaluate two-source conditional mixture forecasts."""

from dataclasses import dataclass, replace
import numpy as np
from scipy.special import logsumexp
from .coordinates import design, prepare, L_REF, MODELS
from .mixture import fit, Condition, phi, coeff
from .calibration import embedding, multipliers, optimize, Regularity

POWERS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
CIRCULAR = ("M2c", "M5c")


def _harmonics(a, p):
    t = np.arctan2(a[:, 4], a[:, 3])[:, None] * np.arange(1, p + 1)
    return np.column_stack((np.cos(t), np.sin(t)))


def _gate(a, z, g, p):
    """Fourier expansion of cos((phi-Phi)/2)^(2p), up to a common factor."""
    total = np.zeros((len(g.weight), 2 * p))
    mass = np.zeros((len(g.weight), 1))
    cf = coeff(g)
    for start in range(0, len(a), 4096):
        sl = slice(start, start + 4096)
        lp = phi(z[sl]) @ cf
        tau = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
        total += tau.T @ _harmonics(a[sl], p)
        mass += tau.sum(0)[:, None]
    k = np.arange(1, p + 1)
    weights = 2 * np.cumprod((p + 1 - k) / (p + k))
    return total / mass * np.tile(weights, 2)


@dataclass(frozen=True)
class Forecast:
    """A geographic forecast. Each bank entry is a separately fitted source."""

    model: str
    bank: tuple
    power: int = 0
    gates: tuple = ()
    settings: Regularity | None = None
    local: np.ndarray | None = None

    @classmethod
    def fit(cls, source_a, source_b, model="M3", k=2, power=0):
        data = (prepare(source_a), prepare(source_b))
        return _train(data, model, k, power)

    def _encode(self, a):
        cond = Condition(self.bank)
        out = np.empty((len(a), 4))
        for start in range(0, len(a), 4096):
            sl = slice(start, start + 4096)
            x = a[sl]
            adjust = None
            if self.power:
                harmonics = _harmonics(x, self.power)
                adjust = [np.log(np.maximum(1 + harmonics @ g.T, 1e-15)) for g in self.gates]
            out[sl] = cond.transform(design(x, self.model), adjust)
        out[:, 3] -= 2 * np.log(L_REF)
        if self.model == "M4":
            out[:, 3] -= 2 * a[:, 2]
        return out

    def tune(self, sequence_a, sequence_b):
        """Use each source to score an ordered sequence in the other source."""
        if self.model not in ("M2", "M3") or len(self.bank) != 2:
            raise ValueError("Tune a two-source M2 or M3 forecast")
        if len(sequence_a) != len(sequence_b) or len(sequence_a) < 2:
            raise ValueError("Provide equally long source sequences of at least two journeys")
        seq = [
            Forecast(self.model, (mix,))._encode(prepare(rows))
            for mix, rows in zip(self.bank, (sequence_b, sequence_a))
        ]
        params, _ = optimize(seq)
        return replace(self, settings=params, local=None)

    def calibrate(self, records):
        """Return a revision using the entire supplied local prefix, in observation order."""
        if self.settings is None:
            raise ValueError("Call tune() on the donor sequences first")
        return replace(self, local=embedding(self._encode(prepare(records))))

    def log_density(self, records):
        """Density at the recorded transfer, in natural log units per square km."""
        v = self._encode(prepare(records))
        result = v[:, 3]
        if self.local is not None:
            result += np.log(multipliers(embedding(v), self.local, *self.settings.values())).sum(1)
        return result

    def density_at(self, origin, destination, xy):
        """Evaluate the predictive surface at arbitrary candidate points in km."""
        points = np.atleast_2d(xy)
        rows = np.column_stack(
            (np.tile(origin, (len(points), 1)), points, np.tile(destination, (len(points), 1)))
        )
        return np.exp(self.log_density(rows))


def _train(data, model, k, power=0, bank=None):
    if model not in MODELS + CIRCULAR or power not in POWERS or (power and model not in CIRCULAR):
        raise ValueError("Unknown model or unsupported angular power")
    if bank is None:
        bank = tuple(fit(design(a, model), k) for a in data)
    gates = tuple(_gate(a, design(a, model), g, power) for a, g in zip(data, bank)) if power else ()
    return Forecast(model, bank, power, gates)


def select(source_a, source_b, model, *, budget="matched", orders=None, powers=POWERS):
    """Select one shared K by reciprocal mean source loss, with deterministic ties."""
    data = prepare(source_a), prepare(source_b)
    if budget not in ("matched", "common"):
        raise ValueError("Use matched or common")
    if orders is None:
        grid = (1, 2, 4, 8, 16, 32, 64)
        if budget == "common" or model in CIRCULAR:
            orders = grid
        else:
            orders = grid[:-1] if model in ("M2", "M5") else grid[1:]
    rows = []
    best = None
    for k in sorted(orders):
        bank = _train(data, model, k).bank
        for p in sorted(powers) if model in CIRCULAR else (0,):
            candidate = _train(data, model, k, p, bank)
            losses = []
            for j, g in enumerate(bank):
                gate = (candidate.gates[j],) if p else ()
                one = Forecast(model, (g,), p, gate)
                losses.append(-one._encode(data[1 - j])[:, 3].mean())
            key = (float(np.mean(losses)), k, p)
            rows.append(dict(k=k, p=p, loss=key[0]))
            if best is None or key < best[0]:
                best = key, candidate
    if best is None:
        raise ValueError("Empty candidate grid")
    return best[1], rows
