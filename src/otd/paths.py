"""Loss changes for every prefix, accumulating over queries in bounded memory."""

from math import log
import numpy as np
from numba import njit
from .calibration import joint_update, embedding


@njit(cache=True)
def _path(q, train, d, lam, kappa):
    gains = np.zeros(len(train) + 1)
    for point in q:
        total = left = right = kappa
        for i, row in enumerate(train):
            w, x, y = joint_update(point, row, d, lam)
            total += w
            left += x
            right += y
            gains[i + 1] += log(left / total) + log(right / total)
    return gains / len(q)


def losses(model, local, test):
    """Use prepared arrays and a tuned source forecast."""
    ev = model._encode(test)
    return -ev[:, 3].mean() - _path(
        embedding(ev), embedding(model._encode(local)), *model.settings.values()
    )
