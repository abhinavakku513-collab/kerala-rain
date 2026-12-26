"""Standard weather-science baseline: censored, shifted gamma regression.

Follows the distribution of Scheuerer and Hamill (2015), with a simplified
mean and spread, fitted by maximum likelihood instead of CRPS. Say
"simplified CSGD" when reporting it.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc, gammaln
from scipy.stats import gamma

DRY_MM = 0.1
MIN_SD_MM = 0.1  # without a floor, a forecast of exactly 0 mm can get no spread at all, and then no probability


def log_likelihood(rain, dry, k, th, s):
    """Log chance of "dry" on dry days, log density on wet days. Same as scipy's gamma, but each day is computed once."""
    x = (np.where(dry, DRY_MM, rain) + s) / th
    out = np.empty_like(x)
    with np.errstate(divide="ignore"):
        out[dry] = np.log(gammainc(k[dry], x[dry]))
    wet = ~dry
    out[wet] = (k[wet] - 1) * np.log(x[wet]) - x[wet] - gammaln(k[wet]) - np.log(th[wet])
    return out


class SimplifiedCSGD:
    def _shape(self, mean, spread, q=None):
        a, b, c, d, s = np.exp(self.q if q is None else q)
        mu = a + b * mean + s            # mean of the gamma before shifting left by s
        sd = np.maximum(c + d * np.sqrt(mean + spread), MIN_SD_MM)
        return (mu / sd) ** 2, sd ** 2 / mu, s

    def fit(self, mean, spread, rain, weight=None):
        m, z, y = (np.asarray(v, float) for v in (mean, spread, rain))
        w = np.ones_like(y) if weight is None else np.asarray(weight, float)
        for name, v in (("mean", m), ("spread", z), ("rain", y), ("weight", w)):
            if v.shape != y.shape:
                raise ValueError(f"{name} and rain differ in length")
            if not np.isfinite(v).all():
                raise ValueError(f"{name} has missing or infinite values: drop and count them first")
        dry = y < DRY_MM

        def loss(q):
            k, th, s = self._shape(m, z, q)
            ll = log_likelihood(y, dry, k, th, s)
            v = -np.sum(w * np.maximum(ll, -50)) / w.sum()
            return v if np.isfinite(v) else 1e6

        start = np.log([1.0, 1.0, 5.0, 2.0, 1.0])
        r = minimize(loss, start, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
        if not r.success:
            raise RuntimeError(f"CSGD fit did not converge: {r.message}")
        self.q = r.x
        return self

    def chance(self, mean, spread, limit_mm: float):
        k, th, s = self._shape(np.asarray(mean, float), np.asarray(spread, float))
        return gamma.sf(limit_mm + s, k, scale=th)
