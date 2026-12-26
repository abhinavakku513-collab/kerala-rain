"""Scores for rare-event forecasts. No plain accuracy: always saying "no heavy rain" would score very well."""
from __future__ import annotations

import numpy as np


def _clean(*values):
    """Arrays with no gaps. A missing value must be dropped and counted earlier."""
    out = [np.asarray(v, float) for v in values]
    if any(np.isnan(v).any() for v in out):
        raise ValueError("missing values: drop and count them before scoring")
    if len({v.shape for v in out}) > 1:
        raise ValueError("inputs differ in length")
    return out


def brier(p, y) -> float:
    p, y = _clean(p, y)
    return float(np.mean((p - y) ** 2))


def brier_skill(p, y, p_reference) -> float:
    """Above 0 means better than the reference. 1 is perfect."""
    ref = brier(p_reference, y)
    return float("nan") if ref == 0 else 1 - brier(p, y) / ref


def _ratio(x: int, n: int) -> float:
    return x / n if n else float("nan")


def alert_scores(alert, y) -> dict[str, float]:
    a, y = (v.astype(bool) for v in _clean(alert, y))
    hit, miss, false = int((a & y).sum()), int((~a & y).sum()), int((a & ~y).sum())
    return {
        "hits": hit, "misses": miss, "false_alarms": false,
        "miss_rate": _ratio(miss, hit + miss),
        "false_alarm_ratio": _ratio(false, hit + false),
        "csi": _ratio(hit, hit + miss + false),
        "alerts": int(a.sum()),
    }


def reliability(p, y, edges=(0, .02, .05, .1, .2, .3, .5, .7, 1.0)) -> list[dict]:
    """Forecast chance against how often it really happened, with counts."""
    p, y = _clean(p, y)
    which = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    return [{"low": edges[i], "high": edges[i + 1], "count": int((which == i).sum()),
             "mean_forecast": float(p[which == i].mean()), "observed": float(y[which == i].mean())}
            for i in range(len(edges) - 1) if (which == i).any()]


def relative_value(alert, y, cost_loss: float) -> float:
    """Worth of alerts to someone whose action costs `cost_loss` of the loss it prevents.

    1 = as good as perfect forecasts, 0 = no better than always or never
    acting, below 0 = harmful. Assumes acting prevents the whole loss.
    """
    if not 0 < cost_loss < 1:
        raise ValueError("cost_loss must be between 0 and 1")
    a, y = (v.astype(bool) for v in _clean(alert, y))
    rate = y.mean()
    if rate in (0, 1):
        return float("nan")
    used = cost_loss * a.mean() + (~a & y).mean()
    simple, perfect = min(cost_loss, rate), rate * cost_loss
    return float((simple - used) / (simple - perfect))
