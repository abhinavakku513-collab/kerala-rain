"""Choose the alert level that targets a maximum miss rate.

Uses conformal risk control (Angelopoulos et al., arXiv:2208.02814). The unit
is the rain EPISODE. The loss for one episode is the share of its district
events that got no alert.

The guarantee is about the average, and assumes future episodes look like the
calibration episodes. Climate, gauges and models change, so always say
"targets", never "guarantees", and always report the measured miss rate.
"""
from __future__ import annotations

import numpy as np

from .config import TARGET_MISS_RATE

ALWAYS_ALERT = -np.inf


def min_episodes(alpha: float) -> int:
    """Fewest calibration episodes for which any useful threshold can exist."""
    return int(np.ceil(1 / alpha - 1 - 1e-9))


def episode_loss(event_scores, episodes, threshold: float) -> np.ndarray:
    s, e = np.asarray(event_scores, float), np.asarray(episodes)
    return np.array([(s[e == k] < threshold).mean() for k in np.unique(e)])


def choose_threshold(event_scores, episodes, alpha: float = TARGET_MISS_RATE, episode_weight=None) -> float:
    """Highest threshold meeting the target. Alert when probability >= threshold.

    Pass ONLY rows where the event really happened, from calibration years.
    Returns ALWAYS_ALERT when there is too little evidence.

    `episode_weight` maps episode -> weight in (0, 1], for example lower for
    older years (non-exchangeable CRC, arXiv:2310.01262). It may cope better
    with a changing climate, but it also shrinks the evidence, and its
    guarantee has an extra error term. Default: all weights 1.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    s, e = np.asarray(event_scores, float), np.asarray(episodes)
    if len(s) != len(e):
        raise ValueError("scores and episodes differ in length")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    ids = np.unique(e)
    w = np.ones(len(ids)) if episode_weight is None else np.array([episode_weight[k] for k in ids], float)
    if len(w) and (w.min() <= 0 or w.max() > 1):
        raise ValueError("weights must be above 0 and at most 1")
    best = ALWAYS_ALERT
    for t in np.unique(s):
        if ((w * episode_loss(s, e, t)).sum() + 1) / (w.sum() + 1) <= alpha + 1e-12:
            best = float(t)
        else:
            break  # loss only grows as the threshold rises
    return best
