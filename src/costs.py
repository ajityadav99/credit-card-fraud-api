"""Turn model scores into decisions by minimising money lost, not by using 0.5."""
from __future__ import annotations

import numpy as np

REVIEW_COST = 5.0  # assumed cost (EUR) of checking one flagged transaction


def total_cost(y, flagged, amount, review_cost: float = REVIEW_COST) -> float:
    """Missed fraud costs its full amount; every flagged transaction costs one review."""
    y, flagged, amount = np.asarray(y), np.asarray(flagged, dtype=bool), np.asarray(amount)
    return float(amount[(y == 1) & ~flagged].sum() + review_cost * flagged.sum())


def cost_curve(y, score, amount, review_cost: float = REVIEW_COST) -> tuple[np.ndarray, np.ndarray]:
    """Cost at every useful threshold (flag when score >= threshold), in one sorted pass."""
    y, score, amount = np.asarray(y), np.asarray(score, dtype=float), np.asarray(amount)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    caught = np.cumsum(np.where(y[order] == 1, amount[order], 0.0))
    costs = amount[y == 1].sum() - caught + review_cost * np.arange(1, len(s) + 1)
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    thresholds = np.r_[np.inf, s[last_of_tie]]  # inf = flag nothing
    return thresholds, np.r_[amount[y == 1].sum(), costs[last_of_tie]]


def best_threshold(y, score, amount, review_cost: float = REVIEW_COST) -> float:
    thresholds, costs = cost_curve(y, score, amount, review_cost)
    return float(thresholds[np.argmin(costs)])
