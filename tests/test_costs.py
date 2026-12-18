import numpy as np
import pytest

from src.costs import best_threshold, cost_curve, total_cost

Y = np.array([1, 0, 1, 0])
SCORE = np.array([0.9, 0.8, 0.4, 0.1])
AMOUNT = np.array([100.0, 20.0, 50.0, 10.0])


def test_total_cost_by_hand():
    # catch the 100, miss the 50, one false alarm: 50 + 2 reviews * 5
    assert total_cost(Y, SCORE >= 0.8, AMOUNT, 5) == 60


def test_curve_matches_direct_calculation_including_ties():
    rng = np.random.default_rng(0)
    y, s, a = rng.integers(0, 2, 200), rng.integers(0, 20, 200) / 20, rng.uniform(1, 100, 200)
    for t, c in zip(*cost_curve(y, s, a, 5)):
        assert c == pytest.approx(total_cost(y, s >= t, a, 5))


def test_best_threshold_responds_to_review_cost():
    assert best_threshold(Y, SCORE, AMOUNT, 5) == 0.4      # cheap reviews: catch both frauds
    assert best_threshold(Y, SCORE, AMOUNT, 60) == 0.9     # dear reviews: only the big one
    assert best_threshold(Y, SCORE, AMOUNT, 500) == np.inf  # never worth reviewing
