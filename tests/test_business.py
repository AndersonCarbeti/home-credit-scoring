"""Tests of the business cost and of the threshold search."""

from __future__ import annotations

import numpy as np

from src.home_credit.business import business_cost, cost_report, find_best_threshold


def brute_force(y, proba, grid):
    costs = [business_cost(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmin(costs))]), float(min(costs))


def test_business_cost_weights_false_negatives_ten_times():
    y_true = [1, 0, 0, 1]
    y_pred = [0, 1, 0, 1]  # one FN, one FP
    assert business_cost(y_true, y_pred) == 11.0


def test_vectorised_threshold_search_matches_brute_force():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=400)
    proba = np.clip(0.3 * y + rng.uniform(size=400) * 0.7, 0, 1)
    grid = np.round(np.arange(0, 1.0001, 0.01), 2)
    assert find_best_threshold(y, proba, grid) == brute_force(y, proba, grid)


def test_cost_report_approve_everyone():
    report = cost_report([0, 0, 1, 1], np.zeros(4), 0.5)
    assert report["cost_per_client"] == 5.0  # 2 FN x 10 / 4 clients
    assert report["refusal_rate"] == 0.0
