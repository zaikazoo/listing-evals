"""Tests for the judge-error correction (judgy / Rogan-Gladen) usage.

These pin down *how we call it*: a perfect judge leaves the rate unchanged, and a judge
with false negatives lifts the corrected true rate above the observed one. (The
estimator itself is judgy's; these guard our wiring + assumptions.)"""

import numpy as np
from judgy import estimate_success_rate


def test_perfect_judge_recovers_observed_rate():
    # preds == labels on the test set => no bias => corrected ~= observed
    test_labels = [1, 1, 0, 0, 1, 0, 1, 0]
    test_preds = [1, 1, 0, 0, 1, 0, 1, 0]
    unlabeled = [1, 1, 1, 0, 0, 1, 0, 1]  # observed = 5/8 = 0.625
    np.random.seed(0)
    theta, lo, hi = estimate_success_rate(test_labels, test_preds, unlabeled)
    assert 0.0 <= lo <= theta <= hi <= 1.0
    assert abs(theta - 0.625) < 0.05


def test_false_negatives_lift_the_corrected_rate():
    # judge misses 1 of 4 true PASSes (TPR=0.75, TNR=1.0) => it UNDER-counts =>
    # the corrected true rate must sit ABOVE the observed rate.
    test_labels = [1, 1, 1, 1, 0, 0, 0, 0]
    test_preds = [1, 1, 1, 0, 0, 0, 0, 0]
    unlabeled = [1, 1, 0, 0, 0, 0, 0, 0]  # observed = 0.25
    np.random.seed(0)
    theta, lo, hi = estimate_success_rate(test_labels, test_preds, unlabeled)
    assert theta > 0.25
    assert lo <= theta <= hi


def test_seed_makes_the_interval_reproducible():
    args = ([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0])
    np.random.seed(0)
    a = estimate_success_rate(*args)
    np.random.seed(0)
    b = estimate_success_rate(*args)
    assert a == b
