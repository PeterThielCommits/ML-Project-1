import numpy as np

from bikeshare.model import interval_radius, paired_mae_interval


def test_conformal_quantile_uses_finite_sample_rank():
    actual = np.arange(1, 11, dtype=float)
    assert interval_radius(actual, np.zeros(10), 0.8) == 9


def test_paired_bootstrap_resamples_days_and_preserves_direction():
    groups = np.repeat(["day1", "day2", "day3"], [1, 3, 7])
    reference = np.full(11, 10.0)
    candidate = np.full(11, 7.0)
    assert paired_mae_interval(reference, candidate, groups) == [3.0, 3.0]
