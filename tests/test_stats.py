"""Statistics checked against hand values and scipy."""

import numpy as np
import pytest
from scipy import stats as sps

from vlm_counting_bias.stats import (
    Estimate,
    binom_greater,
    holm,
    mcnemar_exact,
    paired_diff_ci,
    ratio_ci,
    unpaired_diff_ci,
    verdict_difference,
)


def test_ratio_ci_matches_binomial_se_for_independent_rows():
    rng = np.random.default_rng(1)
    x = rng.random(2000) < 0.3
    e = ratio_ci(x, np.ones_like(x), np.arange(2000), n_boot=2000, seed=1)
    assert e.est == pytest.approx(x.mean())
    assert e.lo < 0.3 < e.hi
    se_boot = (e.hi - e.lo) / (2 * 1.96)
    se_binom = np.sqrt(x.mean() * (1 - x.mean()) / len(x))
    assert se_boot == pytest.approx(se_binom, rel=0.15)


def test_cluster_bootstrap_is_wider_when_rows_are_duplicated():
    rng = np.random.default_rng(2)
    rows = np.repeat(rng.random(200) < 0.5, 6)  # each image seen 6 times
    clusters = np.repeat(np.arange(200), 6)
    naive = ratio_ci(rows, np.ones_like(rows), np.arange(rows.size), n_boot=2000, seed=0)
    clus = ratio_ci(rows, np.ones_like(rows), clusters, n_boot=2000, seed=0)
    assert (clus.hi - clus.lo) > 2 * (naive.hi - naive.lo)  # about sqrt(6) wider


def test_paired_and_unpaired_differences():
    a = np.array([1, 1, 1, 0, 1, 1, 0, 1] * 50)
    b = np.array([1, 0, 0, 0, 1, 0, 0, 1] * 50)
    e = paired_diff_ci(a, b, np.arange(a.size), n_boot=2000)
    assert e.est == pytest.approx(a.mean() - b.mean())
    assert e.lo > 0
    u = unpaired_diff_ci(a, np.arange(a.size), b, np.arange(b.size), n_boot=2000)
    assert u.est == pytest.approx(0.75 - 0.375)
    assert u.lo > 0
    same = paired_diff_ci(a, a, np.arange(a.size), n_boot=500)
    assert (same.est, same.lo, same.hi) == (0, 0, 0)


def test_binomial_matches_scipy_and_hand_value():
    assert binom_greater(9, 10) == pytest.approx(11 / 1024)
    assert binom_greater(60, 100) == pytest.approx(sps.binomtest(60, 100, 0.5, alternative="greater").pvalue)


def test_mcnemar_exact():
    a = np.array([1] * 10 + [0] * 2 + [1] * 30 + [0] * 8, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 30 + [0] * 8, bool)
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (10, 2)
    assert r["p"] == pytest.approx(sps.binomtest(10, 12, 0.5).pvalue)


def test_holm_by_hand():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06)
    assert adj["b"] == pytest.approx(0.06)  # monotone: max(0.04, 0.06)
    assert np.isnan(adj["d"])


@pytest.mark.parametrize(
    "lo, hi, sign, expected",
    [
        (-0.10, -0.01, -1, "supported"),
        (-0.015, 0.012, -1, "no effect (equivalence)"),
        (0.01, 0.05, -1, "challenged (opposite effect)"),
        (-0.05, 0.03, -1, "inconclusive"),
        (0.01, 0.2, +1, "supported"),
    ],
)
def test_verdict_rules(lo, hi, sign, expected):
    assert verdict_difference(Estimate(0, lo, hi, 1, 1), sign, 0.02) == expected
