"""Cluster bootstrap over image families, and exact tests."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats as sps


@dataclass
class Estimate:
    est: float
    lo: float
    hi: float
    n: int
    n_clusters: int
    boot: np.ndarray | None = field(default=None, repr=False)

    def as_dict(self, prefix: str = "") -> dict:
        return {
            f"{prefix}est": self.est,
            f"{prefix}lo": self.lo,
            f"{prefix}hi": self.hi,
            f"{prefix}n": self.n,
            f"{prefix}clusters": self.n_clusters,
        }

    def p_greater(self, null: float = 0.0) -> float:
        """One-sided bootstrap p-value for ``parameter > null``."""
        if self.boot is None:
            return float("nan")
        b = self.boot[np.isfinite(self.boot)]
        return float((np.sum(b <= null) + 1) / (b.size + 1))


_NAN = Estimate(float("nan"), float("nan"), float("nan"), 0, 0)


def cluster_sums(values: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    _, inv = np.unique(clusters, return_inverse=True)
    sums = np.zeros((inv.max() + 1, values.shape[1]))
    np.add.at(sums, inv, values)
    return sums


def boot_weights(n_clusters: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_clusters) draw counts of a bootstrap over clusters."""
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    w = np.zeros((n_boot, n_clusters), dtype=np.int32)
    np.add.at(w, (np.repeat(np.arange(n_boot), n_clusters), idx.ravel()), 1)
    return w


def _interval(boot: np.ndarray, alpha: float) -> tuple[float, float]:
    b = boot[np.isfinite(boot)]
    if b.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(b, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def ratio_ci(num, den, clusters, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> Estimate:
    """sum(num) / sum(den): an accuracy (den = 1) or a share."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0:
        return _NAN
    s = cluster_sums(np.c_[num, den], np.asarray(clusters))
    w = boot_weights(len(s), n_boot, np.random.default_rng(seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ s[:, 0]) / (w @ s[:, 1])
    return Estimate(float(num.sum() / den.sum()), *_interval(boot, alpha), int(den.sum()), len(s), boot)


def paired_diff_ci(x_a, x_b, clusters, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> Estimate:
    """mean(x_a) - mean(x_b) on the same rows; both conditions share the resampled clusters."""
    x_a, x_b = np.asarray(x_a, float), np.asarray(x_b, float)
    s = cluster_sums(np.c_[x_a, x_b, np.ones_like(x_a)], np.asarray(clusters))
    w = boot_weights(len(s), n_boot, np.random.default_rng(seed))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (w @ s[:, 0] - w @ s[:, 1]) / (w @ s[:, 2])
    return Estimate(float(x_a.mean() - x_b.mean()), *_interval(boot, alpha), len(x_a), len(s), boot)


def unpaired_diff_ci(
    x_a, clusters_a, x_b, clusters_b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> Estimate:
    """mean(x_a) - mean(x_b) for two independent sets of items."""
    x_a, x_b = np.asarray(x_a, float), np.asarray(x_b, float)
    if x_a.size == 0 or x_b.size == 0:
        return _NAN
    rng = np.random.default_rng(seed)
    sa = cluster_sums(np.c_[x_a, np.ones_like(x_a)], np.asarray(clusters_a))
    sb = cluster_sums(np.c_[x_b, np.ones_like(x_b)], np.asarray(clusters_b))
    wa, wb = boot_weights(len(sa), n_boot, rng), boot_weights(len(sb), n_boot, rng)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (wa @ sa[:, 0]) / (wa @ sa[:, 1]) - (wb @ sb[:, 0]) / (wb @ sb[:, 1])
    est = float(x_a.mean() - x_b.mean())
    return Estimate(est, *_interval(boot, alpha), x_a.size + x_b.size, len(sa) + len(sb), boot)


def binom_greater(k: int, n: int, p: float = 0.5) -> float:
    if n == 0:
        return float("nan")
    return float(sps.binomtest(int(k), int(n), p, alternative="greater").pvalue)


def mcnemar_exact(a_correct, b_correct) -> dict:
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    a_only, b_only = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = float(sps.binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only else 1.0
    return {"a_only": a_only, "b_only": b_only, "p": p}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values; NaN entries are ignored and returned as NaN."""
    valid = sorted(((k, v) for k, v in pvals.items() if v == v), key=lambda kv: kv[1])
    adj = dict.fromkeys(pvals, float("nan"))
    running = 0.0
    for i, (k, p) in enumerate(valid):
        running = max(running, min(1.0, (len(valid) - i) * p))
        adj[k] = running
    return adj


def verdict_difference(est: Estimate, expected_sign: int, margin: float) -> str:
    """Pre-registered decision rule for a difference with a 95% CI."""
    lo, hi = est.lo, est.hi
    if (expected_sign > 0 and lo > 0) or (expected_sign < 0 and hi < 0):
        return "supported"
    if -margin <= lo and hi <= margin:
        return "no effect (equivalence)"
    if (expected_sign > 0 and hi < 0) or (expected_sign < 0 and lo > 0):
        return "challenged (opposite effect)"
    return "inconclusive"
