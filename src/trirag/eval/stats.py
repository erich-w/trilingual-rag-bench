"""Paired statistics: bootstrap CIs, McNemar's exact test, Holm correction.

Queries are parallel across languages and models, so every comparison is *paired by query id*.
Questions that share a passage are not independent, so by default the bootstrap resamples whole
passages (cluster bootstrap); pass ``clusters=None`` for a plain per-query bootstrap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest


class AlignmentError(ValueError):
    """Per-query vectors could not be aligned by query id."""


def align(*runs: Mapping[str, float]) -> tuple[list[str], list[np.ndarray]]:
    """Align per-query dicts ``{qid: value}`` by qid. Raises unless all qid sets are equal."""
    if not runs:
        raise ValueError("nothing to align")
    keys = set(runs[0])
    for i, r in enumerate(runs[1:], start=1):
        if set(r) != keys:
            raise AlignmentError(
                f"run {i} has {len(set(r) - keys)} extra and {len(keys - set(r))} missing qids"
            )
    qids = sorted(keys)
    return qids, [np.array([r[q] for q in qids], dtype=np.float64) for r in runs]


@dataclass(frozen=True)
class Estimate:
    mean: float
    lo: float
    hi: float
    n: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedDiff:
    mean_a: float
    mean_b: float
    diff: float  # mean_a - mean_b
    lo: float
    hi: float
    n: int
    n_clusters: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def significant(self) -> bool:
        return self.lo > 0 or self.hi < 0


def _cluster_index(n: int, clusters: Sequence[str] | np.ndarray | None) -> np.ndarray:
    if clusters is None:
        return np.arange(n)
    if len(clusters) != n:
        raise ValueError("clusters must have one label per query")
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    return np.asarray(inv, dtype=np.int64)


def _boot_means(
    values: np.ndarray, cl: np.ndarray, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    n_cl = int(cl.max()) + 1
    sums = np.bincount(cl, weights=values, minlength=n_cl)
    counts = np.bincount(cl, minlength=n_cl).astype(np.float64)
    idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
    return np.asarray(sums[idx].sum(axis=1) / counts[idx].sum(axis=1), dtype=np.float64)


def bootstrap_ci(
    values: np.ndarray,
    clusters: Sequence[str] | np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> Estimate:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("empty sample")
    cl = _cluster_index(len(v), clusters)
    boots = _boot_means(v, cl, n_boot, np.random.default_rng(seed))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return Estimate(mean=float(v.mean()), lo=float(lo), hi=float(hi), n=int(v.size))


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    clusters: Sequence[str] | np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> PairedDiff:
    """CI for mean(a) - mean(b) where a[i], b[i] are the same query under two conditions."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise AlignmentError(f"shape mismatch {a.shape} vs {b.shape}; align by qid first")
    d = a - b
    cl = _cluster_index(len(d), clusters)
    boots = _boot_means(d, cl, n_boot, np.random.default_rng(seed))
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boots, [alpha, 1.0 - alpha])
    return PairedDiff(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        diff=float(d.mean()),
        lo=float(lo),
        hi=float(hi),
        n=int(d.size),
        n_clusters=int(cl.max()) + 1,
    )


@dataclass(frozen=True)
class McNemar:
    n: int
    only_a: int  # a hit, b miss
    only_b: int  # b hit, a miss
    p: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def mcnemar_exact(hits_a: np.ndarray, hits_b: np.ndarray) -> McNemar:
    """Exact (binomial) McNemar test on paired binary outcomes."""
    a = np.asarray(hits_a).astype(bool)
    b = np.asarray(hits_b).astype(bool)
    if a.shape != b.shape:
        raise AlignmentError("shape mismatch; align by qid first")
    only_a = int((a & ~b).sum())
    only_b = int((~a & b).sum())
    m = only_a + only_b
    p = 1.0 if m == 0 else float(binomtest(only_a, m, 0.5, alternative="two-sided").pvalue)
    return McNemar(n=int(a.size), only_a=only_a, only_b=only_b, p=min(1.0, p))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]
