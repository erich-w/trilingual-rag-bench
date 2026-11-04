from __future__ import annotations

import numpy as np
import pytest

from trirag.eval.stats import (
    AlignmentError,
    align,
    bootstrap_ci,
    holm,
    mcnemar_exact,
    paired_bootstrap,
)


def test_holm_hand_computed() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm([]) == []


def test_mcnemar() -> None:
    m = mcnemar_exact(np.array([1, 1, 1, 0, 0]), np.array([0, 0, 1, 0, 1]))
    assert (m.only_a, m.only_b, m.n) == (2, 1, 5)
    assert m.p == pytest.approx(1.0)
    m = mcnemar_exact(np.ones(10), np.zeros(10))
    assert m.p == pytest.approx(2 * 0.5**10)
    assert mcnemar_exact(np.ones(3), np.ones(3)).p == 1.0


def test_paired_bootstrap_identical_is_zero() -> None:
    a = np.array([0.1, 0.5, 0.9, 1.0])
    d = paired_bootstrap(a, a, n_boot=200, seed=0)
    assert (d.diff, d.lo, d.hi) == (0.0, 0.0, 0.0)
    assert not d.significant


def test_paired_bootstrap_deterministic_and_correct_sign() -> None:
    rng = np.random.default_rng(1)
    b = rng.random(200)
    a = b + 0.1
    d1 = paired_bootstrap(a, b, n_boot=500, seed=7)
    d2 = paired_bootstrap(a, b, n_boot=500, seed=7)
    assert d1 == d2
    assert d1.diff == pytest.approx(0.1)
    assert d1.lo == pytest.approx(0.1)  # constant difference -> degenerate CI
    assert d1.significant


def test_cluster_bootstrap_is_wider_for_correlated_queries() -> None:
    rng = np.random.default_rng(0)
    cluster_effect = rng.normal(size=50)
    values = np.repeat(cluster_effect, 4) + 0.01 * rng.normal(size=200)
    clusters = np.repeat(np.arange(50), 4)
    plain = bootstrap_ci(values, None, n_boot=1000, seed=0)
    clust = bootstrap_ci(values, clusters, n_boot=1000, seed=0)
    assert (clust.hi - clust.lo) > 1.5 * (plain.hi - plain.lo)
    assert clust.n == 200


def test_align() -> None:
    qids, (a, b) = align({"q2": 1.0, "q1": 0.0}, {"q1": 0.5, "q2": 0.25})
    assert qids == ["q1", "q2"]
    assert a.tolist() == [0.0, 1.0]
    assert b.tolist() == [0.5, 0.25]
    with pytest.raises(AlignmentError):
        align({"q1": 1.0}, {"q2": 1.0})
    with pytest.raises(AlignmentError):
        paired_bootstrap(np.zeros(3), np.zeros(4))
